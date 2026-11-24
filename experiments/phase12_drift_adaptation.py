"""Phase 12: cross-capture shift of the TCN-AE + MCUSUM detector, and which repairs work.

Detector: the published TCN autoencoder (all master features) + MCUSUM chart (Ledoit-Wolf
reference fitted on benign reconstruction-error vectors, allowance k, non-latching reset).
The chart calibrated on the benign capture alarms on almost every window of the covert
captures, including those captures' own benign segments. This script asks which
adaptation move recovers a usable operating point on the target capture, and at what cost.

Per-segment error vectors. Each covert capture is a covert segment followed by a benign
segment. Every error vector is computed from a sequence whose causal context stays inside
ONE partition of ONE segment (src.eval.runner.partition_errors), so benign windows never
carry covert context and adapt / evaluation partitions never share a sequence.

Target-capture design (default "contiguous", the reported protocol):
  benign segment -> adaptation half (first contiguous half) + evaluation half (second half)
  adaptation half -> interleaved adapt-train / adapt-val chunks (src.models.dataset.adapt_blocks)
  Everything fitted to the target (scaler, reference, weights) uses adapt-train; every
  target-calibrated threshold H is the smallest H whose alarm rate on adapt-val is at most
  --target-fpr (no in-sample threshold). FPR = alarm fraction on the evaluation half; TPR =
  alarm fraction on the covert segment; AUC = ROC-AUC of the chart statistic (evaluation
  benign vs covert). Each partition is charted from a zero state per contiguous run.

Strategies (increasing in what they assume):
  source          source reference and source H (the Normal-capture chart).
  recalibrate_h   source reference; H set on target adapt-val.
  recentre_only   target mean mu0 (adapt-train errors), SOURCE covariance; H on adapt-val.
  refit_reference mu0 and Ledoit-Wolf covariance from adapt-train errors; H on adapt-val.
  rescale_only    Standardizer refitted on adapt-train raw features; source weights and
                  source reference; H on adapt-val (the source-H readout is also stored).
  finetune        source weights fine-tuned on adapt-train (lr 1e-4, <= 20 epochs, early
                  stop on adapt-val), source scaler; reference refitted; H on adapt-val.
  retrain         fresh TCN-AE + Standardizer fitted on adapt-train (early stop on
                  adapt-val); reference refitted; H on adapt-val.
  rolling         unsupervised trailing-window reference (unchanged from the published
                  version); H = upper quantile of the adaptation half's statistic.
finetune / retrain are trained once per model seed; the others are deterministic given the
published model.

DIAGNOSTIC (flagged in the JSON): an "interleaved" design that alternates adaptation and
evaluation chunks across the benign segment. It removes the within-capture time trend
between adaptation and evaluation windows and is NOT the reported protocol.

CONFOUND kept explicit: in these captures the covert segment precedes the benign one, so
covert vs benign differ in time-in-capture as well as content; the AUC column is partly a
test of segment order. The operating-point columns (FPR on held-out benign, TPR) are the
defensible readings.

Run: python -m experiments.phase12_drift_adaptation [--seeds ...] [--model-seeds 5]
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
import zlib
from pathlib import Path

import numpy as np
import torch

from src.config import ensure_dir, get_device, load_config
from src.eval.heldout import normal_raw
from src.eval.runner import load_model, load_split, partition_errors
from src.eval.scores import ScoreLog
from src.eval.stats import _block_indices, auc as auc_fn, clopper_pearson_ci, seed_tci
from src.models.dataset import Standardizer, adapt_blocks, load_labeled, to_matrix
from src.models.train import fit_tcn, seed_everything
from src.monitor.mcusum import MCUSUM
from src.provenance import provenance

PHASE = "phase12_drift_adaptation"
COVERT_CAPTURES = ["CCA-plaintext", "CCA-hash", "CCA-encryption"]
STRATEGIES = ["source", "recalibrate_h", "recentre_only", "refit_reference", "rescale_only",
              "finetune", "retrain", "rolling"]
MODEL_LEVEL = ("finetune", "retrain")
SOURCE_ERR_STRATS = ("source", "recalibrate_h", "recentre_only", "refit_reference")
PARTS = ("adapt_tr", "adapt_va", "eval", "cov")
DETECTOR = "TCN-AE + MCUSUM"
DETECTOR_DETAIL = ("TCN autoencoder (last-step per-feature squared reconstruction error) "
                   "+ MCUSUM chart (Ledoit-Wolf reference, allowance k, non-latching reset)")
METRICS = ("fpr", "tpr", "youden", "auc")


# --------------------------------------------------------------------------- runtime
def setup_runtime(cfg: dict) -> dict:
    """Threads from BACNET_TORCH_THREADS (via seed_everything) and flush-to-zero for
    denormal floats. Fine-tuning the published weights produces denormals that slow CPU
    training by two orders of magnitude; inference with the published model was checked
    to be bit-identical with and without the flag."""
    seed_everything(cfg["seed"])
    torch.set_flush_denormal(True)
    return {"torch_flush_denormal": True, "torch_threads": torch.get_num_threads()}


def fit_scaler(Xraw: np.ndarray, cols: list[str], clip: float) -> Standardizer:
    """Standardizer on raw target windows (columns that are all-null there, e.g. the
    placeholder chiller columns of the covert captures, impute to 0 and standardise to 0)."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN slice")
        return Standardizer(clip=clip).fit(Xraw, cols)


# --------------------------------------------------------------------------- chart helpers
def runs_of(last: np.ndarray) -> list[slice]:
    """Slices over maximal runs of consecutive window indices in the sorted `last`."""
    last = np.asarray(last)
    if len(last) == 0:
        return []
    cut = np.flatnonzero(np.diff(last) > 1) + 1
    edges = np.r_[0, cut, len(last)]
    return [slice(int(a), int(b)) for a, b in zip(edges[:-1], edges[1:])]


def chart_run(chart: MCUSUM, E: np.ndarray, last: np.ndarray | None, H: float,
              reset: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Chart statistic and alarms, each contiguous run of windows charted from a zero state
    (a gap in `last` = a partition boundary). H = inf charts without a threshold."""
    Y = np.zeros(len(E))
    A = np.zeros(len(E), dtype=bool)
    sls = runs_of(last) if last is not None else ([slice(0, len(E))] if len(E) else [])
    for sl in sls:
        r = chart.run(E[sl], H=H, reset=reset)
        Y[sl] = r["Y"]
        A[sl] = r["alarm"]
    return Y, A


def alarm_rate(chart: MCUSUM, E: np.ndarray, H: float, last: np.ndarray | None = None) -> float:
    """Fraction of windows raising a signal, with the non-latching reset enabled.

    The reset matters: without it the statistic accumulates monotonically, so any segment
    late in a capture out-scores any segment early in it on position alone."""
    return float(chart_run(chart, E, last, H)[1].mean()) if len(E) else 0.0


def calibrate_for_fpr(chart: MCUSUM, E_benign: np.ndarray, target_fpr: float,
                      last: np.ndarray | None = None, n_iter: int = 40) -> float:
    """H whose alarm rate on the benign stream is at most target_fpr, found by doubling then
    bisection. Returns the upper bracket, so the realised rate never exceeds the target.
    With the non-latching reset the alarm count is not strictly monotone in H, so this is
    the bisection boundary (the smallest such H when the rate is monotone), not a
    guaranteed global minimum."""
    if len(E_benign) == 0:
        raise ValueError("empty calibration stream")
    lo, hi = 0.0, 1.0
    for _ in range(200):
        if alarm_rate(chart, E_benign, hi, last) <= target_fpr:
            break
        lo, hi = hi, hi * 2.0
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        if alarm_rate(chart, E_benign, mid, last) > target_fpr:
            lo = mid
        else:
            hi = mid
    return float(hi)


def rolling_statistic(E: np.ndarray, k: float, window: int, min_hist: int,
                      H: float | None = None) -> np.ndarray:
    """Chart statistic with a reference re-estimated from a trailing window of history.

    Unsupervised: the trailing window is whatever recently arrived, so a slow attack can be
    absorbed into the reference. That masking is the cost of needing no labelled benign
    sample, and is exactly what the TPR column measures. `H` enables the same non-latching
    reset the fixed-reference chart uses (two passes: choose H without it, then re-run)."""
    n, d = E.shape
    Y = np.zeros(n)
    S = np.zeros(d)
    for i in range(n):
        lo = max(0, i - window)
        hist = E[lo:i]
        if len(hist) < min_hist:
            continue
        mu = hist.mean(axis=0)
        var = hist.var(axis=0) + 1e-6
        Sx = S + (E[i] - mu) / np.sqrt(var)          # diagonal scaling keeps this O(d)
        C = float(np.sqrt(max(Sx @ Sx, 0.0)))
        S = np.zeros(d) if C <= k else Sx * (1.0 - k / C)
        y = float(np.sqrt(max(S @ S, 0.0)))
        Y[i] = y
        if H is not None and y > H:
            S = np.zeros(d)                          # reset after a signal, as in MCUSUM.run
    return Y


# --------------------------------------------------------------------------- source chart
def source_chart(cfg: dict, model, scaler, cols: list[str], train_idx, calib_idx,
                 test_idx) -> tuple[MCUSUM, dict]:
    """Source chart on the Normal capture: reference on TRAIN-block errors, H by the
    ARL0 rule on the time-ordered CALIB block (as in phase 4); held-in FPR on TEST."""
    L, k = cfg["model"]["seq_len"], cfg["mcusum"]["k"]
    Xn = scaler.transform(normal_raw(cfg, cols))
    E_tr, l_tr = partition_errors(Xn, model, np.asarray(train_idx), L)
    E_ca, _ = partition_errors(Xn, model, np.asarray(calib_idx), L)
    E_te, l_te = partition_errors(Xn, model, np.asarray(test_idx), L)
    chart = MCUSUM(k=k).fit(E_tr)
    chart.calibrate_h(E_ca, cfg["mcusum"]["arl0_target"])
    # held-in test FPR as in phase 4 (test chunks charted as one ordered stream)
    r = chart.run(E_te, H=chart.H, reset=True)
    n, a = len(E_te), int(r["n_alarms"])
    info = {"H": float(chart.H), "calibration": dict(chart.calibration_info),
            "arl0_target": cfg["mcusum"]["arl0_target"], "k": k,
            "n_train_vectors": int(len(E_tr)), "n_calib_vectors": int(len(E_ca)),
            "held_in_test": {"n": n, "alarms": a, "fpr": a / max(n, 1),
                             "cp95": list(clopper_pearson_ci(a, n))}}
    return chart, {"info": info, "Xn": Xn, "E_tr": E_tr, "last_tr": l_tr, "E_te": E_te,
                   "last_te": l_te, "Y_te": r["Y"]}


# --------------------------------------------------------------------------- target design
class Capture:
    """Raw feature matrix and labels of one capture, in time order."""

    def __init__(self, cfg: dict, stem: str, cols: list[str]) -> None:
        df = load_labeled(stem, cfg["paths"]["processed_dir"])
        self.stem = stem
        self.Xraw = to_matrix(df, cols)
        self.is_attack = df["is_attack"].to_numpy().astype(bool)


def _longest_run(idx: np.ndarray) -> np.ndarray:
    sls = runs_of(idx)
    return idx[max(sls, key=lambda s: s.stop - s.start)] if sls else idx


def segments(is_attack: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """(benign segment, covert segment, n_stray): each segment is the longest contiguous
    run of its label. Windows outside both (e.g. the single benign-labelled window that
    precedes the covert segment at a capture's start) are counted as stray and unused."""
    is_attack = np.asarray(is_attack, bool)
    ben = _longest_run(np.flatnonzero(~is_attack))
    cov = _longest_run(np.flatnonzero(is_attack))
    return ben, cov, int(len(is_attack) - len(ben) - len(cov))


def capture_design(is_attack: np.ndarray, design: str = "contiguous", val_frac: float = 0.2,
                   n_adapt_blocks: int = 10, n_chunks: int = 10,
                   min_block: int = 0) -> dict[str, np.ndarray]:
    """Window-index sets of one covert capture.

    contiguous   : adaptation = first half of the benign windows, evaluation = second half.
    interleaved  : (DIAGNOSTIC) the benign windows cut into n_chunks chunks; even chunks
                   adapt, odd chunks evaluate.
    The adaptation windows are then split by adapt_blocks into adapt-train / adapt-val."""
    ben, cov, _ = segments(is_attack)
    if design == "contiguous":
        half = len(ben) // 2
        adapt, ev = ben[:half], ben[half:]
        nb = n_adapt_blocks
    elif design == "interleaved":
        bounds = np.linspace(0, len(ben), n_chunks + 1).astype(int)
        chunk = np.searchsorted(bounds, np.arange(len(ben)), side="right") - 1
        adapt, ev = ben[chunk % 2 == 0], ben[chunk % 2 == 1]
        nb = (n_chunks + 1) // 2
    else:
        raise ValueError(design)
    tp, vp = adapt_blocks(len(adapt), val_frac, n_blocks=nb, min_block=min_block)
    return {"cov": cov, "ben": ben, "adapt": adapt, "adapt_tr": adapt[tp],
            "adapt_va": adapt[vp], "eval": ev,
            "n_stray": np.array(len(is_attack) - len(ben) - len(cov))}


def design_summary(D: dict, L: int) -> dict:
    return {"n_benign": int(len(D["ben"])), "n_benign_adapt": int(len(D["adapt"])),
            "n_benign_adapt_train": int(len(D["adapt_tr"])),
            "n_benign_adapt_val": int(len(D["adapt_va"])),
            "n_benign_eval": int(len(D["eval"])), "n_covert": int(len(D["cov"])),
            "runs": {p: len(runs_of(D[p])) for p in ("ben", "cov", "adapt_tr", "adapt_va", "eval")},
            "covert_precedes_benign": bool(len(D["cov"]) and len(D["ben"])
                                           and D["cov"].max() < D["ben"].min()),
            "n_stray_windows": int(D["n_stray"]),
            "note": f"the first {L - 1} windows of every contiguous run have no full "
                    f"within-partition context and are not scored"}


# --------------------------------------------------------------------------- bootstrap
def _boot_draw(rng, Yb, Ab, Yc, Ac, block):
    ib = _block_indices(len(Ab), block, rng)
    ic = _block_indices(len(Ac), block, rng)
    f, t = float(Ab[ib].mean()), float(Ac[ic].mean())
    a = auc_fn(np.r_[np.zeros(len(ib)), np.ones(len(ic))], np.r_[Yb[ib], Yc[ic]])
    return f, t, t - f, a


def _ci(vals: np.ndarray, level: float) -> dict:
    lo, hi = np.nanpercentile(vals, [50 * (1 - level), 50 * (1 + level)], axis=0)
    return {m: [round(float(lo[i]), 4), round(float(hi[i]), 4)] for i, m in enumerate(METRICS)}


def block_boot_ci(r: dict, block: int, B: int, seed: int, level: float = 0.95) -> dict:
    """Moving-block bootstrap (benign and covert windows resampled separately, each in its
    own time order) of FPR, TPR, TPR-FPR and AUC for one fitted chart."""
    rng = np.random.default_rng(seed)
    vals = np.array([_boot_draw(rng, r["_Y_ev"], r["_A_ev"], r["_Y_cv"], r["_A_cv"], block)
                     for _ in range(B)])
    return _ci(vals, level)


def hier_boot_ci(rs: list[dict], block: int, B: int, seed: int, level: float = 0.95) -> dict:
    """Hierarchical bootstrap over seeds: resample seeds, then window blocks within each
    drawn seed; statistic = mean over the drawn seeds."""
    rng = np.random.default_rng(seed)
    k = len(rs)
    vals = np.empty((B, len(METRICS)))
    for b in range(B):
        picks = rng.integers(0, k, size=k)
        vals[b] = np.mean([_boot_draw(rng, rs[i]["_Y_ev"], rs[i]["_A_ev"], rs[i]["_Y_cv"],
                                      rs[i]["_A_cv"], block) for i in picks], axis=0)
    return _ci(vals, level)


def boot_seed(*parts) -> int:
    """Stable (process-independent) bootstrap seed from labels."""
    return zlib.crc32("|".join(str(p) for p in parts).encode()) & 0x7FFFFFFF


# --------------------------------------------------------------------------- evaluation
def _score(chart: MCUSUM, H: float, errs: dict) -> dict:
    E_ev, l_ev = errs["eval"]
    E_cv, l_cv = errs["cov"]
    Y_ev, A_ev = chart_run(chart, E_ev, l_ev, H)
    Y_cv, A_cv = chart_run(chart, E_cv, l_cv, H)
    fpr, tpr = float(A_ev.mean()), float(A_cv.mean())
    auc = auc_fn(np.r_[np.zeros(len(Y_ev)), np.ones(len(Y_cv))], np.r_[Y_ev, Y_cv])
    return {"fpr": fpr, "tpr": tpr, "youden": tpr - fpr, "auc": auc,
            "n_eval_scored": int(len(Y_ev)), "n_covert_scored": int(len(Y_cv)),
            "alarms_eval": int(A_ev.sum()), "alarms_covert": int(A_cv.sum()),
            "_Y_ev": Y_ev, "_A_ev": A_ev, "_Y_cv": Y_cv, "_A_cv": A_cv,
            "_w_ev": l_ev, "_w_cv": l_cv}


def _latent_of(model) -> int:
    return int(model.to_latent.out_channels)


def _state_of(model) -> dict:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def evaluate_capture(cfg: dict, cap: Capture, cols: list[str], model, scaler, src: MCUSUM, *,
                     D: dict, strategies, model_seeds, target_fpr: float = 0.05,
                     rolling_window: int = 200, ft_lr: float = 1e-4, ft_epochs: int = 20,
                     source_seed: int | None = None, log: ScoreLog | None = None,
                     feature_set: str = "all", protocol: str = "contiguous",
                     verbose: bool = True) -> dict[str, list[dict]]:
    """Run every strategy on one target capture. Returns {strategy: [result per seed]};
    strategies that do not train anything give one result (seed = source_seed)."""
    L, k = cfg["model"]["seq_len"], cfg["mcusum"]["k"]
    dev = get_device(cfg)
    Xs = scaler.transform(cap.Xraw)
    cache: dict = {}

    def src_err(part):
        if part not in cache:
            cache[part] = partition_errors(Xs, model, D[part], L)
        return cache[part]

    out: dict[str, list[dict]] = {}
    for strat in strategies:
        if strat == "rolling":
            if protocol != "contiguous":
                continue                          # a streaming method; needs the stream
            t0 = time.perf_counter()
            E_ad, _ = src_err("adapt")
            E_ev, l_ev = src_err("eval")
            E_cv, l_cv = src_err("cov")
            Y_ad0 = rolling_statistic(E_ad, k, rolling_window, 50)
            H = (float(np.quantile(Y_ad0[Y_ad0 > 0], 1 - target_fpr))
                 if (Y_ad0 > 0).any() else 0.0)
            # each scored segment is prefixed with the adaptation half purely to warm the
            # trailing window; the prefix is then discarded
            Y_ev = rolling_statistic(np.r_[E_ad, E_ev], k, rolling_window, 50, H)[len(E_ad):]
            Y_cv = rolling_statistic(np.r_[E_ad, E_cv], k, rolling_window, 50, H)[len(E_ad):]
            A_ev, A_cv = Y_ev > H, Y_cv > H
            fpr, tpr = float(A_ev.mean()), float(A_cv.mean())
            res = {"seed": source_seed, "H": H, "fpr": fpr, "tpr": tpr, "youden": tpr - fpr,
                   "auc": auc_fn(np.r_[np.zeros(len(Y_ev)), np.ones(len(Y_cv))],
                                 np.r_[Y_ev, Y_cv]),
                   "n_eval_scored": int(len(Y_ev)), "n_covert_scored": int(len(Y_cv)),
                   "alarms_eval": int(A_ev.sum()), "alarms_covert": int(A_cv.sum()),
                   "_Y_ev": Y_ev, "_A_ev": A_ev, "_Y_cv": Y_cv, "_A_cv": A_cv,
                   "_w_ev": l_ev, "_w_cv": l_cv, "seconds": time.perf_counter() - t0}
            out[strat] = [res]
            _log(log, strat, res, cap.stem, feature_set, protocol)
            continue

        seeds = list(model_seeds) if strat in MODEL_LEVEL else [source_seed]
        if not seeds:
            continue
        out[strat] = []
        for seed in seeds:
            t0 = time.perf_counter()
            extra: dict = {}
            if strat in SOURCE_ERR_STRATS:
                errs = {p: src_err(p) for p in PARTS}
            else:
                if strat == "rescale_only":
                    sc = fit_scaler(cap.Xraw[D["adapt_tr"]], cols, scaler.clip)
                    Xt, m = sc.transform(cap.Xraw), model
                elif strat == "finetune":
                    Xt = Xs
                    m, hist = fit_tcn(Xt, D["adapt_tr"], D["adapt_va"], cfg["model"], seed,
                                      latent=_latent_of(model), init_state=_state_of(model),
                                      lr=ft_lr, max_epochs=ft_epochs, device=dev,
                                      return_history=True)
                    extra = {"epochs_run": hist["epochs_run"], "best_epoch": hist["best_epoch"],
                             "best_val_mse": float(min(hist["val_mse"]))}
                elif strat == "retrain":
                    sc = fit_scaler(cap.Xraw[D["adapt_tr"]], cols, scaler.clip)
                    Xt = sc.transform(cap.Xraw)
                    m, hist = fit_tcn(Xt, D["adapt_tr"], D["adapt_va"], cfg["model"], seed,
                                      device=dev, return_history=True)
                    extra = {"epochs_run": hist["epochs_run"], "best_epoch": hist["best_epoch"],
                             "best_val_mse": float(min(hist["val_mse"]))}
                else:
                    raise ValueError(strat)
                errs = {p: partition_errors(Xt, m, D[p], L) for p in PARTS}

            E_tr = errs["adapt_tr"][0]
            E_va, l_va = errs["adapt_va"]
            chart = MCUSUM(k=k)
            if strat in ("source", "recalibrate_h", "rescale_only"):
                chart.mu0, chart.Sinv = src.mu0, src.Sinv
            elif strat == "recentre_only":
                chart.mu0, chart.Sinv = E_tr.mean(axis=0), src.Sinv
            else:                                  # refit_reference, finetune, retrain
                chart.fit(E_tr)
            H = float(src.H) if strat == "source" else calibrate_for_fpr(
                chart, E_va, target_fpr, l_va)
            res = _score(chart, H, errs)
            res.update({"seed": seed, "H": H, "fpr_adapt_val": alarm_rate(chart, E_va, H, l_va),
                        **extra})
            if strat == "rescale_only":
                r0 = _score(chart, float(src.H), errs)
                res["at_source_H"] = {"H": float(src.H), "fpr": round(r0["fpr"], 4),
                                      "tpr": round(r0["tpr"], 4)}
            res["seconds"] = time.perf_counter() - t0
            out[strat].append(res)
            _log(log, strat, res, cap.stem, feature_set, protocol)
            if verbose and strat in MODEL_LEVEL:
                print(f"      {strat:14s} seed {seed}: FPR {res['fpr']:.3f} TPR {res['tpr']:.3f} "
                      f"AUC {res['auc']:.3f}  epochs {extra.get('epochs_run')} "
                      f"({res['seconds']:.0f}s)", flush=True)
    return out


def _log(log, strat, res, stem, feature_set, protocol):
    if log is None:
        return
    n_ev, n_cv = len(res["_Y_ev"]), len(res["_Y_cv"])
    log.add(detector=f"TCN-AE+MCUSUM/{strat}", y=np.r_[np.zeros(n_ev), np.ones(n_cv)],
            score=np.r_[res["_Y_ev"], res["_Y_cv"]],
            window_idx=np.r_[res["_w_ev"], res["_w_cv"]],
            seed=-1 if res["seed"] is None else int(res["seed"]), attack="covert",
            protocol=protocol, feature_set=feature_set, capture=stem)


def summarise(results: list[dict], *, block: int, B: int, bseed: int,
              level: float = 0.95, per_seed_ci: bool = True) -> dict:
    """JSON entry for one (capture, strategy): means over runs (the published keys
    fpr_heldout_benign / tpr_covert / auc / youden / H are kept), bootstrap CIs, and
    per-seed arrays whenever a model was trained or there is more than one run."""
    mean = lambda key: float(np.mean([r[key] for r in results]))
    entry = {"H": mean("H"),
             "fpr_heldout_benign": round(mean("fpr"), 4),
             "tpr_covert": round(mean("tpr"), 4),
             "auc": round(mean("auc"), 4),
             "youden": round(mean("youden"), 4),
             "fpr_adapt_val": (round(mean("fpr_adapt_val"), 4)
                               if "fpr_adapt_val" in results[0] else None),
             "n_runs": len(results),
             "seed": results[0]["seed"] if len(results) == 1 else None}
    if len(results) == 1:
        r = results[0]
        entry["ci95"] = block_boot_ci(r, block, B, bseed, level)
        entry["ci_method"] = f"moving-block bootstrap (block={block}, B={B})"
        entry.update({k: r[k] for k in ("n_eval_scored", "n_covert_scored", "alarms_eval",
                                         "alarms_covert")})
    else:
        entry["ci95"] = hier_boot_ci(results, block, B, bseed, level)
        entry["ci_method"] = (f"hierarchical bootstrap: seeds, then moving blocks "
                              f"(block={block}, B={B})")
        # [lo, hi] like ci95 (seed_tci returns (mean, lo, hi); the mean is the point value)
        entry["seed_tci95"] = {m: [round(x, 4) for x in
                                   seed_tci([r[m] for r in results], level)[1:]]
                               for m in METRICS}
        entry.update({k: results[0][k] for k in ("n_eval_scored", "n_covert_scored")})
    if len(results) > 1 or "epochs_run" in results[0]:
        ps = {"seed": [r["seed"] for r in results], "H": [r["H"] for r in results]}
        for m in METRICS:
            ps[m] = [round(float(r[m]), 6) for r in results]
        ps["alarms_eval"] = [r["alarms_eval"] for r in results]
        ps["alarms_covert"] = [r["alarms_covert"] for r in results]
        for k in ("epochs_run", "best_epoch", "best_val_mse"):
            if k in results[0]:
                ps[k] = [r[k] for r in results]
        if per_seed_ci:
            ps["ci95_block"] = [block_boot_ci(r, block, B, boot_seed(bseed, r["seed"]), level)
                                for r in results]
        entry["per_seed"] = ps
    if "at_source_H" in results[0]:
        entry["at_source_H"] = (results[0]["at_source_H"] if len(results) == 1
                                else [r["at_source_H"] for r in results])
    return entry


def timing_of(raw: dict[str, list[dict]]) -> dict:
    """Wall time per strategy (kept out of the result body so reruns compare equal)."""
    return {s: round(float(sum(r["seconds"] for r in rs)), 1) for s, rs in raw.items()}


def print_table(title: str, strat_entries: dict) -> None:
    print(f"    {title}")
    print(f"    {'strategy':16s} {'FPR':>7s} {'TPR':>7s} {'TPR-FPR':>8s} {'AUC':>7s}  "
          f"{'TPR-FPR 95% CI':>18s}")
    for s, r in strat_entries.items():
        ci = r["ci95"]["youden"]
        print(f"    {s:16s} {r['fpr_heldout_benign']:7.3f} {r['tpr_covert']:7.3f} "
              f"{r['youden']:8.3f} {r['auc']:7.3f}  [{ci[0]:7.3f},{ci[1]:7.3f}]")


def mean_over_captures(captures: dict, strategies) -> dict:
    out = {}
    for s in strategies:
        vals = [c["strategies"][s] for c in captures.values() if s in c["strategies"]]
        if vals:
            out[s] = {k: round(float(np.mean([v[k] for v in vals])), 4)
                      for k in ("fpr_heldout_benign", "tpr_covert", "youden", "auc")}
            out[s]["n_captures"] = len(vals)
    return out


# --------------------------------------------------------------------------- parallel units
def run_tasks(fn, arglist: list[tuple], jobs: int) -> list:
    """Run fn(*args) for each tuple, in-process (jobs <= 1) or in `jobs` spawned worker
    processes. Every unit sets up its own runtime and seeds, so results are identical
    either way; they are returned in input order."""
    if jobs <= 1 or len(arglist) <= 1:
        return [fn(*a) for a in arglist]
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=min(jobs, len(arglist)),
                             mp_context=mp.get_context("spawn")) as ex:
        futs = [ex.submit(fn, *a) for a in arglist]
        return [f.result() for f in futs]


def _capture_task(cfg: dict, stem: str, design: str, mseeds: list, opts: dict) -> dict | None:
    """One (design, capture) unit with the published model. Returns the JSON entries, the
    design summary, the per-window chart statistics for the score log, and timings."""
    setup_runtime(cfg)
    L = cfg["model"]["seq_len"]
    model, scaler, cols = load_model(cfg)
    split = load_split(cfg)
    src, _ = source_chart(cfg, model, scaler, cols, split["train"], split["calib"],
                          split["test"])
    cap = Capture(cfg, stem, cols)
    D = capture_design(cap.is_attack, design, opts["val_frac"], opts["adapt_blocks"],
                       opts["diag_chunks"], min_block=2 * L)
    if len(D["adapt_tr"]) < 2 * L or len(D["eval"]) < 2 * L or len(D["cov"]) < 2 * L:
        return None
    t0 = time.perf_counter()
    print(f"--- {stem} [{design}] (adapt-train {len(D['adapt_tr'])} / adapt-val "
          f"{len(D['adapt_va'])} / eval {len(D['eval'])} benign / {len(D['cov'])} covert)",
          flush=True)
    raw = evaluate_capture(cfg, cap, cols, model, scaler, src, D=D,
                           strategies=opts["strategies"], model_seeds=mseeds,
                           target_fpr=opts["target_fpr"], rolling_window=opts["rolling_window"],
                           ft_lr=opts["ft_lr"], ft_epochs=opts["ft_epochs"], log=None,
                           feature_set="all",
                           protocol="contiguous" if design == "contiguous"
                           else "interleaved_diagnostic")
    entries = {s: summarise(rs, block=opts["block"], B=opts["boot"],
                            bseed=boot_seed(stem, design, s))
               for s, rs in raw.items()}
    keep = ("seed", "_Y_ev", "_Y_cv", "_w_ev", "_w_cv")
    return {"design": design_summary(D, L), "entries": entries,
            "raw_log": {s: [{k: r[k] for k in keep} for r in rs] for s, rs in raw.items()},
            "timing": {"total": round(time.perf_counter() - t0, 1), **timing_of(raw)}}


# --------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--seeds", type=int, nargs="*", default=None,
                    help="seed list (default: cfg seeds); finetune / retrain use the first "
                         "--model-seeds of them")
    ap.add_argument("--model-seeds", type=int, default=5,
                    help="number of seeds for finetune / retrain (the other strategies are "
                         "deterministic given the published model)")
    ap.add_argument("--strategies", nargs="*", default=STRATEGIES)
    ap.add_argument("--captures", nargs="*", default=COVERT_CAPTURES)
    ap.add_argument("--target-fpr", type=float, default=0.05,
                    help="operating point set on adapt-val")
    ap.add_argument("--rolling-window", type=int, default=200)
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--adapt-blocks", type=int, default=10)
    ap.add_argument("--ft-lr", type=float, default=1e-4)
    ap.add_argument("--ft-epochs", type=int, default=20)
    ap.add_argument("--block", type=int, default=32, help="bootstrap block length (windows)")
    ap.add_argument("--boot", type=int, default=1000, help="bootstrap replicates")
    ap.add_argument("--no-diagnostic", action="store_true",
                    help="skip the interleaved diagnostic design")
    ap.add_argument("--diag-chunks", type=int, default=10)
    ap.add_argument("--diag-model-seeds", type=int, default=None,
                    help="seeds for finetune / retrain in the diagnostic (default: as main)")
    ap.add_argument("--jobs", type=int, default=1,
                    help="worker processes, one (design, capture) unit each; results do not "
                         "depend on this")
    args = ap.parse_args()

    cfg = load_config(args.config) if args.config else load_config()
    runtime = setup_runtime(cfg)
    seeds = args.seeds if args.seeds else list(cfg["seeds"])
    model_seeds = seeds[:args.model_seeds]
    diag_seeds = model_seeds if args.diag_model_seeds is None else seeds[:args.diag_model_seeds]
    L = cfg["model"]["seq_len"]
    res_dir = ensure_dir(cfg["paths"]["results_dir"])
    t_start = time.perf_counter()

    model, scaler, cols = load_model(cfg)
    split = load_split(cfg)
    src, src_d = source_chart(cfg, model, scaler, cols, split["train"], split["calib"],
                              split["test"])
    si = src_d["info"]
    print(f"source chart: H={src.H:.2f} ({si['calibration']['rule']}), held-in test alarms "
          f"{si['held_in_test']['alarms']}/{si['held_in_test']['n']}\n")

    log = ScoreLog(PHASE)
    common = dict(target_fpr=args.target_fpr, rolling_window=args.rolling_window,
                  ft_lr=args.ft_lr, ft_epochs=args.ft_epochs)
    designs = [("contiguous", model_seeds)]
    if not args.no_diagnostic:
        designs.append(("interleaved", diag_seeds))

    out = {"detector": DETECTOR, "detector_detail": DETECTOR_DETAIL,
           "features": {"set": "all", "n_features": len(cols),
                        "source": "published model (results/model/feature_columns.json)"},
           "error_vectors": "per segment and per partition: every sequence's causal context "
                            "stays inside one partition of one segment",
           "target_fpr": args.target_fpr, "rolling_window": args.rolling_window,
           "threshold_rule": "target-calibrated H = smallest H with alarm rate <= target_fpr "
                             "on adapt-val (bisection upper bracket); source uses the source H",
           "design": {"evaluation": "benign segment: first contiguous half = adaptation, "
                                    "second contiguous half = evaluation",
                      "adapt_split": "adapt_blocks (interleaved adapt-train / adapt-val chunks)",
                      "val_frac": args.val_frac, "adapt_blocks": args.adapt_blocks,
                      "min_block": 2 * L},
           "finetune": {"lr": args.ft_lr, "max_epochs": args.ft_epochs,
                        "scaler": "source", "init": "published weights"},
           "retrain": {"scaler": "refitted on adapt-train", "init": "fresh",
                       "max_epochs": cfg["model"]["max_epochs"]},
           "bootstrap": {"block": args.block, "B": args.boot, "level": 0.95},
           "seeds": seeds, "model_seeds": model_seeds,
           "strategies_list": list(args.strategies),
           "deterministic_strategies": [s for s in args.strategies if s not in MODEL_LEVEL],
           "source_chart": si, "captures": {}}

    tasks = [(stem, design, mseeds) for design, mseeds in designs for stem in args.captures]
    opts = {**common, "strategies": list(args.strategies), "val_frac": args.val_frac,
            "adapt_blocks": args.adapt_blocks, "diag_chunks": args.diag_chunks,
            "block": args.block, "boot": args.boot}
    results = run_tasks(_capture_task, [(cfg, s, d, m, opts) for s, d, m in tasks], args.jobs)
    timing: dict = {}
    for design, mseeds in designs:
        target = out["captures"] if design == "contiguous" else {}
        if design == "interleaved":
            print("=== DIAGNOSTIC: interleaved adaptation / evaluation chunks ===")
        for (stem, d, _), r in zip(tasks, results):
            if d != design:
                continue
            if r is None:
                print(f"  skip {stem}: too few windows")
                continue
            for s, rs in r["raw_log"].items():           # logged in task order: deterministic
                for res in rs:
                    _log(log, s, res, stem, "all",
                         "contiguous" if design == "contiguous" else "interleaved_diagnostic")
            target[stem] = {**r["design"], "strategies": r["entries"]}
            timing[f"{design}/{stem}"] = r["timing"]
            print_table(f"{stem} [{design}]", r["entries"])
            print(flush=True)
        if design == "contiguous":
            out["summary"] = mean_over_captures(target, args.strategies)
        else:
            out["diagnostic_interleaved"] = {
                "DIAGNOSTIC": True,
                "flag": "diagnostic only: adaptation and evaluation chunks alternate across "
                        "the benign segment, removing the within-capture time trend between "
                        "them; not the reported protocol",
                "n_chunks": args.diag_chunks, "model_seeds": mseeds,
                "captures": target, "summary": mean_over_captures(target, args.strategies)}

    print("=== summary (contiguous protocol): mean over covert captures ===")
    print(f"{'strategy':16s} {'FPR':>8s} {'TPR':>8s} {'TPR-FPR':>9s} {'AUC':>8s}")
    for s, v in out["summary"].items():
        print(f"{s:16s} {v['fpr_heldout_benign']:8.3f} {v['tpr_covert']:8.3f} "
              f"{v['youden']:9.3f} {v['auc']:8.3f}")

    out["notes"] = [
        "falsifying and modifying captures contain no benign windows, so no strategy can be "
        "adapted from the capture alone",
        "covert segment precedes the benign segment in every covert capture: AUC mixes "
        "content with time-in-capture; read the operating-point columns",
    ]
    out["provenance"] = {**provenance(cfg), **runtime}
    out["provenance"]["timing_s"] = {"total": round(time.perf_counter() - t_start, 1),
                                     **timing}
    dst = Path(res_dir) / f"{PHASE}.json"
    json.dump(out, open(dst, "w"), indent=2)
    sp = log.save(res_dir)
    print(f"\nwrote {dst}\nwrote {sp}  ({out['provenance']['timing_s']['total']:.0f}s)")


if __name__ == "__main__":
    main()
