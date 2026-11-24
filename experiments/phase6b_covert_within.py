"""Phase 6b (v2): within-capture covert detectability on the timing subspace, TCN-AE included.

The covert *injection* (phase6/7/8) transplants covert timing rows from a covert capture
into Normal-capture windows; because the covert capture's benign timing already differs
from the Normal capture (capture of origin), that injection AUC overstates covert
detectability. Here covert detection is measured within each covert capture: genuine
covert windows vs the SAME capture's benign segment, on the five period-relative timing
features only (the chiller physical stream in the covert captures is a dummy generator).

Design (R1.1, R2.13)
  * Benign segment (attack_type == "normal"), in time order, is cut with
    time_blocks(n_benign, (0.7, 0.15, 0.15)) into interleaved train / calib / test chunks
    (relative indices mapped back to absolute window indices of the capture).
  * A Standardizer is fit on the timing columns of the benign TRAIN chunks only.
  * Detectors: the four per-window baselines (all_detectors(seed), fit on benign-train
    rows) and a TCN-AE (fit_tcn on the standardized timing matrix; train sequences within
    benign-train runs, early stopping on sequences within calib runs; bottleneck
    latent_for(5) = 2).
  * Scoring without context contamination: benign test windows are scored with sequences
    confined to the test chunks; covert windows with sequences confined to the covert
    segment. A guard band of GUARD windows on each side of every covert/benign label
    boundary is dropped everywhere (fit, calibration and scoring), and so is every window
    whose timing look-back (`_timing_ctx_start`, up to one hour of update intervals)
    starts in the other segment. Sequences never cross a time gap in the window stream
    either.
  * All detectors are scored on the SAME common scorable set (windows that have a full
    TCN context), so their AUCs are directly comparable.
  * Seeds: cfg["seeds"]. Per detector and capture: per-seed AUCs, mean, seed t-CI, and a
    moving-block bootstrap CI over windows (block 16) for the seed-42 run.
  * No best-of-N-on-test column. Instead, a leave-one-capture-out (LOCO) selected
    detector: for each held-out capture, the detector with the highest mean AUC on the
    other two captures, evaluated on the held-out capture.
  * Negative control (time in capture): benign test windows split at their temporal
    median into the half nearer the covert segment (pseudo-positive) and the far half;
    the AUC of that pseudo-task shows how much separation time position alone produces.
  * Supplement: TCN latent {2, 4} sensitivity (robustness only, never used to select).
  * TCN-minus-baseline AUC differences (per seed, seed t-CI, paired hierarchical
    bootstrap over seeds and window blocks), for the pre-stated decision rule "a TCN
    covert advantage is claimed only if the within-capture CI of the difference
    excludes 0" (an advantage needs hier_boot.lo > 0; excludes_0 is also true when the
    TCN is significantly worse).
  * Diagnostics: per-capture separability ceilings (tie structure of the inputs) and
    feature_validity (shares of placeholder / stale timing rows and identical-row runs
    that cross the covert/benign boundary), which show when the AUCs measure the
    feature extractor rather than the covert channel.

Per-window scores: results/scores/phase6b_covert_within.parquet (window_idx = row of the
capture's labeled parquet sorted by _window_start; y = 1 covert, 0 benign test). The
time-in-capture control is recomputable from the y == 0 rows.

Run: python -m experiments.phase6b_covert_within [--seeds ...] [--latents 2 4]
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import torch

from src.config import ensure_dir, get_device, load_config
from src.eval.heldout import TIMING_COLS
from src.eval.scores import ScoreLog
from src.eval.stats import auc, block_bootstrap_auc, hierarchical_bootstrap_diff, seed_tci
from src.models.baselines import all_detectors
from src.models.dataset import Standardizer, block_sequences_indexed, load_labeled, time_blocks
from src.models.tcn_ae import reconstruction_error
from src.models.train import fit_tcn, latent_for, seed_everything
from src.provenance import provenance

CCA_FILES = ["CCA-plaintext", "CCA-hash", "CCA-encryption"]
BASELINES = ["PCA", "IsolationForest", "OCSVM", "DenseAE"]
TCN = "TCN-AE"
DETN = BASELINES + [TCN]
GUARD = 2
SPLIT = (0.7, 0.15, 0.15)
BOOT_BLOCK = 16
PHASE = "phase6b_covert_within"


# ----------------------------------------------------------------------------- data
@dataclass
class CaptureSplit:
    stem: str
    raw: np.ndarray            # (n, 5) raw timing matrix, rows = capture windows in time order
    attack_type: np.ndarray    # (n,) labels
    Xs: np.ndarray             # (n, 5) standardized with the benign-train scaler
    scaler: Standardizer
    benign: np.ndarray         # absolute indices of benign windows (guard band removed)
    covert: np.ndarray         # absolute indices of covert windows (guard band removed)
    train: np.ndarray          # absolute benign-train indices
    calib: np.ndarray          # absolute benign-calibration indices
    test: np.ndarray           # absolute benign-test indices
    n_guard: int               # windows dropped by the guard band
    n_time_breaks: int         # time gaps in the window stream (sequences never cross them)
    vmap: np.ndarray           # (n,) virtual index: a hole is inserted at every time gap
    covert_before_benign: bool


def _guard_mask(at: np.ndarray, guard: int) -> np.ndarray:
    """True for windows within `guard` windows of a covert <-> benign label boundary."""
    n = len(at)
    drop = np.zeros(n, bool)
    for b in np.where(at[1:] != at[:-1])[0] + 1:          # at[b-1] != at[b]
        if {at[b - 1], at[b]} == {"covert", "normal"}:
            drop[max(0, b - guard):min(n, b + guard)] = True
    return drop


def _lookback_cross_mask(df: pl.DataFrame, at: np.ndarray) -> np.ndarray:
    """True for windows whose timing look-back (src/features/windowize.py: up to K update
    intervals within LOOKBACK_MAX_S) starts in a window with a different label, i.e. whose
    timing features mix covert and benign update intervals."""
    n = len(at)
    if "_timing_ctx_start" not in df.columns:
        return np.zeros(n, bool)
    ctx = df["_timing_ctx_start"].cast(pl.Float64).to_numpy()
    ws = df["_window_start"].cast(pl.Float64).to_numpy()
    ok = ~np.isnan(ctx)
    k = np.clip(np.searchsorted(ws, np.where(ok, ctx, 0.0), side="right") - 1, 0, n - 1)
    return ok & (at[k] != at)


def _time_breaks(ws: np.ndarray) -> np.ndarray:
    """Positions b where window b does not follow window b-1 at the nominal stride."""
    if len(ws) < 3:
        return np.zeros(0, int)
    if np.issubdtype(ws.dtype, np.number):            # epoch seconds
        t = ws.astype(np.float64)
    else:                                             # datetime64
        t = ws.astype("datetime64[ns]").astype(np.int64).astype(np.float64)
    d = np.diff(t)
    stride = np.median(d)
    return np.where(d > 1.5 * stride)[0] + 1


def load_capture(stem: str, cfg: dict, guard: int = GUARD) -> CaptureSplit | None:
    p = Path(cfg["paths"]["processed_dir"]) / f"{stem}.labeled.parquet"
    if not p.exists():
        return None
    df = load_labeled(stem, cfg["paths"]["processed_dir"])
    at = df["attack_type"].to_numpy().astype(str)
    raw = df.select([pl.col(c).cast(pl.Float64) for c in TIMING_COLS]).to_numpy()
    drop = _guard_mask(at, guard) | _lookback_cross_mask(df, at)
    benign = np.where((at == "normal") & ~drop)[0]
    covert = np.where((at == "covert") & ~drop)[0]
    if len(benign) < 40 or len(covert) < 10:
        return None
    # time-block the benign segment (relative indices -> absolute window indices)
    tr, ca, te = time_blocks(len(benign), SPLIT, embargo=0)
    train, calib, test = benign[tr], benign[ca], benign[te]
    scaler = Standardizer().fit(raw[train], TIMING_COLS)
    Xs = scaler.transform(raw)
    breaks = _time_breaks(df["_window_start"].to_numpy())
    hole = np.zeros(len(at), int)
    hole[breaks] = 1
    vmap = np.arange(len(at)) + np.cumsum(hole)
    return CaptureSplit(stem, raw, at, Xs, scaler, benign, covert, train, calib, test,
                        int(drop.sum()), int(len(breaks)), vmap,
                        bool(np.median(covert) < np.median(benign)))


def virtual_matrix(X: np.ndarray, vmap: np.ndarray) -> np.ndarray:
    """Spread rows of X over the virtual index space (zero rows at the time-gap holes), so
    the shared run-based sequence builders split sequences at time gaps."""
    Xv = np.zeros((int(vmap[-1]) + 1, X.shape[1]), dtype=np.float32)
    Xv[vmap] = X
    return Xv


def _to_abs(vmap: np.ndarray, last_v: np.ndarray) -> np.ndarray:
    pos = np.searchsorted(vmap, last_v)
    if len(pos) and not np.array_equal(vmap[pos], last_v):
        raise RuntimeError("virtual index does not map back to a window")
    return pos.astype(int)


def scorable(cs: CaptureSplit, L: int) -> tuple[np.ndarray, np.ndarray]:
    """Absolute indices of benign-test and covert windows that have a full L-window context
    inside their own segment (test chunks / covert segment), in time order."""
    Xv = virtual_matrix(cs.Xs, cs.vmap)
    out = []
    for idx in (cs.test, cs.covert):
        _, last = block_sequences_indexed(Xv, cs.vmap[idx], L)
        out.append(_to_abs(cs.vmap, last))
    return out[0], out[1]


def tcn_scores(model, Xs: np.ndarray, vmap: np.ndarray, idx: np.ndarray, L: int,
               expect: np.ndarray) -> np.ndarray:
    """Sum of last-step squared reconstruction errors for the windows of `idx` with a full
    context inside `idx`'s runs; checked to align with `expect` (absolute indices)."""
    seqs, last = block_sequences_indexed(virtual_matrix(Xs, vmap), vmap[idx], L)
    if not np.array_equal(_to_abs(vmap, last), expect):
        raise RuntimeError("TCN scorable windows do not match the common scorable set")
    return reconstruction_error(model, torch.tensor(seqs)).numpy().sum(axis=1)


def fit_capture_tcn(cs: CaptureSplit, cfg: dict, seed: int, latent: int):
    Xv = virtual_matrix(cs.Xs, cs.vmap)
    return fit_tcn(Xv, cs.vmap[cs.train], cs.vmap[cs.calib], cfg["model"], seed,
                   latent=latent, device=get_device(cfg))


def fit_baselines(cs: CaptureSplit, seed: int) -> dict:
    seed_everything(seed)
    dets = all_detectors(seed)
    for d in dets.values():
        d.fit(cs.Xs[cs.train])
    return dets


# ------------------------------------------------------------------------- summaries
def _r(x, k: int = 6):
    return None if x is None else round(float(x), k)


def summarize(vals: list[float]) -> dict:
    m, lo, hi = seed_tci(vals)
    return {"mean": _r(m, 4), "ci95": _r((hi - lo) / 2, 4), "ci_lo": _r(lo), "ci_hi": _r(hi),
            "per_seed": [_r(v) for v in vals]}


def oracle_auc(keys: list[bytes], y: np.ndarray) -> float:
    """In-sample separability ceiling: AUC of the empirical likelihood ratio over IDENTICAL
    inputs (uses the labels, so it is a bound, not a detector). No detector whose score is
    a deterministic function of the same input can exceed it on these windows."""
    y = np.asarray(y).astype(bool)
    P, N = int(y.sum()), int((~y).sum())
    cp: dict = {}
    cn: dict = {}
    for k, yy in zip(keys, y):
        d = cp if yy else cn
        d[k] = d.get(k, 0) + 1
    lr = np.array([(cp.get(k, 0) / P) / (cn[k] / N) if cn.get(k, 0) else np.inf for k in keys])
    return auc(y, lr)


ORACLE_RES = 0.01   # benign-train SD; inputs closer than this count as identical


def separability(cs: CaptureSplit, ben_w: np.ndarray, cov_w: np.ndarray, L: int) -> dict:
    """Tie structure of the timing inputs and the in-sample ceilings for row-level
    (baselines) and L-window-sequence-level (TCN) detectors, for exact raw equality and
    at a resolution of ORACLE_RES benign-train SD (standardized inputs rounded)."""
    q = np.round(cs.Xs / ORACLE_RES).astype(np.int64)
    y = np.r_[np.zeros(len(ben_w), int), np.ones(len(cov_w), int)]
    out = {}
    for tag, M in (("", cs.raw), ("_res", q)):
        row = lambda idx: [np.ascontiguousarray(M[i]).tobytes() for i in idx]
        seq = lambda idx: [np.ascontiguousarray(M[i - L + 1:i + 1]).tobytes() for i in idx]
        rb, rc, rt = row(ben_w), row(cov_w), set(row(cs.train))
        sb, sc = seq(ben_w), seq(cov_w)
        srb, src_ = set(rb), set(rc)
        out |= {
            f"n_unique_rows_benign_test{tag}": len(srb), f"n_unique_rows_covert{tag}": len(src_),
            f"n_unique_seqs_benign_test{tag}": len(set(sb)), f"n_unique_seqs_covert{tag}": len(set(sc)),
            f"covert_share_row_in_benign_test{tag}": _r(np.mean([k in srb for k in rc]), 4),
            f"covert_share_row_in_benign_train{tag}": _r(np.mean([k in rt for k in rc]), 4),
            f"benign_test_share_row_in_covert{tag}": _r(np.mean([k in src_ for k in rb]), 4),
            f"oracle_auc_row{tag}": _r(oracle_auc(rb + rc, y), 4),
            f"oracle_auc_sequence{tag}": _r(oracle_auc(sb + sc, y), 4),
        }
    out["resolution_sd"] = ORACLE_RES
    out["note"] = ("in-sample ceilings from the empirical likelihood ratio over identical inputs "
                   "(labels used, so bounds, not detectors): no per-window detector can exceed "
                   "oracle_auc_row and no detector scoring the L-window sequence can exceed "
                   "oracle_auc_sequence. '_res' keys treat standardized inputs that agree to "
                   "resolution_sd benign-train SD as identical: they bound detectors that are "
                   "insensitive below that resolution, so an observed AUC above the '_res' "
                   "ceiling rests on sub-resolution input differences (AUC is rank-based)")
    return out


def feature_validity(cs: CaptureSplit, ben_w: np.ndarray, cov_w: np.ndarray, L: int) -> dict:
    """Extractor-artefact diagnostics of the raw timing rows (no detector involved).

    placeholder: all five timing columns exactly 0 -- the row windowize._timing writes when
      fewer than two poll rounds have been detected (a genuine row has iat_err_abs > 0).
    stale: row identical to the preceding window's row. Consecutive windows are one stride
      (30 s) apart and the features use the trailing K poll rounds (~20 s at the ~1 s round
      period), so an exact repeat means no new round was detected and the window carries an
      old row; a run of identical rows can then carry one segment's timing across a
      covert/benign label boundary, far beyond the guard band.
    constant_context: the window's whole L-window TCN input is one repeated row.
    """
    R = cs.raw
    same = np.r_[False, np.all(R[1:] == R[:-1], axis=1)]
    zero = np.all(R == 0, axis=1)
    cum = np.r_[0, np.cumsum(same)]
    out: dict = {}
    for tag, idx in (("benign_test", ben_w), ("covert", cov_w), ("benign_train", cs.train)):
        idx = np.asarray(idx, int)
        out[f"share_placeholder_{tag}"] = _r(zero[idx].mean(), 4) if len(idx) else None
        out[f"share_stale_{tag}"] = _r(same[idx].mean(), 4) if len(idx) else None
        ok = idx[idx >= L - 1]
        cc = (cum[ok + 1] - cum[ok - L + 2]) == L - 1
        out[f"share_constant_context_{tag}"] = _r(cc.mean(), 4) if len(ok) else None
    starts = np.flatnonzero(~same)
    ends = np.r_[starts[1:], len(R)]
    out["longest_identical_run"] = int((ends - starts).max()) if len(starts) else 0
    cross = []
    for a, b in zip(starts, ends):
        labs = set(cs.attack_type[a:b].tolist())
        if {"covert", "normal"} <= labs:
            cross.append({"first_window": int(a), "last_window": int(b - 1),
                          "n_covert": int(np.sum(cs.attack_type[a:b] == "covert")),
                          "n_normal": int(np.sum(cs.attack_type[a:b] == "normal")),
                          "placeholder": bool(zero[a])})
    out["identical_runs_crossing_label_boundary"] = cross
    out["note"] = ("raw-feature diagnostics: placeholder = all-zero timing row (no poll rounds "
                   "detected); stale = row identical to the previous window's; large shares mean "
                   "the AUCs measure the feature extractor, not the covert channel")
    return out


def time_control(y: np.ndarray, widx: np.ndarray, s: np.ndarray, covert_first: bool) -> float:
    """AUC of 'benign half nearer the covert segment' vs 'far half' among benign test windows."""
    ben = ~y.astype(bool)
    w, sc = widx[ben], s[ben]
    order = np.argsort(w, kind="stable")
    w, sc = w[order], sc[order]
    h = len(w) // 2
    near = np.zeros(len(w), int)
    if covert_first:
        near[:h] = 1
    else:
        near[len(w) - h:] = 1
    return auc(near, sc)


def capture_result(cs: CaptureSplit, cfg: dict, seeds: list[int], latents: list[int],
                   boot_B: int, log: ScoreLog) -> dict:
    L = cfg["model"]["seq_len"]
    lat0 = latent_for(len(TIMING_COLS), cfg["model"]["latent_dim"])
    lats = sorted(set([lat0] + list(latents)))
    tname = {k: (TCN if k == lat0 else f"{TCN}[latent={k}]") for k in lats}
    ben_w, cov_w = scorable(cs, L)
    widx = np.r_[ben_w, cov_w]
    y = np.r_[np.zeros(len(ben_w), int), np.ones(len(cov_w), int)]
    Xsc = cs.Xs[widx]
    boot_seed = 42 if 42 in seeds else seeds[0]

    names = DETN + [tname[k] for k in lats if k != lat0]
    aucs = {d: [] for d in names}
    ctrl = {d: [] for d in names}
    pairs = {d: [] for d in names}          # (y, score) per seed, for the paired bootstrap
    boot = {}
    for seed in seeds:
        t0 = time.perf_counter()
        scores = {name: det.score(Xsc) for name, det in fit_baselines(cs, seed).items()}
        for k in lats:
            model = fit_capture_tcn(cs, cfg, seed, k)
            sb = tcn_scores(model, cs.Xs, cs.vmap, cs.test, L, ben_w)
            sc = tcn_scores(model, cs.Xs, cs.vmap, cs.covert, L, cov_w)
            scores[tname[k]] = np.r_[sb, sc]
        for d in names:
            s = np.asarray(scores[d], float)
            if not np.all(np.isfinite(s)):
                raise RuntimeError(f"{cs.stem} seed {seed} {d}: non-finite scores")
            aucs[d].append(auc(y, s))
            ctrl[d].append(time_control(y, widx, s, cs.covert_before_benign))
            pairs[d].append((y, s))
            log.add(detector=d, y=y, score=s, window_idx=widx, seed=seed, attack="covert",
                    protocol="within_capture", feature_set="timing5", capture=cs.stem)
            if seed == boot_seed:
                a, lo, hi = block_bootstrap_auc(y, s, block=BOOT_BLOCK, B=boot_B, seed=0)
                boot[d] = {"auc": _r(a), "lo": _r(lo), "hi": _r(hi)}
        print(f"  {cs.stem:16s} seed {seed:>3d}: " +
              " ".join(f"{d}={aucs[d][-1]:.3f}" for d in names) +
              f"  ({time.perf_counter() - t0:.1f}s)", flush=True)

    iae = TIMING_COLS.index("timing_iat_err_abs")
    out = {
        "n_benign_test": int(len(ben_w)), "n_covert": int(len(cov_w)),
        "n_benign_segment": int(len(cs.benign)), "n_covert_segment": int(len(cs.covert)),
        "n_benign_train": int(len(cs.train)), "n_benign_calib": int(len(cs.calib)),
        "n_benign_test_chunks": int(len(cs.test)), "n_guard_dropped": cs.n_guard,
        "n_time_breaks": cs.n_time_breaks, "covert_before_benign": cs.covert_before_benign,
        "median_iat_err_abs": {"covert": _r(np.nanmedian(cs.raw[cs.covert, iae]), 4),
                               "benign": _r(np.nanmedian(cs.raw[cs.benign, iae]), 4)},
        "bootstrap_seed": boot_seed,
        "separability": separability(cs, ben_w, cov_w, L),
        "feature_validity": feature_validity(cs, ben_w, cov_w, L),
    }
    for d in DETN:
        out[d] = summarize(aucs[d]) | {"block_bootstrap": boot[d]}
    out["time_control"] = {
        "definition": "benign test windows split at their temporal median; pseudo-positive "
                      "= half nearer the covert segment; AUC 0.5 = no time-position signal",
        **{d: summarize(ctrl[d]) | {"folded_mean": _r(np.mean([max(a, 1 - a) for a in ctrl[d]]), 4)}
           for d in names}}
    out["latent_sensitivity"] = {
        "primary_latent": lat0,
        **{f"latent={k}": summarize(aucs[tname[k]]) | {"block_bootstrap": boot[tname[k]]}
           for k in lats}}
    diffs = {}
    for b in BASELINES:
        dv = [a - c for a, c in zip(aucs[TCN], aucs[b])]
        pt, lo, hi = hierarchical_bootstrap_diff(pairs[TCN], pairs[b], paired=True,
                                                 block=BOOT_BLOCK, B=boot_B, seed=0)
        diffs[b] = summarize(dv) | {"hier_boot": {"diff": _r(pt), "lo": _r(lo), "hi": _r(hi)},
                                    "excludes_0": bool(lo > 0 or hi < 0)}
    out["tcn_minus_baseline"] = diffs
    return out


def loco(per_capture: dict) -> dict:
    """Leave-one-capture-out detector selection (selection never sees the held-out capture)."""
    caps = list(per_capture)
    res = {}
    for held in caps:
        others = [c for c in caps if c != held]
        if not others:
            continue
        sel_score = {d: float(np.mean([per_capture[c][d]["per_seed"] for c in others])) for d in DETN}
        best = max(DETN, key=lambda d: (sel_score[d], -DETN.index(d)))
        res[held] = {"selected": best, "selection_auc_other_captures": _r(sel_score[best], 4),
                     "heldout_auc": per_capture[held][best]["mean"],
                     "heldout_ci95": per_capture[held][best]["ci95"],
                     "heldout_per_seed": per_capture[held][best]["per_seed"]}
    if res:
        res["mean_over_captures"] = _r(np.mean([v["heldout_auc"] for v in res.values()]), 4)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default=None)
    ap.add_argument("--seeds", type=int, nargs="*", default=None, help="default: cfg['seeds']")
    ap.add_argument("--latents", type=int, nargs="*", default=[2, 4],
                    help="TCN latent sizes (sensitivity); latent_for(5) is the primary model")
    ap.add_argument("--captures", nargs="*", default=CCA_FILES)
    ap.add_argument("--guard", type=int, default=GUARD)
    ap.add_argument("--boot", type=int, default=2000, help="bootstrap replicates")
    args = ap.parse_args()
    cfg = load_config(args.config) if args.config else load_config()
    seeds = args.seeds if args.seeds else list(cfg["seeds"])
    seed_everything(seeds[0])
    t_start = time.perf_counter()

    log = ScoreLog(PHASE)
    per_capture = {}
    for stem in args.captures:
        cs = load_capture(stem, cfg, args.guard)
        if cs is None:
            print(f"skip {stem}: missing or too few windows")
            continue
        print(f"{stem}: benign {len(cs.benign)} (train {len(cs.train)}, calib {len(cs.calib)}, "
              f"test {len(cs.test)}), covert {len(cs.covert)}, guard dropped {cs.n_guard}, "
              f"time breaks {cs.n_time_breaks}", flush=True)
        per_capture[stem] = capture_result(cs, cfg, seeds, args.latents, args.boot, log)

    summary = {d: _r(np.mean([v[d]["mean"] for v in per_capture.values()]), 4) for d in DETN}
    summary_seed = {d: summarize(list(np.mean([v[d]["per_seed"] for v in per_capture.values()], axis=0)))
                    for d in DETN}     # mean over captures per seed -> t-CI over seeds
    loco_res = loco(per_capture)

    print(f"\n{'capture':16s} {'n_ben':>6s} {'n_cov':>6s} " + " ".join(f"{d:>16s}" for d in DETN))
    for s, v in per_capture.items():
        print(f"{s:16s} {v['n_benign_test']:6d} {v['n_covert']:6d} " +
              " ".join(f"{v[d]['mean']:.3f}+/-{v[d]['ci95']:.3f}".rjust(16) for d in DETN))
    print(f"{'MEAN':16s} {'':>6s} {'':>6s} " + " ".join(f"{summary[d]:16.3f}" for d in DETN))
    print("\nseparability ceilings, exact | at 0.01 SD (unique rows ben/cov; covert rows in benign "
          "test; oracle row/seq AUC):")
    for s, v in per_capture.items():
        q = v["separability"]
        print(f"  {s:16s} " + " | ".join(
            f"{q['n_unique_rows_benign_test' + t]}/{q['n_unique_rows_covert' + t]} "
            f"{q['covert_share_row_in_benign_test' + t]:.3f} "
            f"{q['oracle_auc_row' + t]:.3f}/{q['oracle_auc_sequence' + t]:.3f}" for t in ("", "_res")))
    print("\nfeature validity (share placeholder / stale / constant TCN context; benign test | covert):")
    for s, v in per_capture.items():
        q = v["feature_validity"]
        print(f"  {s:16s} " + " | ".join(
            f"{q['share_placeholder_' + t]:.3f}/{q['share_stale_' + t]:.3f}/"
            f"{q['share_constant_context_' + t]:.3f}" for t in ("benign_test", "covert")) +
            f"  longest identical run {q['longest_identical_run']}, runs crossing the label "
            f"boundary: {[(r['n_covert'], r['n_normal']) for r in q['identical_runs_crossing_label_boundary']]}")
    print("\ntime-in-capture control (near-vs-far benign AUC, mean over seeds):")
    for s, v in per_capture.items():
        print(f"  {s:16s} " + " ".join(f"{d}={v['time_control'][d]['mean']:.3f}" for d in DETN))
    print("\nleave-one-capture-out selection:")
    for k, v in loco_res.items():
        if isinstance(v, dict):
            print(f"  held-out {k:16s} -> {v['selected']:16s} AUC {v['heldout_auc']:.3f}")
    print(f"  mean over captures: {loco_res.get('mean_over_captures')}")
    print("\nTCN-AE minus baseline (seed mean [paired hierarchical bootstrap CI]):")
    for s, v in per_capture.items():
        t = v["tcn_minus_baseline"]
        print(f"  {s:16s} " + " ".join(
            f"{b}={t[b]['mean']:+.3f}[{t[b]['hier_boot']['lo']:+.3f},{t[b]['hier_boot']['hi']:+.3f}]"
            for b in BASELINES))

    res = ensure_dir(cfg["paths"]["results_dir"])
    out = {"within_capture": True, "subspace": "period_relative_timing", "version": 2,
           "seeds": seeds, "timing_cols": TIMING_COLS, "detectors": DETN,
           "guard_band": args.guard, "split_fractions": list(SPLIT),
           "seq_len": cfg["model"]["seq_len"],
           "tcn_latent": latent_for(len(TIMING_COLS), cfg["model"]["latent_dim"]),
           "latents": args.latents, "bootstrap": {"B": args.boot, "block": BOOT_BLOCK},
           "per_capture": per_capture, "mean_over_captures": summary,
           "mean_over_captures_seed_ci": summary_seed, "loco": loco_res,
           "provenance": provenance(cfg)}
    dst = Path(res) / f"{PHASE}.json"
    with open(dst, "w") as f:
        json.dump(out, f, indent=2)
    sp = log.save(res)
    print(f"\nsaved {dst}\nsaved {sp}\nwall time {time.perf_counter() - t_start:.1f}s")


if __name__ == "__main__":
    main()
