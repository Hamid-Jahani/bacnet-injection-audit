"""Phase 12b: which features carry the cross-capture shift? A feature-set factorial.

Detector in every cell: TCN-AE + MCUSUM (Ledoit-Wolf reference, allowance k, non-latching
reset), retrained from scratch on the Normal capture with the cell's feature set:

  all             every master feature (the published configuration)
  no_calendar     minus hour/day-of-week sin/cos (dow has a tiny benign std: the benign
                  capture spans Fri-Sat, so other weekdays standardise to the clip value)
  no_placeholder  minus the chiller physical columns, every feature derived from them and
                  the placeholder indicators (flow_is_missing, bacnet_obj_diversity): in the
                  covert captures the chiller stream is a placeholder generator, so these
                  columns are null / imputed or encode that absence
  neither         minus both groups
(src/features/groups.FEATURE_SETS.)

Per cell and seed (train_tcn on the Normal capture's TRAIN block, early stop on CALIB):
  * MCUSUM reference on TRAIN-block errors, H by the ARL0 rule on CALIB-block errors
    (partition_errors: context within blocks), as in phase 4.
  * held-in FPR: alarms on the Normal TEST block, with a Clopper-Pearson 95% interval.
  * covert captures: alarm fraction on the benign segment and on the covert segment, each
    with its own context (no sequence crosses the segment boundary).
  * falsifying / modifying captures: alarm fraction (flagged NOT interpretable when the
    cell removes the chiller columns those attacks write).
  * the phase-12 adaptation strategies, imported from experiments.phase12_drift_adaptation
    (contiguous protocol); finetune / retrain only for the first --model-seeds seeds.

No-retraining diagnostic with the PUBLISHED model: per feature group, the median |z|
(source Standardizer, clipped at +-10) on each covert capture's benign segment vs the
Normal TRAIN block, and each group's share of the corr-max decomposition
(src/explain/corrmax.py) of (i) the instantaneous Mahalanobis increment G^2 and (ii) the
MCUSUM chart statistic Y^2 (decomposition of the chart state S_n, rows sum to Y_n^2).
The same shares are also reported for the features that are CONSTANT on the Normal train
block (overlay across the groups): the Standardizer gives them unit std, so any change on
the target capture is measured in raw units.

Run: python -m experiments.phase12b_feature_factorial [--seeds ...] [--cells ...]
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np

from experiments.phase12_drift_adaptation import (
    COVERT_CAPTURES, DETECTOR, DETECTOR_DETAIL, STRATEGIES, Capture,
    boot_seed, capture_design, chart_run, design_summary, evaluate_capture,
    mean_over_captures, run_tasks, runs_of, segments, setup_runtime, source_chart,
    summarise, timing_of)
from src.config import ensure_dir, load_config
from src.eval.heldout import normal_raw
from src.eval.runner import load_model, load_split, partition_errors
from src.eval.scores import ScoreLog
from src.eval.stats import auc as auc_fn, seed_tci
from src.explain.corrmax import corrmax_contributions
from src.features.groups import (FEATURE_SETS, NETWORKISH_EXACT, calendar, placeholder,
                                 timing)
from src.models.dataset import master_features
from src.models.train import train_tcn
from src.monitor.mcusum import MCUSUM
from src.provenance import provenance

PHASE = "phase12b_feature_factorial"
FILES = ["Normal-traffic", "Falsifying-in-chiller", "Modifying-in-chiller",
         "CCA-plaintext", "CCA-hash", "CCA-encryption"]
ATTACK_CAPTURES = {"Falsifying-in-chiller": "falsifying", "Modifying-in-chiller": "modifying"}
CELLS = list(FEATURE_SETS)
NO_CHILLER_CELLS = {"no_placeholder", "neither"}


# --------------------------------------------------------------------------- groups
def group_map(cols: list[str]) -> dict[str, list[str]]:
    """Disjoint feature groups (precedence: calendar, placeholder, timing, bacnet,
    network, hvac_other)."""
    taken: set[str] = set()

    def take(names):
        g = [c for c in names if c not in taken]
        taken.update(g)
        return g

    out = {"calendar": take(calendar(cols)),
           "placeholder": take(placeholder(cols)),
           "timing": take(timing(cols)),
           "bacnet": take([c for c in cols if c.startswith("bacnet_")]),
           "network": take([c for c in cols if c in NETWORKISH_EXACT])}
    out["hvac_other"] = take(cols)
    return {g: v for g, v in out.items() if v}


# --------------------------------------------------------------------------- diagnostic
def chart_states(chart: MCUSUM, E: np.ndarray, last: np.ndarray, H: float) -> np.ndarray:
    """MCUSUM state vectors S_n (Y_n = sqrt(S_n' Sinv S_n)), same recursion and
    non-latching reset as MCUSUM.run, each contiguous run of `last` from a zero state."""
    d = E.shape[1]
    out = np.zeros_like(E, dtype=float)
    for sl in runs_of(last):
        S = np.zeros(d)
        for n, e in enumerate(E[sl]):
            Sx = S + (e - chart.mu0)
            C = float(np.sqrt(max(Sx @ chart.Sinv @ Sx, 0.0)))
            S = np.zeros(d) if C <= chart.k else Sx * (1.0 - chart.k / C)
            out[sl.start + n] = S
            if float(np.sqrt(max(S @ chart.Sinv @ S, 0.0))) > H:
                S = np.zeros(d)
    return out


def _abs_z_stats(Z: np.ndarray, cols: list[str], groups: dict, clip: float) -> dict:
    ix = {c: i for i, c in enumerate(cols)}
    med, frac = {}, {}
    for g, names in groups.items():
        a = np.abs(Z[:, [ix[c] for c in names]])
        med[g] = round(float(np.median(a)), 4)
        frac[g] = round(float((a >= clip - 1e-9).mean()), 4)
    per_feat = np.median(np.abs(Z), axis=0)
    top = np.argsort(-per_feat)[:10]
    return {"median_abs_z": med, "frac_at_clip": frac,
            "top_features_median_abs_z": [[cols[j], round(float(per_feat[j]), 3)] for j in top]}


def _shares(C: np.ndarray, cols: list[str], groups: dict) -> tuple[dict, list]:
    ix = {c: i for i, c in enumerate(cols)}
    tot = float(C.sum())
    sh = {g: round(float(C[:, [ix[c] for c in names]].sum()) / tot, 4) if tot > 0 else None
          for g, names in groups.items()}
    per_feat = C.sum(axis=0) / tot if tot > 0 else np.zeros(C.shape[1])
    top = np.argsort(-per_feat)[:10]
    return sh, [[cols[j], round(float(per_feat[j]), 4)] for j in top]


def corrmax_block(chart: MCUSUM, E: np.ndarray, last: np.ndarray, cols, groups,
                  overlay: dict | None = None) -> dict:
    """`overlay`: extra, possibly overlapping feature sets whose shares are reported
    separately (they cut across the disjoint `groups`)."""
    G = corrmax_contributions(E, chart.mu0, chart.Sinv)              # rows sum to G^2
    S = chart_states(chart, E, last, chart.H)
    Cy = corrmax_contributions(S, np.zeros(E.shape[1]), chart.Sinv)  # rows sum to Y^2
    Y, _ = chart_run(chart, E, last, chart.H)
    if not np.allclose(np.sqrt(np.maximum(Cy.sum(axis=1), 0)), Y, rtol=1e-6, atol=1e-6):
        raise RuntimeError("chart-state recursion does not reproduce MCUSUM.run")
    g_sh, g_top = _shares(G, cols, groups)
    y_sh, y_top = _shares(Cy, cols, groups)
    out = {"n": int(len(E)), "share_G2": g_sh, "share_Y2": y_sh,
           "top_features_G2": g_top, "top_features_Y2": y_top,
           "median_G": round(float(np.median(np.sqrt(np.maximum(G.sum(1), 0)))), 3),
           "median_Y": round(float(np.median(Y)), 3)}
    if overlay:
        out["overlay_share_G2"] = _shares(G, cols, overlay)[0]
        out["overlay_share_Y2"] = _shares(Cy, cols, overlay)[0]
    return out


def constant_in(Xraw: np.ndarray, cols: list[str]) -> list[str]:
    """Columns with zero (or undefined) spread in Xraw. The Standardizer gives them unit
    std, so ANY change on the target is measured in raw units and can sit at the clip."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        sd = np.nanstd(Xraw, axis=0)
    return [c for c, s in zip(cols, sd) if not s >= 1e-8]


def published_diagnostic(cfg: dict, captures: list[str]) -> dict:
    L = cfg["model"]["seq_len"]
    model, scaler, cols = load_model(cfg)
    split = load_split(cfg)
    src, sd = source_chart(cfg, model, scaler, cols, split["train"], split["calib"],
                           split["test"])
    groups = group_map(cols)
    Xn = sd["Xn"]
    tr = np.asarray(split["train"])
    ref = _abs_z_stats(Xn[tr], cols, groups, scaler.clip)
    # features constant on the Normal TRAIN block (e.g. VAV airflows, ahu_on when the AHU
    # is off throughout the benign capture): reported as an overlay across the groups
    const = constant_in(normal_raw(cfg, cols)[tr], cols)
    overlay = {"constant_in_normal_train": const} if const else {}
    out = {"model": "published TCN-AE (all features), source Standardizer and source chart",
           "groups": groups, "H": float(src.H),
           "constant_in_normal_train": const,
           "normal_train_block": ref,
           "normal_train_corrmax": corrmax_block(src, sd["E_tr"], sd["last_tr"], cols, groups,
                                                 overlay),
           "normal_test_corrmax": corrmax_block(src, sd["E_te"], sd["last_te"], cols, groups,
                                                overlay),
           "corrmax_note": "share_G2: group share of sum_n (e_n-mu0)' Sinv (e_n-mu0); "
                           "share_Y2: group share of sum_n Y_n^2 (chart state, source H, "
                           "reset); cross terms are split evenly so shares can be negative; "
                           "overlay_*: the same shares for feature sets that cut across the "
                           "groups (constant_in_normal_train: zero spread on the Normal TRAIN "
                           "block, so the Standardizer uses unit std for them)",
           "captures": {}}
    for stem in captures:
        cap = Capture(cfg, stem, cols)
        Z = scaler.transform(cap.Xraw)
        ent = {}
        ben, cov, _ = segments(cap.is_attack)
        for seg, idx in (("benign", ben), ("covert", cov)):
            st = _abs_z_stats(Z[idx], cols, groups, scaler.clip)
            st["median_abs_z_ratio_vs_normal_train"] = {
                g: (round(v / ref["median_abs_z"][g], 3) if ref["median_abs_z"][g] > 0 else None)
                for g, v in st["median_abs_z"].items()}
            if overlay:
                ov = _abs_z_stats(Z[idx], cols, overlay, scaler.clip)
                st["overlay"] = {"median_abs_z": ov["median_abs_z"],
                                 "frac_at_clip": ov["frac_at_clip"]}
            E, last = partition_errors(Z, model, idx, L)
            st["corrmax"] = corrmax_block(src, E, last, cols, groups, overlay)
            st["n_windows"] = int(len(idx))
            ent[seg] = st
        out["captures"][stem] = ent
    return out


# --------------------------------------------------------------------------- factorial
def segment_alarms(chart: MCUSUM, model, Xs: np.ndarray, idx: np.ndarray, L: int):
    E, last = partition_errors(Xs, model, idx, L)
    Y, A = chart_run(chart, E, last, chart.H)
    return Y, A, last


def run_cell(cfg, cell, cols, stems, seeds, model_seeds, args, log, timing) -> dict:
    L = cfg["model"]["seq_len"]
    caps = {s: Capture(cfg, s, cols) for s in args.captures}
    atk = {s: Capture(cfg, s, cols) for s in ATTACK_CAPTURES
           if (Path(cfg["paths"]["processed_dir"]) / f"{s}.labeled.parquet").exists()}
    ps = {"seed": [], "H": [], "calibration_rule": [], "epochs_run": [], "best_epoch": [],
          "held_in_test": {"n": [], "alarms": [], "fpr": [], "cp95_lo": [], "cp95_hi": []},
          "covert_captures": {s: {"benign_alarm_frac": [], "covert_alarm_frac": [], "auc": [],
                                  "n_benign_scored": None, "n_covert_scored": None}
                              for s in caps},
          "attack_captures": {s: {"alarm_frac": [], "n_scored": None} for s in atk}}
    strat_raw = {s: {} for s in caps}
    designs = {}
    for seed in seeds:
        t0 = time.perf_counter()
        model, scaler, _, (tr, ca, te), hist = train_tcn(cfg, seed, "Normal-traffic", stems,
                                                         columns=cols, return_history=True)
        t_train = time.perf_counter() - t0
        src, sd = source_chart(cfg, model, scaler, cols, tr, ca, te)
        hi = sd["info"]["held_in_test"]
        ps["seed"].append(seed); ps["H"].append(float(src.H))
        ps["calibration_rule"].append(sd["info"]["calibration"]["rule"])
        ps["epochs_run"].append(hist["epochs_run"]); ps["best_epoch"].append(hist["best_epoch"])
        for k_, v in (("n", hi["n"]), ("alarms", hi["alarms"]), ("fpr", round(hi["fpr"], 6)),
                      ("cp95_lo", round(hi["cp95"][0], 6)), ("cp95_hi", round(hi["cp95"][1], 6))):
            ps["held_in_test"][k_].append(v)
        log.add(detector="TCN-AE+MCUSUM/source", y=np.zeros(len(sd["Y_te"])), score=sd["Y_te"],
                window_idx=sd["last_te"], seed=seed, protocol="held_in_test",
                feature_set=cell, capture="Normal-traffic")
        # covert captures: source chart, per-segment context
        for stem, cap in caps.items():
            Xs = scaler.transform(cap.Xraw)
            Yb, Ab, lb = segment_alarms(src, model, Xs, segments(cap.is_attack)[0], L)
            Yc, Ac, lc = segment_alarms(src, model, Xs, segments(cap.is_attack)[1], L)
            e = ps["covert_captures"][stem]
            e["benign_alarm_frac"].append(round(float(Ab.mean()), 6))
            e["covert_alarm_frac"].append(round(float(Ac.mean()), 6))
            e["auc"].append(round(auc_fn(np.r_[np.zeros(len(Yb)), np.ones(len(Yc))],
                                         np.r_[Yb, Yc]), 6))
            e["n_benign_scored"], e["n_covert_scored"] = int(len(Yb)), int(len(Yc))
            log.add(detector="TCN-AE+MCUSUM/source", y=np.r_[np.zeros(len(Yb)), np.ones(len(Yc))],
                    score=np.r_[Yb, Yc], window_idx=np.r_[lb, lc], seed=seed, attack="covert",
                    protocol="source_chart_segments", feature_set=cell, capture=stem)
        for stem, cap in atk.items():
            Xs = scaler.transform(cap.Xraw)
            Ya, Aa, la = segment_alarms(src, model, Xs, segments(cap.is_attack)[1], L)
            ps["attack_captures"][stem]["alarm_frac"].append(round(float(Aa.mean()), 6))
            ps["attack_captures"][stem]["n_scored"] = int(len(Ya))
            log.add(detector="TCN-AE+MCUSUM/source", y=np.ones(len(Ya)), score=Ya,
                    window_idx=la, seed=seed, attack=ATTACK_CAPTURES[stem],
                    protocol="source_chart_capture", feature_set=cell, capture=stem)
        # phase-12 adaptation strategies with this seed's source model
        t1 = time.perf_counter()
        if args.strategies:
            for stem, cap in caps.items():
                D = capture_design(cap.is_attack, "contiguous", args.val_frac,
                                   args.adapt_blocks, min_block=2 * L)
                designs[stem] = design_summary(D, L)
                raw = evaluate_capture(
                    cfg, cap, cols, model, scaler, src, D=D, strategies=args.strategies,
                    model_seeds=[seed] if seed in model_seeds else [],
                    target_fpr=args.target_fpr, rolling_window=args.rolling_window,
                    ft_lr=args.ft_lr, ft_epochs=args.ft_epochs, source_seed=seed, log=log,
                    feature_set=cell, protocol="contiguous", verbose=False)
                for s, rs in raw.items():
                    strat_raw[stem].setdefault(s, []).extend(rs)
                timing[f"{cell}/seed{seed}/{stem}"] = timing_of(raw)
        timing[f"{cell}/seed{seed}"] = {"train": round(t_train, 1),
                                        "strategies": round(time.perf_counter() - t1, 1),
                                        "total": round(time.perf_counter() - t0, 1)}
        cc = ps["covert_captures"]
        print(f"  [{cell}] seed {seed}: H={src.H:.1f} held-in {hi['alarms']}/{hi['n']}  "
              + "  ".join(f"{s.split('-')[1]} ben {cc[s]['benign_alarm_frac'][-1]:.2f} "
                          f"cov {cc[s]['covert_alarm_frac'][-1]:.2f}" for s in caps)
              + f"  ({time.perf_counter() - t0:.0f}s, train {t_train:.0f}s)", flush=True)

    # aggregate
    def tci(v):                       # [lo, hi] (the mean is stored next to it)
        return [round(x, 4) for x in seed_tci(v)[1:]]
    hi = ps["held_in_test"]
    mean = {"held_in_test": {"fpr": round(float(np.mean(hi["fpr"])), 4),
                             "fpr_seed_tci95": tci(hi["fpr"]),
                             "alarms_total": int(np.sum(hi["alarms"])),
                             "n_total": int(np.sum(hi["n"])),
                             "cp95_hi_max_over_seeds": round(float(np.max(hi["cp95_hi"])), 4)},
            "covert_captures": {}, "attack_captures": {}}
    for s, e in ps["covert_captures"].items():
        mean["covert_captures"][s] = {
            "benign_alarm_frac": round(float(np.mean(e["benign_alarm_frac"])), 4),
            "benign_alarm_frac_seed_tci95": tci(e["benign_alarm_frac"]),
            "covert_alarm_frac": round(float(np.mean(e["covert_alarm_frac"])), 4),
            "covert_alarm_frac_seed_tci95": tci(e["covert_alarm_frac"]),
            "auc": round(float(np.mean(e["auc"])), 4)}
    for s, e in ps["attack_captures"].items():
        ok = cell not in NO_CHILLER_CELLS
        mean["attack_captures"][s] = {
            "alarm_frac": round(float(np.mean(e["alarm_frac"])), 4),
            "interpretable": ok,
            "flag": None if ok else "not interpretable under no_placeholder: the chiller "
                                    "columns this attack writes are removed, so alarms "
                                    "reflect only capture-level shift in the kept features"}
    strategies = {}
    for stem, by_s in strat_raw.items():
        if by_s:
            strategies[stem] = {**designs.get(stem, {}),
                                "strategies": {s: summarise(rs, block=args.block, B=args.boot,
                                                            bseed=boot_seed(cell, stem, s),
                                                            per_seed_ci=args.per_seed_ci)
                                               for s, rs in by_s.items()}}
    return {"per_seed": ps, "mean": mean, "strategies": strategies,
            "strategies_summary": mean_over_captures(strategies, args.strategies)}


def _cell_task(cfg, cell, cols, stems, seeds, model_seeds, args):
    """One feature-set cell (all its seeds); runs in-process or in a worker process."""
    setup_runtime(cfg)
    log = ScoreLog(PHASE)
    timing_s: dict = {}
    print(f"=== cell {cell}: {len(cols)} features (start) ===", flush=True)
    res = run_cell(cfg, cell, cols, stems, seeds, model_seeds, args, log, timing_s)
    return res, log.frame(), timing_s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--seeds", type=int, nargs="*", default=None,
                    help="training seeds per cell (default: cfg seeds)")
    ap.add_argument("--model-seeds", type=int, default=5,
                    help="finetune / retrain run for the first N seeds only")
    ap.add_argument("--cells", nargs="*", default=CELLS, choices=CELLS)
    ap.add_argument("--captures", nargs="*", default=COVERT_CAPTURES)
    ap.add_argument("--strategies", nargs="*", default=STRATEGIES,
                    help="phase-12 strategies per cell (pass none to skip)")
    ap.add_argument("--target-fpr", type=float, default=0.05)
    ap.add_argument("--rolling-window", type=int, default=200)
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--adapt-blocks", type=int, default=10)
    ap.add_argument("--ft-lr", type=float, default=1e-4)
    ap.add_argument("--ft-epochs", type=int, default=20)
    ap.add_argument("--block", type=int, default=32)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--no-diagnostic", action="store_true")
    ap.add_argument("--per-seed-ci", action="store_true",
                    help="also store a block-bootstrap CI per seed for every strategy")
    ap.add_argument("--jobs", type=int, default=1,
                    help="worker processes, one feature-set cell each; results do not "
                         "depend on this")
    args = ap.parse_args()

    cfg = load_config(args.config) if args.config else load_config()
    runtime = setup_runtime(cfg)
    seeds = args.seeds if args.seeds else list(cfg["seeds"])
    model_seeds = seeds[:args.model_seeds]
    proc = cfg["paths"]["processed_dir"]
    stems = [s for s in FILES if (Path(proc) / f"{s}.labeled.parquet").exists()]
    full_cols = master_features(stems, proc)
    res_dir = ensure_dir(cfg["paths"]["results_dir"])
    if not args.no_diagnostic:
        # the diagnostic runs last and needs the phase-3 model; fail before the hours of
        # retraining rather than after them
        md = Path(res_dir) / "model"
        missing = [f for f in ("tcn_ae.pt", "scaler.json", "feature_columns.json", "split.json")
                   if not (md / f).exists()]
        if missing:
            raise SystemExit(f"diagnostic needs the phase-3 model in {md} (missing {missing}); "
                             f"run phase 3 first or pass --no-diagnostic")
    t_start = time.perf_counter()
    timing_s: dict = {}

    out = {"detector": DETECTOR, "detector_detail": DETECTOR_DETAIL,
           "training": "train_tcn on Normal-traffic per (cell, seed): scaler and AE on the "
                       "TRAIN block, early stop on CALIB; MCUSUM reference on TRAIN-block "
                       "errors, H by the ARL0 rule on CALIB-block errors",
           "error_vectors": "per segment: no sequence crosses a covert/benign boundary or a "
                            "block boundary",
           "seeds": seeds, "model_seeds": model_seeds, "cells_run": args.cells,
           "strategies_list": list(args.strategies),
           "strategy_protocol": "phase12 contiguous protocol (experiments.phase12_drift_"
                                "adaptation.evaluate_capture); deterministic strategies "
                                "once per seed's source model, finetune/retrain for "
                                "model_seeds only",
           "target_fpr": args.target_fpr,
           "bootstrap": {"block": args.block, "B": args.boot, "level": 0.95},
           "n_master_features": len(full_cols), "cells": {}}
    log = ScoreLog(PHASE)

    cell_cols = {cell: FEATURE_SETS[cell](full_cols) for cell in args.cells}
    results = run_tasks(_cell_task, [(cfg, cell, cell_cols[cell], stems, seeds, model_seeds,
                                      args) for cell in args.cells], args.jobs)
    for cell, (res, frame, tim) in zip(args.cells, results):
        cols = cell_cols[cell]
        log._parts.append(frame)          # per-cell ScoreLog frames, merged in cell order
        timing_s.update(tim)
        print(f"\n=== cell {cell}: {len(cols)}/{len(full_cols)} features ===", flush=True)
        out["cells"][cell] = {"features": {"set": cell, "n_features": len(cols),
                                           "dropped": [c for c in full_cols if c not in cols]},
                              **res}
        m = res["mean"]
        print(f"  held-in FPR {m['held_in_test']['fpr']:.3f} "
              f"({m['held_in_test']['alarms_total']}/{m['held_in_test']['n_total']} over seeds)")
        for s, v in m["covert_captures"].items():
            print(f"  {s:16s} benign alarm {v['benign_alarm_frac']:.3f}  covert alarm "
                  f"{v['covert_alarm_frac']:.3f}  AUC {v['auc']:.3f}")
        for s, v in m["attack_captures"].items():
            print(f"  {s:22s} alarm {v['alarm_frac']:.3f}"
                  + ("" if v["interpretable"] else "  (not interpretable)"))
        if res["strategies_summary"]:
            print(f"  {'strategy':16s} {'FPR':>7s} {'TPR':>7s} {'TPR-FPR':>8s} {'AUC':>7s}")
            for s, v in res["strategies_summary"].items():
                print(f"  {s:16s} {v['fpr_heldout_benign']:7.3f} {v['tpr_covert']:7.3f} "
                      f"{v['youden']:8.3f} {v['auc']:7.3f}")

    # one table for the manuscript: benign / covert alarm fraction per cell
    out["table"] = {cell: {"n_features": out["cells"][cell]["features"]["n_features"],
                           "held_in_fpr": out["cells"][cell]["mean"]["held_in_test"]["fpr"],
                           **{f"{s}_benign_alarm": v["benign_alarm_frac"] for s, v in
                              out["cells"][cell]["mean"]["covert_captures"].items()},
                           **{f"{s}_covert_alarm": v["covert_alarm_frac"] for s, v in
                              out["cells"][cell]["mean"]["covert_captures"].items()}}
                    for cell in out["cells"]}

    if not args.no_diagnostic:
        print("\n=== no-retraining diagnostic (published model) ===", flush=True)
        t0 = time.perf_counter()
        diag = published_diagnostic(cfg, args.captures)
        timing_s["diagnostic"] = round(time.perf_counter() - t0, 1)
        out["diagnostic_published_model"] = diag
        gs = list(diag["groups"])
        print(f"  {'segment':28s} " + " ".join(f"{g:>11s}" for g in gs))
        print(f"  {'Normal train  median|z|':28s} "
              + " ".join(f"{diag['normal_train_block']['median_abs_z'][g]:11.2f}" for g in gs))
        for s, e in diag["captures"].items():
            print(f"  {s + ' benign median|z|':28s} "
                  + " ".join(f"{e['benign']['median_abs_z'][g]:11.2f}" for g in gs))
            print(f"  {s + ' benign share Y2':28s} "
                  + " ".join(f"{e['benign']['corrmax']['share_Y2'][g]:11.3f}" for g in gs))
        print(f"  {'Normal test share Y2':28s} "
              + " ".join(f"{diag['normal_test_corrmax']['share_Y2'][g]:11.3f}" for g in gs))
        if diag["constant_in_normal_train"]:
            print(f"  features constant on the Normal train block: "
                  f"{', '.join(diag['constant_in_normal_train'])}")
            for s, e in diag["captures"].items():
                ov = e["benign"]["corrmax"]["overlay_share_Y2"]["constant_in_normal_train"]
                print(f"  {s + ' benign':28s} share of Y2 from those features: "
                      + ("n/a" if ov is None else f"{ov:.3f}"))

    out["provenance"] = {**provenance(cfg), **runtime}
    out["provenance"]["timing_s"] = {"total": round(time.perf_counter() - t_start, 1),
                                     **timing_s}
    dst = Path(res_dir) / f"{PHASE}.json"
    json.dump(out, open(dst, "w"), indent=2)
    sp = log.save(res_dir)
    print(f"\nwrote {dst}\nwrote {sp}  ({out['provenance']['timing_s']['total']:.0f}s)")


if __name__ == "__main__":
    main()
