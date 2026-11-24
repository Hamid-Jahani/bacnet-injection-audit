"""Phase 9: is the injection benchmark saturated because of attack-aligned features?

A fair objection to the saturation result is that the feature set is not neutral. Several
derived features -- pump_flow_violation, delta_t_negative, capacity_check -- encode exactly
the physical inconsistencies the falsifying and modifying attacks create, and they were
designed by someone who knew the attack families. If saturation only survives because those
features are present, it is a statement about feature engineering, not about the benchmark;
if it survives without them, the saturation claim is much stronger.

This script re-runs the held-out injection benchmark (full attack strength, s = 1) under
feature ablations; every group comes from src/features/groups.py:

  all          every feature (the published configuration)
  no_derived   drop the hand-built consistency features that encode the attack
               signatures (groups.DERIVED)
  no_physical  drop all HVAC semantics, keeping network + BACnet + timing + calendar
               columns (groups.NETWORKISH_*). The calendar sin/cos features are KEPT.
  no_calendar  drop only the calendar sin/cos features (groups.CALENDAR)

The TCN-AE is retrained per (ablation, seed) because its input width changes, and the
baselines are refit with the same seed, so each row is a complete, self-consistent
detector stack. Per-seed AUCs, their summary and per-window scores are saved.

For each mode the JSON also records which columns each injection actually changes and
which of them the detectors can see. When none is visible (e.g. falsifying and modifying
under no_physical) the injected and benign inputs are identical and AUC = 0.5 holds by
construction: a structural null, not an empirical finding about detectors (R2.10).

Run: python -m experiments.phase9_feature_ablation
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from src.config import ensure_dir, load_config
from src.eval.heldout import ATTACKS, covert_timing_pool, inject, normal_raw
from src.eval.runner import partition_errors
from src.eval.scores import ScoreLog
from src.eval.stats import auc as mw_auc, seed_tci
from src.features.groups import (CALENDAR, DERIVED, NETWORKISH_EXACT, NETWORKISH_PREFIX,
                                 calendar)
from src.models.baselines import all_detectors
from src.models.dataset import master_features
from src.models.train import train_tcn
from src.provenance import provenance

FILES = ["Normal-traffic", "Falsifying-in-chiller", "Modifying-in-chiller",
         "CCA-plaintext", "CCA-hash", "CCA-encryption"]
MODES = ["all", "no_derived", "no_physical", "no_calendar"]
DETECTORS = ["PCA", "IsolationForest", "OCSVM", "DenseAE", "TCN-AE"]
DESCRIPTION = {
    "all": "every feature (the published configuration)",
    "no_derived": "drop the hand-built consistency features (src/features/groups.py:DERIVED)",
    "no_physical": ("keep only network, BACnet, timing and calendar columns "
                    "(groups.NETWORKISH_PREFIX / NETWORKISH_EXACT); calendar sin/cos are kept"),
    "no_calendar": "drop the calendar sin/cos features (groups.CALENDAR)",
}


def keep_mask(columns: list[str], mode: str) -> np.ndarray:
    if mode == "all":
        return np.ones(len(columns), bool)
    if mode == "no_derived":
        return np.array([c not in DERIVED for c in columns])
    if mode == "no_physical":
        return np.array([c.startswith(NETWORKISH_PREFIX) or c in NETWORKISH_EXACT
                         for c in columns])
    if mode == "no_calendar":
        cal = set(calendar(columns))
        return np.array([c not in cal for c in columns])
    raise ValueError(mode)


def changed_columns(X0: np.ndarray, X1: np.ndarray, cols: list[str]) -> list[str]:
    """Columns in which any row differs (NaN == NaN counts as equal)."""
    same = (X0 == X1) | (np.isnan(X0) & np.isnan(X1))
    return [c for c, s in zip(cols, same.all(axis=0)) if not s]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--modes", nargs="*", default=MODES, choices=MODES)
    ap.add_argument("--seeds", type=int, nargs="*", default=None,
                    help="default cfg['seeds']")
    args = ap.parse_args()

    cfg = load_config(args.config) if args.config else load_config()
    seeds = list(args.seeds) if args.seeds else list(cfg["seeds"])
    L = cfg["model"]["seq_len"]
    proc = cfg["paths"]["processed_dir"]
    stems = [s for s in FILES if (Path(proc) / f"{s}.labeled.parquet").exists()]
    full_cols = master_features(stems, proc)
    detn = list(DETECTORS)
    log = ScoreLog("phase9_feature_ablation")

    # Injection is always applied in the FULL feature space so the derived-feature
    # recomputation stays physically coherent (inject_falsifying reads chw_return_temp,
    # cooling_tons, chw_flow -- some of which an ablation removes). Only afterwards do we
    # project onto the kept columns, which is what "the detector never saw them" means.
    Xn_raw_full = normal_raw(cfg, full_cols)
    cov = covert_timing_pool(cfg)
    ixf = {c: i for i, c in enumerate(full_cols)}

    out = {"phase": "phase9_feature_ablation", "seeds": seeds, "severity": 1.0,
           "detectors": detn, "n_features_full": len(full_cols),
           "feature_groups_source": "src/features/groups.py",
           "auc_estimator": "Mann-Whitney ROC-AUC (ties count 1/2), src/eval/stats.py:auc",
           "injection_rng": ("one np.random.default_rng(seed) per (mode, seed), drawn in "
                             "the attack order " + ", ".join(ATTACKS)),
           "modes": {}}
    seed_time = []
    for mode in args.modes:
        mask = keep_mask(full_cols, mode)
        cols = [c for c, k in zip(full_cols, mask) if k]
        sub = np.flatnonzero(mask)
        auc = {a: {d: [] for d in detn} for a in ATTACKS}
        n_win = {a: [] for a in ATTACKS}
        changed, visible = {}, {}
        print(f"\n=== mode={mode}  ({len(cols)}/{len(full_cols)} features) ===", flush=True)

        for seed in seeds:
            t0 = time.perf_counter()
            # input width changes with the ablation, so the AE is retrained per mode
            model, scaler, _, (tr, _, te) = train_tcn(cfg, seed, "Normal-traffic", stems,
                                                      columns=cols)
            Xn = scaler.transform(Xn_raw_full[:, sub])
            dets = all_detectors(seed)
            for d in dets.values():
                d.fit(Xn[tr])
            E_neg_full, widx_full = partition_errors(Xn, model, te, L)
            rng = np.random.default_rng(seed)
            for a in ATTACKS:
                Xi_raw_full = inject(a, Xn_raw_full.copy(), full_cols, rng, cov)
                if a not in changed:
                    changed[a] = changed_columns(Xn_raw_full, Xi_raw_full, full_cols)
                    visible[a] = [c for c in changed[a] if c in set(cols)]
                Xi = scaler.transform(Xi_raw_full[:, sub])
                E_pos, widx_pos = partition_errors(Xi, model, te, L)
                assert np.array_equal(widx_pos, widx_full)
                keep = np.ones(len(widx_full), bool)
                if a in ("falsifying", "modifying"):
                    p = Xn_raw_full[widx_full, ixf["power"]]
                    keep = (~np.isnan(p)) & (p > 0)
                widx = widx_full[keep]
                n_win[a].append(int(len(widx)))
                if len(widx) < 5:
                    continue
                y = np.r_[np.zeros(len(widx)), np.ones(len(widx))].astype(np.int8)
                # benign and injected rows are scored with the same row set / batch shape
                # (as phase10), so identical inputs give bit-identical scores and the
                # structural null is exactly 0.5, not 0.5 up to BLAS batch rounding
                neg = {n: det.score(Xn[widx]) for n, det in dets.items()}
                neg["TCN-AE"] = E_neg_full.sum(1)[keep]
                pos = {n: det.score(Xi[widx]) for n, det in dets.items()}
                pos["TCN-AE"] = E_pos.sum(1)[keep]
                for d in detn:
                    sc = np.r_[neg[d], pos[d]]
                    auc[a][d].append(mw_auc(y, sc))
                    log.add(detector=d, y=y, score=sc, window_idx=np.r_[widx, widx],
                            seed=seed, attack=a, severity=1.0, protocol="retrain",
                            feature_set=mode, capture="Normal-traffic")
            seed_time.append(time.perf_counter() - t0)
            print(f"  seed {seed} done in {seed_time[-1]:.1f} s", flush=True)

        res = {a: {d: round(float(np.mean(v)), 4) for d, v in auc[a].items() if v}
               for a in ATTACKS if auc[a]["TCN-AE"]}
        summ = {}
        for a in res:
            summ[a] = {}
            for d in detn:
                v = np.asarray(auc[a][d], float)
                m, lo, hi = seed_tci(v)
                summ[a][d] = {"mean": round(m, 4), "sd": round(float(v.std(ddof=1)), 4)
                              if len(v) > 1 else 0.0, "min": round(float(v.min()), 4),
                              "max": round(float(v.max()), 4),
                              "ci95_t": [round(lo, 4), round(hi, 4)], "n_seeds": int(len(v))}
        structural = {a: (len(visible.get(a, [])) == 0) for a in res}
        for a, is_null in structural.items():
            if is_null:            # identical inputs must give AUC 0.5 exactly
                bad = {d: auc[a][d] for d in detn if any(x != 0.5 for x in auc[a][d])}
                assert not bad, f"structural null not exact ({mode}/{a}): {bad}"
        cal_kept = [c for c in calendar(full_cols) if c in set(cols)]
        out["modes"][mode] = {
            "description": DESCRIPTION[mode],
            "n_features": len(cols),
            "auc": res,                                       # seed means (old key)
            "auc_per_seed": {a: {d: [round(float(x), 6) for x in auc[a][d]] for d in detn}
                             for a in res},
            "auc_summary": summ,
            "n_windows": {a: n_win[a][0] for a in res},
            "dropped": [c for c in full_cols if c not in cols],
            "calendar_features_kept": bool(cal_kept),
            "kept_calendar_features": cal_kept,
            "attack_columns_changed": changed,
            "attack_columns_visible": visible,
            # no changed column survives the ablation -> identical inputs -> AUC 0.5 exactly
            "structural_null": structural,
        }
        print(f"{'attack':12s} " + " ".join(f"{d:>16s}" for d in detn))
        for a, r in res.items():
            print(f"{a:12s} " + " ".join(f"{r.get(d, float('nan')):16.3f}" for d in detn)
                  + ("   (structural null: no altered column visible)"
                     if out["modes"][mode]["structural_null"][a] else ""))
        print(f"  seed range: " + "; ".join(
            f"{a}/{d} [{summ[a][d]['min']:.3f}, {summ[a][d]['max']:.3f}]"
            for a in res for d in detn if summ[a][d]["max"] - summ[a][d]["min"] > 0.01))
        if mode == "no_physical":
            print(f"  calendar features kept: {cal_kept}")

    print("\n=== saturation check: does every capable detector still hit the ceiling? ===")
    for mode, m in out["modes"].items():
        vals = [v for a, r in m["auc"].items() for d, v in r.items() if d != "IsolationForest"]
        print(f"{mode:12s} ({m['n_features']:2d} feats)  min={min(vals):.3f}  "
              f"max={max(vals):.3f}  saturated={'YES' if min(vals) > 0.99 else 'NO'}")
    if seed_time:
        print(f"\nwall time per (mode, seed): mean {np.mean(seed_time):.1f} s "
              f"(min {np.min(seed_time):.1f}, max {np.max(seed_time):.1f})")

    out["calendar_group"] = list(CALENDAR)
    out["provenance"] = provenance(cfg)
    res_dir = ensure_dir(cfg["paths"]["results_dir"])
    dst = Path(res_dir) / "phase9_feature_ablation.json"
    with open(dst, "w") as f:
        json.dump(out, f, indent=2)
    sp = log.save(res_dir)
    print(f"\nwrote {dst}\nwrote {sp}")


if __name__ == "__main__":
    main()
