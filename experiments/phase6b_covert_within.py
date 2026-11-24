"""Phase 6b: HONEST within-capture covert detectability on the timing subspace.

The covert *injection* (phase6/7) transplants covert timing rows from a covert capture
into Normal-capture windows; because the covert capture's benign timing already differs
from the Normal capture (capture-of-origin), that injection AUC overstates covert
detectability. Here we measure covert detection the clean way: genuine covert windows vs
the SAME capture's benign segment, on the period-relative timing features only (the dummy
chiller in covert captures makes the physical features useless, so a reconstruction model
cannot be used here). Detectors are fit on a time-blocked portion of the capture's benign
timing and scored on covert vs the held-out benign remainder -- so this is leakage-free and
free of cross-capture identity.

We report mean +/- 95% CI over the same seeds as phase7 (PCA is deterministic given the
fixed time-blocked benign split, so its CI is ~0; IF/OC-SVM/dense-AE vary with the seed),
giving the genuinely hard, NON-saturated covert case rigor parity with the physical
benchmark. We also emit the per-capture median |IAT-nominal| (covert vs benign) that
explains WHY separation differs by capture, so that mechanism is reproducible from the
artifact rather than asserted only in prose.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy import stats
from sklearn.metrics import roc_auc_score

from src.config import load_config, ensure_dir
from src.eval.heldout import TIMING_COLS
from src.models.dataset import load_labeled, time_blocks, Standardizer
from src.models.baselines import all_detectors

CCA_FILES = ["CCA-plaintext", "CCA-hash", "CCA-encryption"]
DETN = ["PCA", "IsolationForest", "OCSVM", "DenseAE"]


def _ci(a):
    a = np.asarray(a, float); m = float(a.mean())
    h = stats.t.ppf(0.975, len(a) - 1) * a.std(ddof=1) / np.sqrt(len(a)) if len(a) > 1 else 0.0
    return round(m, 4), round(float(h), 4)


def capture_result(stem: str, cfg: dict, seeds: list[int]) -> dict | None:
    p = Path(cfg["paths"]["processed_dir"]) / f"{stem}.labeled.parquet"
    if not p.exists():
        return None
    df = load_labeled(stem, cfg["paths"]["processed_dir"])
    ben = df.filter(pl.col("attack_type") == "normal").select(TIMING_COLS).to_numpy()
    cov = df.filter(pl.col("attack_type") == "covert").select(TIMING_COLS).to_numpy()
    if len(ben) < 40 or len(cov) < 10:
        return None
    iae = TIMING_COLS.index("timing_iat_err_abs")
    # time-block the benign segment so detectors are not scored on their own fit windows
    tr, _, te = time_blocks(len(ben), (0.7, 0.15, 0.15), embargo=0)
    std = Standardizer().fit(ben[tr], TIMING_COLS)
    ben_fit, ben_test, cov_std = std.transform(ben[tr]), std.transform(ben[te]), std.transform(cov)
    y = np.r_[np.zeros(len(ben_test)), np.ones(len(cov_std))]
    per_seed = {d: [] for d in DETN}
    for seed in seeds:
        dets = all_detectors(seed)
        for name, det in dets.items():
            det.fit(ben_fit)
            per_seed[name].append(float(roc_auc_score(y, np.r_[det.score(ben_test), det.score(cov_std)])))
    out = {"n_benign_test": int(len(ben_test)), "n_covert": int(len(cov_std)),
           "median_iat_err_abs": {"covert": round(float(np.median(cov[:, iae])), 4),
                                  "benign": round(float(np.median(ben[:, iae])), 4)}}
    for d in DETN:
        m, h = _ci(per_seed[d]); out[d] = {"mean": m, "ci95": h}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="*", default=[42, 1, 2, 3, 4, 5])
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config) if args.config else load_config()

    per_capture = {s: capture_result(s, cfg, args.seeds) for s in CCA_FILES}
    per_capture = {k: v for k, v in per_capture.items() if v}
    summary = {d: round(float(np.mean([v[d]["mean"] for v in per_capture.values()])), 4) for d in DETN}

    print(f"{'capture':16s} {'n_ben':>6s} {'n_cov':>6s} {'iae_cov/ben':>14s} " + " ".join(f"{d:>16s}" for d in DETN))
    for s, v in per_capture.items():
        mi = v["median_iat_err_abs"]
        print(f"{s:16s} {v['n_benign_test']:6d} {v['n_covert']:6d} {mi['covert']:6.3f}/{mi['benign']:<6.3f} " +
              " ".join(f"{v[d]['mean']:.3f}+/-{v[d]['ci95']:.3f}" for d in DETN))
    print(f"{'MEAN':16s} {'':>6s} {'':>6s} {'':>14s} " + " ".join(f"{summary[d]:16.3f}" for d in DETN))

    res = ensure_dir(cfg["paths"]["results_dir"])
    json.dump({"within_capture": True, "subspace": "period_relative_timing", "seeds": args.seeds,
               "timing_cols": TIMING_COLS, "per_capture": per_capture, "mean_over_captures": summary},
              open(Path(res) / "phase6b_covert_within.json", "w"), indent=2)
    print("\nsaved phase6b_covert_within.json")


if __name__ == "__main__":
    main()
