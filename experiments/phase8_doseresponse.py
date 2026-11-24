"""Phase 8: de-saturating the injection benchmark with a dose-response sweep.

The headline finding of the audit is that a full-strength additive injection is trivially
separable, so every capable detector sits at ROC-AUC 1.000 and the benchmark cannot rank
them. That is a statement about the operating point, not about the detectors: the fix is
to stop evaluating at one arbitrary attack magnitude and instead sweep it.

Each attack is scaled by a severity s in [0,1], where s=1 is the documented transformation
(bit-identical to the published injection) and s=0 leaves the window benign. Sweeping s
turns a flat ceiling into a curve, and the smallest s at which a detector reaches a target
AUC becomes a detection threshold -- a ranking axis that survives where the saturated
benchmark provides none.

The trained TCN-AE, scaler and split are loaded from results/model (no retraining), so the
curve is anchored to exactly the model behind the published tables and the s=1 column
reproduces them. s=0 is retained as a negative control: it should sit at chance, and any
excess exposes leakage in the injection harness itself.

Run: python -m experiments.phase8_doseresponse
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from src.config import load_config, ensure_dir
from src.eval.runner import load_model, load_split, partition_errors
from src.eval.heldout import normal_raw, covert_timing_pool, inject, ATTACKS
from src.models.baselines import all_detectors

DEFAULT_GRID = [0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0]
TARGET_AUC = 0.9


def detection_threshold(sev: list[float], auc: list[float], target: float) -> float | None:
    """Smallest severity at which the curve reaches `target` (linear interpolation)."""
    for i in range(1, len(sev)):
        if auc[i] >= target:
            a0, a1 = auc[i - 1], auc[i]
            if a1 == a0 or a0 >= target:
                return sev[i - 1] if a0 >= target else sev[i]
            f = (target - a0) / (a1 - a0)
            return round(sev[i - 1] + f * (sev[i] - sev[i - 1]), 4)
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", type=float, nargs="*", default=DEFAULT_GRID)
    ap.add_argument("--seeds", type=int, nargs="*", default=[42, 1, 2, 3],
                    help="injection-draw seeds; the TCN-AE itself is fixed")
    ap.add_argument("--target-auc", type=float, default=TARGET_AUC)
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config) if args.config else load_config()
    L = cfg["model"]["seq_len"]
    model, scaler, columns = load_model(cfg)
    ix = {c: i for i, c in enumerate(columns)}
    split = load_split(cfg)
    train_idx, test_idx = np.array(split["train"]), np.array(split["test"])

    Xn_raw = normal_raw(cfg, columns)
    Xn = scaler.transform(Xn_raw)
    cov = covert_timing_pool(cfg)

    dets = all_detectors(cfg["seed"])
    for d in dets.values():
        d.fit(Xn[train_idx])
    names = list(dets) + ["TCN-AE"]

    E_neg_full, widx_full = partition_errors(Xn, model, test_idx, L)
    print(f"held-out within-block test windows: {len(widx_full)}")
    print(f"severity grid: {args.grid}\n")

    out: dict = {"grid": args.grid, "seeds": args.seeds, "target_auc": args.target_auc,
                 "detectors": names, "attacks": {}}

    for a in ATTACKS:
        widx, E_neg = widx_full, E_neg_full
        if a in ("falsifying", "modifying"):      # physical attacks need a running chiller
            p = Xn_raw[widx_full, ix["power"]]
            keep = (~np.isnan(p)) & (p > 0)
            widx, E_neg = widx_full[keep], E_neg_full[keep]
        if len(widx) < 5:
            continue
        y = np.r_[np.zeros(len(widx)), np.ones(len(widx))]
        curves = {d: [] for d in names}

        for s in args.grid:
            per_seed = {d: [] for d in names}
            for seed in args.seeds:
                rng = np.random.default_rng(seed)
                Xi = scaler.transform(inject(a, Xn_raw.copy(), columns, rng, cov, severity=s))
                E_pos, _ = partition_errors(Xi, model, test_idx, L)
                if a in ("falsifying", "modifying"):
                    E_pos = E_pos[keep]
                for name, det in dets.items():
                    per_seed[name].append(
                        roc_auc_score(y, np.r_[det.score(Xn[widx]), det.score(Xi[widx])]))
                per_seed["TCN-AE"].append(
                    roc_auc_score(y, np.r_[E_neg.sum(1), E_pos.sum(1)]))
            for d in names:
                curves[d].append(round(float(np.mean(per_seed[d])), 4))

        thr = {d: detection_threshold(args.grid, curves[d], args.target_auc) for d in names}
        out["attacks"][a] = {"n_windows": int(len(widx)), "auc_by_severity": curves,
                             "detection_threshold": thr}

        print(f"--- {a}  (n={len(widx)} windows, mean over {len(args.seeds)} injection seeds)")
        print(f"{'detector':16s} " + " ".join(f"{s:>6g}" for s in args.grid) + f"  {'s@AUC' + str(args.target_auc):>10s}")
        for d in names:
            t = thr[d]
            print(f"{d:16s} " + " ".join(f"{v:6.3f}" for v in curves[d]) +
                  f"  {(f'{t:.3f}' if t is not None else 'never'):>10s}")
        ranked = [d for d in names if thr[d] is not None]
        ranked.sort(key=lambda d: thr[d])
        if ranked:
            print(f"  ranking by detection threshold (lower = more sensitive): "
                  + " < ".join(ranked) + "\n")
        else:
            print("  no detector reached the target AUC at any severity\n")

    dst = Path(args.out) if args.out else Path(ensure_dir(cfg["paths"]["results_dir"])) / "phase8_doseresponse.json"
    json.dump(out, open(dst, "w"), indent=2)
    print(f"wrote {dst}")


if __name__ == "__main__":
    main()
