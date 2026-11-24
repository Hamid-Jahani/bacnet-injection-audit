"""Phase 9: is the injection benchmark saturated because of attack-aligned features?

A fair objection to the saturation result is that the feature set is not neutral. Several
derived features -- pump_flow_violation, delta_t_negative, capacity_check -- encode exactly
the physical inconsistencies the falsifying and modifying attacks create, and they were
designed by someone who knew the attack families. If saturation only survives because those
features are present, it is a statement about feature engineering, not about the benchmark;
if it survives without them, the saturation claim is much stronger.

This script re-runs the held-out injection benchmark under progressively harsher feature
ablations:

  all         every feature (the published configuration)
  no_derived  drop the hand-built consistency features that encode the attack signatures
  no_physical drop all HVAC semantics, leaving network + BACnet + timing only

The TCN-AE is retrained per ablation (its input width changes), so each row is a complete,
self-consistent detector stack rather than a masked version of the published model.

Run: python -m experiments.phase9_feature_ablation
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from src.config import load_config, ensure_dir
from src.eval.runner import partition_errors
from src.eval.heldout import normal_raw, covert_timing_pool, inject, ATTACKS
from src.models.dataset import master_features
from src.models.train import train_tcn
from src.models.baselines import all_detectors

FILES = ["Normal-traffic", "Falsifying-in-chiller", "Modifying-in-chiller",
         "CCA-plaintext", "CCA-hash", "CCA-encryption"]

# Hand-built consistency features that encode the physical attacks' signatures.
DERIVED = ["delta_t", "delta_t_negative", "capacity_check", "pump_flow_violation",
           "chiller_on_derived", "flow_is_missing", "supply_temp", "return_temp"]

NETWORKISH_PREFIX = ("timing_", "bacnet_")
NETWORKISH_EXACT = {"avg_packet_len", "unique_src", "unique_dst", "tcp_ratio", "udp_ratio",
                    "packet_rate", "byte_rate", "hour_sin", "hour_cos", "dow_sin", "dow_cos"}


def keep_mask(columns: list[str], mode: str) -> np.ndarray:
    if mode == "all":
        return np.ones(len(columns), bool)
    if mode == "no_derived":
        return np.array([c not in DERIVED for c in columns])
    if mode == "no_physical":
        return np.array([c.startswith(NETWORKISH_PREFIX) or c in NETWORKISH_EXACT
                         for c in columns])
    raise ValueError(mode)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", nargs="*", default=["all", "no_derived", "no_physical"])
    ap.add_argument("--seeds", type=int, nargs="*", default=[42, 1, 2])
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config) if args.config else load_config()
    L = cfg["model"]["seq_len"]
    proc = cfg["paths"]["processed_dir"]
    stems = [s for s in FILES if (Path(proc) / f"{s}.labeled.parquet").exists()]
    full_cols = master_features(stems, proc)
    detn = ["PCA", "IsolationForest", "OCSVM", "DenseAE", "TCN-AE"]

    # Injection is always applied in the FULL feature space so the derived-feature
    # recomputation stays physically coherent (inject_falsifying reads chw_return_temp,
    # cooling_tons, chw_flow -- some of which an ablation removes). Only afterwards do we
    # project onto the kept columns, which is what "the detector never saw them" means.
    Xn_raw_full = normal_raw(cfg, full_cols)
    cov = covert_timing_pool(cfg)
    ixf = {c: i for i, c in enumerate(full_cols)}

    out = {"seeds": args.seeds, "modes": {}}
    for mode in args.modes:
        mask = keep_mask(full_cols, mode)
        cols = [c for c, k in zip(full_cols, mask) if k]
        sub = np.flatnonzero(mask)
        auc = {a: {d: [] for d in detn} for a in ATTACKS}
        print(f"\n=== mode={mode}  ({len(cols)}/{len(full_cols)} features) ===")

        for seed in args.seeds:
            # input width changes with the ablation, so the AE is retrained per mode
            model, scaler, _, (tr, _, te) = train_tcn(cfg, seed, "Normal-traffic", stems,
                                                      columns=cols)
            Xn = scaler.transform(Xn_raw_full[:, sub])
            dets = all_detectors(seed)
            for d in dets.values():
                d.fit(Xn[tr])
            rng = np.random.default_rng(seed)
            for a in ATTACKS:
                Xi_raw_full = inject(a, Xn_raw_full.copy(), full_cols, rng, cov)
                Xi = scaler.transform(Xi_raw_full[:, sub])
                E_neg, widx = partition_errors(Xn, model, te, L)
                E_pos, _ = partition_errors(Xi, model, te, L)
                if a in ("falsifying", "modifying"):
                    p = Xn_raw_full[widx, ixf["power"]]
                    keep = (~np.isnan(p)) & (p > 0)
                    widx, E_neg, E_pos = widx[keep], E_neg[keep], E_pos[keep]
                if len(widx) < 5:
                    continue
                y = np.r_[np.zeros(len(widx)), np.ones(len(widx))]
                for name, det in dets.items():
                    auc[a][name].append(roc_auc_score(
                        y, np.r_[det.score(Xn[widx]), det.score(Xi[widx])]))
                auc[a]["TCN-AE"].append(roc_auc_score(y, np.r_[E_neg.sum(1), E_pos.sum(1)]))
            print(f"  seed {seed} done")

        res = {a: {d: round(float(np.mean(v)), 4) for d, v in auc[a].items() if v}
               for a in ATTACKS if auc[a]["TCN-AE"]}
        out["modes"][mode] = {"n_features": len(cols), "auc": res,
                              "dropped": [c for c in full_cols if c not in cols]}
        print(f"{'attack':12s} " + " ".join(f"{d:>16s}" for d in detn))
        for a, r in res.items():
            print(f"{a:12s} " + " ".join(f"{r.get(d, float('nan')):16.3f}" for d in detn))

    print("\n=== saturation check: does every capable detector still hit the ceiling? ===")
    for mode, m in out["modes"].items():
        vals = [v for a, r in m["auc"].items() for d, v in r.items() if d != "IsolationForest"]
        print(f"{mode:12s} ({m['n_features']:2d} feats)  min={min(vals):.3f}  "
              f"max={max(vals):.3f}  saturated={'YES' if min(vals) > 0.99 else 'NO'}")

    dst = Path(ensure_dir(cfg["paths"]["results_dir"])) / "phase9_feature_ablation.json"
    json.dump(out, open(dst, "w"), indent=2)
    print(f"\nwrote {dst}")


if __name__ == "__main__":
    main()
