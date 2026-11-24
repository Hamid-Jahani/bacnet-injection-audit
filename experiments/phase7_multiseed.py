"""Phase 7: multi-seed detection rigor on HELD-OUT, within-block injection windows.

Each seed retrains the TCN-AE on the NORMAL train block and scores normal vs injected
attacks on the disjoint NORMAL test block, with within-block context. Reports mean
+/- 95% CI and a paired test vs the best baseline. NOTE: PCA/OC-SVM are deterministic
given the fixed train block, so their across-seed variation reflects only the injection
draw; the Wilcoxon p at n=6 is floor-limited and reported as a consistency check only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score

from src.config import load_config, ensure_dir
from src.eval.runner import partition_errors
from src.eval.heldout import normal_raw, covert_timing_pool, inject, ATTACKS
from src.models.dataset import master_features
from src.models.train import train_tcn
from src.models.baselines import all_detectors

FILES = ["Normal-traffic", "Falsifying-in-chiller", "Modifying-in-chiller",
         "CCA-plaintext", "CCA-hash", "CCA-encryption"]


def _ci(a):
    a = np.asarray(a, float); m = a.mean()
    h = stats.t.ppf(0.975, len(a) - 1) * a.std(ddof=1) / np.sqrt(len(a)) if len(a) > 1 else 0.0
    return round(float(m), 4), round(float(h), 4)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="*", default=[42, 1, 2, 3, 4, 5])
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config) if args.config else load_config()
    L = cfg["model"]["seq_len"]
    stems = [s for s in FILES if (Path(cfg["paths"]["processed_dir"]) / f"{s}.labeled.parquet").exists()]
    columns = master_features(stems, cfg["paths"]["processed_dir"])
    Xn_raw = normal_raw(cfg, columns)
    cov = covert_timing_pool(cfg)
    ix = {c: i for i, c in enumerate(columns)}
    detn = ["PCA", "IsolationForest", "OCSVM", "DenseAE", "TCN-AE"]
    auc = {a: {d: [] for d in detn} for a in ATTACKS}

    for seed in args.seeds:
        model, scaler, _, (train_idx, _, test_idx) = train_tcn(cfg, seed, "Normal-traffic", stems)
        Xn = scaler.transform(Xn_raw)
        dets = all_detectors(seed)
        for d in dets.values():
            d.fit(Xn[train_idx])
        rng = np.random.default_rng(seed)
        for a in ATTACKS:
            Xi = scaler.transform(inject(a, Xn_raw.copy(), columns, rng, cov))
            E_neg, widx = partition_errors(Xn, model, test_idx, L)
            E_pos, _ = partition_errors(Xi, model, test_idx, L)
            if a in ("falsifying", "modifying"):
                keep = (~np.isnan(Xn_raw[widx, ix["power"]])) & (Xn_raw[widx, ix["power"]] > 0)
                widx, E_neg, E_pos = widx[keep], E_neg[keep], E_pos[keep]
            if len(widx) < 5:
                continue
            y = np.r_[np.zeros(len(widx)), np.ones(len(widx))]
            for name, det in dets.items():
                auc[a][name].append(roc_auc_score(y, np.r_[det.score(Xn[widx]), det.score(Xi[widx])]))
            auc[a]["TCN-AE"].append(roc_auc_score(y, np.r_[E_neg.sum(1), E_pos.sum(1)]))
        print(f"seed {seed} done")

    summary = {}
    print(f"\n{'attack':12s} " + " ".join(f"{d:>16s}" for d in detn))
    for a in ATTACKS:
        if not auc[a]["TCN-AE"]:
            continue
        summary[a] = {d: dict(zip(["mean", "ci95"], _ci(auc[a][d]))) for d in detn}
        row = " ".join(f"{summary[a][d]['mean']:.3f}+/-{summary[a][d]['ci95']:.3f}" for d in detn)
        print(f"{a:12s} {row}")
        base = max([d for d in detn if d != "TCN-AE"], key=lambda d: summary[a][d]["mean"])
        diff = np.array(auc[a]["TCN-AE"]) - np.array(auc[a][base])
        p = 1.0 if np.allclose(diff, 0) else float(stats.wilcoxon(auc[a]["TCN-AE"], auc[a][base], zero_method="zsplit").pvalue)
        summary[a]["vs_best_baseline"] = {"baseline": base, "mean_auc_diff": round(float(diff.mean()), 4),
                                          "wilcoxon_p": round(p, 4), "n_seeds": len(args.seeds)}
        print(f"             TCN-AE vs {base}: dAUC={diff.mean():+.4f}  p={p:.4f}")

    res = ensure_dir(cfg["paths"]["results_dir"])
    json.dump({"seeds": args.seeds, "held_out": True, "within_block": True,
               "summary": summary, "raw_auc": {a: {d: auc[a][d] for d in detn} for a in ATTACKS if auc[a]["TCN-AE"]}},
              open(Path(res) / "phase7_multiseed.json", "w"), indent=2)
    print("\nsaved phase7_multiseed.json")


if __name__ == "__main__":
    main()
