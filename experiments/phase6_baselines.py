"""Phase 6: detector baseline comparison on HELD-OUT, within-block injection windows.

Detectors are fit on the NORMAL train block; negatives and injected positives come from
the disjoint NORMAL test block, scored with reconstruction-error vectors whose causal
context stays WITHIN the test chunks (no cross-block leakage; symmetric context for
normal and injected). ROC-AUC measures held-out separability. TCN-AE vs PCA / Isolation
Forest / OC-SVM / dense-AE.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

from src.config import load_config, ensure_dir
from src.eval.runner import load_model, load_split, partition_errors
from src.eval.heldout import normal_raw, covert_timing_pool, inject, ATTACKS
from src.models.baselines import all_detectors


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config) if args.config else load_config()
    seq_len = cfg["model"]["seq_len"]
    rng = np.random.default_rng(cfg["seed"])

    model, scaler, columns = load_model(cfg)
    ix = {c: i for i, c in enumerate(columns)}
    split = load_split(cfg)
    train, test = np.array(split["train"]), np.array(split["test"])
    Xn_raw = normal_raw(cfg, columns)
    Xn = scaler.transform(Xn_raw)
    cov = covert_timing_pool(cfg)

    detectors = all_detectors(cfg["seed"])
    for d in detectors.values():
        d.fit(Xn[train])                                   # fit on TRAIN block only

    results, roc_data = {}, {}
    for atype in ATTACKS:
        Xi = scaler.transform(inject(atype, Xn_raw.copy(), columns, rng, cov))
        E_neg, widx = partition_errors(Xn, model, test, seq_len)
        E_pos, _ = partition_errors(Xi, model, test, seq_len)
        if atype in ("falsifying", "modifying"):           # physical attacks need a running chiller
            keep = (~np.isnan(Xn_raw[widx, ix["power"]])) & (Xn_raw[widx, ix["power"]] > 0)
            widx, E_neg, E_pos = widx[keep], E_neg[keep], E_pos[keep]
        if len(widx) < 5:
            continue
        y = np.r_[np.zeros(len(widx)), np.ones(len(widx))]
        results[atype] = {}
        for name, det in detectors.items():
            s = np.r_[det.score(Xn[widx]), det.score(Xi[widx])]
            results[atype][name] = round(float(roc_auc_score(y, s)), 4)
        s_tcn = np.r_[E_neg.sum(1), E_pos.sum(1)]
        results[atype]["TCN-AE"] = round(float(roc_auc_score(y, s_tcn)), 4)
        roc_data[atype] = (y, s_tcn)

    methods = ["PCA", "IsolationForest", "OCSVM", "DenseAE", "TCN-AE"]
    print(f"\n{'attack':12s} {'n':>4s} " + " ".join(f"{m:>15s}" for m in methods))
    for atype in results:
        n = len(roc_data[atype][0]) // 2
        print(f"{atype:12s} {n:4d} " + " ".join(f"{results[atype][m]:>15.3f}" for m in methods))

    res_dir = ensure_dir(cfg["paths"]["results_dir"])
    json.dump(results, open(Path(res_dir) / "phase6_baselines.json", "w"), indent=2)
    fig_dir = ensure_dir(Path(res_dir) / "figures")
    plt.figure(figsize=(5, 4))
    for atype, (y, s) in roc_data.items():
        fpr, tpr, _ = roc_curve(y, s)
        plt.plot(fpr, tpr, label=f"{atype} (AUC={roc_auc_score(y,s):.2f})")
    plt.plot([0, 1], [0, 1], "k:", lw=0.7); plt.xlabel("FPR"); plt.ylabel("TPR")
    plt.title("TCN-AE detection ROC (held-out, within-block)"); plt.legend(); plt.tight_layout()
    plt.savefig(Path(fig_dir) / "phase6_roc.png", dpi=150); plt.close()
    print("saved baseline table + ROC figure")


if __name__ == "__main__":
    main()
