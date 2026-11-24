"""Figures for the audit results (dose-response, seed-depth sweep, ablation, drift).

These are the paper's new findings and each currently appears only as a table. The
dose-response curves in particular are the argument: a table of detection thresholds
states that the detectors separate, whereas the curves show the ceiling they all sit on at
full strength and the fan-out that appears once the attack is weakened.

Run: python -m experiments.make_audit_figures
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.config import load_config, ensure_dir

_REPO = Path(__file__).resolve().parents[1]
plt.rcParams.update({"figure.dpi": 150, "font.size": 9, "axes.grid": True, "grid.alpha": 0.3})

# One colour per detector, stable across every panel so the eye can track a detector.
COLORS = {"PCA": "#4C72B0", "IsolationForest": "#DD8452", "OCSVM": "#55A868",
          "DenseAE": "#C44E52", "TCN-AE": "#8172B3"}
LABEL = {"PCA": "PCA", "IsolationForest": "Isolation Forest", "OCSVM": "One-class SVM",
         "DenseAE": "Dense AE", "TCN-AE": "TCN-AE"}


def _dirs(cfg):
    # single destination: the manuscript's own figure folder in this repository
    return [_REPO / "paper" / "figures"]


def _save(fig, name, dirs):
    for d in dirs:
        ensure_dir(d)
        fig.savefig(Path(d) / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("saved", name)


def fig_dose_response(res_dir, dirs):
    p = Path(res_dir) / "phase8_doseresponse.json"
    if not p.exists():
        return
    d = json.load(open(p))
    grid = d["grid"]
    # the covert curve is a cross-capture transplant (confounded with its capture of origin),
    # so the figure shows the two physical attacks only
    atts = [a for a in d["attacks"] if a in ("falsifying", "modifying")]
    fig, axes = plt.subplots(1, len(atts), figsize=(3.6 * len(atts), 2.9), sharey=True)
    for ax, a in zip(np.atleast_1d(axes), atts):
        A = d["attacks"][a]
        for det, curve in A["auc_by_severity"].items():
            ax.plot(grid, curve, marker="o", ms=2.5, lw=1.3,
                    color=COLORS.get(det), label=LABEL.get(det, det))
            lo, hi = A.get("auc_min_by_severity", {}).get(det), A.get("auc_max_by_severity", {}).get(det)
            if lo and hi:
                ax.fill_between(grid, lo, hi, color=COLORS.get(det), alpha=0.15, lw=0)
        ax.axhline(0.9, ls="--", lw=0.8, color="0.4")
        ax.axhline(0.5, ls=":", lw=0.8, color="0.6")
        ax.set_title(a.capitalize(), fontsize=9)
        ax.set_xlabel("attack severity $s$")
        ax.set_ylim(0.15, 1.03)
    np.atleast_1d(axes)[0].set_ylabel("ROC-AUC")
    np.atleast_1d(axes)[-1].legend(fontsize=6.5, loc="lower right", framealpha=0.9)
    fig.tight_layout()
    _save(fig, "fig_dose_response", dirs)


def fig_msweep(res_dir, dirs):
    p = Path(res_dir) / "phase5e_msweep_ns400.json"
    if not p.exists():
        return
    d = json.load(open(p))
    depths = d["depths"]
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    for a, v in d["attacks"].items():
        ax.plot(depths, [v["direct_hit_by_M"][str(m)] for m in depths],
                marker="o", ms=4, lw=1.5, label=a.capitalize())
        ax.axhline(v["error_topK_direct_hit"], ls=":", lw=0.7, color="0.7")
    ax.set_xlabel("seed depth $M$ (features taken from the error ranking)")
    ax.set_ylabel("direct hit@$K$")
    ax.set_xticks(depths)
    ax.set_ylim(-0.05, 1.05)
    ax.legend(fontsize=8)
    ax.set_title("Integrated-SHAP localisation is a function of its seed depth", fontsize=9)
    fig.tight_layout()
    _save(fig, "fig_msweep", dirs)


def fig_ablation(res_dir, dirs):
    p = Path(res_dir) / "phase9_feature_ablation.json"
    if not p.exists():
        return
    d = json.load(open(p))
    modes = list(d["modes"])
    atts = list(d["modes"][modes[0]]["auc"])
    dets = list(d["modes"][modes[0]]["auc"][atts[0]])
    fig, axes = plt.subplots(1, len(atts), figsize=(3.6 * len(atts), 3.0), sharey=True)
    x = np.arange(len(modes))
    w = 0.16
    for ax, a in zip(np.atleast_1d(axes), atts):
        for i, det in enumerate(dets):
            ax.bar(x + (i - 2) * w, [d["modes"][m]["auc"][a][det] for m in modes], w,
                   color=COLORS.get(det), label=LABEL.get(det, det))
        ax.axhline(0.5, ls=":", lw=0.8, color="0.5")
        ax.set_xticks(x)
        ax.set_xticklabels([m.replace("_", "\n") for m in modes], fontsize=7)
        ax.set_title(a.capitalize())
        ax.set_ylim(0, 1.05)
    np.atleast_1d(axes)[0].set_ylabel("ROC-AUC")
    np.atleast_1d(axes)[0].legend(fontsize=7, loc="lower left")
    fig.suptitle("Removing attack-aligned features de-saturates falsifying; "
                 "removing physical features leaves only covert", fontsize=9)
    fig.tight_layout()
    _save(fig, "fig_ablation", dirs)


def fig_drift(res_dir, dirs):
    p = Path(res_dir) / "phase12_drift_adaptation.json"
    if not p.exists():
        return
    d = json.load(open(p))
    caps = list(d["captures"])
    strats = list(d["captures"][caps[0]]["strategies"])
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    for s in strats:
        f = [d["captures"][c]["strategies"][s]["fpr_heldout_benign"] for c in caps]
        t = [d["captures"][c]["strategies"][s]["tpr_covert"] for c in caps]
        ax.scatter(f, t, s=42, label=s.replace("_", " "))
    ax.plot([0, 1], [0, 1], ls="--", lw=0.9, color="0.5")
    ax.text(0.52, 0.46, "no discrimination", fontsize=7, color="0.4", rotation=38)
    ax.set_xlabel("false-alarm rate on the capture's own held-out benign traffic")
    ax.set_ylabel("detection rate on covert windows")
    ax.set_xlim(-0.03, 1.03); ax.set_ylim(-0.03, 1.03)
    ax.legend(fontsize=8, loc="lower right")
    ax.set_title("Cross-day adaptation: no strategy reaches a usable operating point",
                 fontsize=9)
    fig.tight_layout()
    _save(fig, "fig_drift_adaptation", dirs)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config) if args.config else load_config()
    res, dirs = cfg["paths"]["results_dir"], _dirs(cfg)
    print("figure output:", *[str(x) for x in dirs], sep="\n  ")
    fig_dose_response(res, dirs)
    fig_msweep(res, dirs)
    fig_ablation(res, dirs)
    fig_drift(res, dirs)
    print("audit figures done")


if __name__ == "__main__":
    main()
