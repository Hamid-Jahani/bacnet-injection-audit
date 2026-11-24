"""Figures added in the revision.

  fig_leakage.png               leaky minus honest ROC-AUC against attack severity for the
                                pinned random split (same scored windows as the honest
                                protocol), per detector: seed mean and 95% seed t-interval.
  fig_covert_observability.png  deviation of each inter-update interval of the chiller from
                                its segment median, covert vs benign segment, per capture
                                (from the interim value stream, as phase17 computes it).

Run: python -m experiments.make_revision_figures
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from src.config import ensure_dir, load_config
from src.features.windowize import MAX_UPDATE_GAP_S, update_events

DET = ["PCA", "IsolationForest", "OCSVM", "DenseAE", "TCN-AE"]
LAB = {"PCA": "PCA", "IsolationForest": "Isolation Forest", "OCSVM": "OC-SVM",
       "DenseAE": "Dense AE", "TCN-AE": "TCN AE"}
COL = {"PCA": "#1b6ca8", "IsolationForest": "#9a9a9a", "OCSVM": "#d98c1f",
       "DenseAE": "#5aa469", "TCN-AE": "#b23a48"}


def fig_leakage(res: Path, out: Path) -> None:
    b = json.loads((res / "phase10b_leakage_stats.json").read_text(encoding="utf-8"))
    cells = b["cells"]["random_split_pinned"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=True)
    for ax, a in zip(axes, ("falsifying", "modifying")):
        sev = sorted(cells[a], key=float)
        x = np.array([float(s) for s in sev])
        for k, d in enumerate(DET):
            m = np.array([cells[a][s][d]["delta"]["mean"] for s in sev])
            lo = np.array([cells[a][s][d]["delta"]["ci95_t"][0] for s in sev])
            hi = np.array([cells[a][s][d]["delta"]["ci95_t"][1] for s in sev])
            xs = x * (1 + 0.03 * (k - 2))
            ax.errorbar(xs, m, yerr=[m - lo, hi - m], color=COL[d], marker="o", ms=3,
                        lw=1, capsize=2, label=LAB[d])
        ax.axhline(0, color="k", lw=0.6)
        ax.set_xscale("log")
        ax.set_xticks([0.05, 0.1, 0.2, 0.5, 1.0])
        ax.set_xticklabels(["0.05", "0.1", "0.2", "0.5", "1"])
        ax.set_xlabel("severity $s$")
        ax.set_title(a, fontsize=9)
    axes[0].set_ylabel(r"$\Delta$AUC (leaky $-$ honest)")
    axes[1].legend(fontsize=7, frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(out / "fig_leakage.png", dpi=300)
    plt.close(fig)


def deviations(vals: pl.DataFrame) -> np.ndarray:
    ev = update_events(vals)
    iv = np.diff(ev)
    iv = iv[iv <= MAX_UPDATE_GAP_S]
    if iv.size < 2:
        return np.zeros(0)
    med = np.median(iv)
    iv = iv[(iv > 0.5 * med) & (iv < 1.5 * med)]
    return iv - np.median(iv)


def fig_covert(cfg: dict, res: Path, out: Path) -> None:
    obs = json.loads((res / "phase17_covert_observability.json").read_text(encoding="utf-8"))
    interim = Path(cfg["paths"]["interim_dir"])
    ch = cfg["controllers"]["chiller"]["ip"]
    caps = ["CCA-plaintext", "CCA-hash", "CCA-encryption"]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4), sharey=False)
    bins = np.linspace(-2.5, 2.5, 51)
    for ax, stem in zip(axes, caps):
        va = (pl.read_parquet(interim / f"{stem}.values.parquet",
                              columns=["time", "src", "obj_key", "value"])
              .drop_nulls("time").filter(pl.col("src") == ch))
        segs = obs["captures"][stem]["segments"]
        import datetime as dt
        n_seen = 0
        for lab, color in (("benign", "#1b6ca8"), ("covert", "#b23a48")):
            s = segs[lab]
            lo = dt.datetime.fromisoformat(s["start_utc"]).timestamp()
            hi = lo + s["hours"] * 3600
            d = deviations(va.filter((pl.col("time") >= lo) & (pl.col("time") < hi)))
            if d.size:
                n_seen += 1
                ax.hist(d, bins=bins, density=True, histtype="step", lw=1.2, color=color,
                        label=f"{lab}: {d.size} intervals")
            else:
                ax.plot([], [], color=color, label=f"{lab}: no updates")
        ax.set_xlim(bins[0], bins[-1])
        ax.set_ylim(0, ax.get_ylim()[1] * 1.45)        # head-room for the legend
        if n_seen == 0:
            ax.text(0.5, 0.45, "chiller values\nnever change", transform=ax.transAxes,
                    ha="center", va="center", fontsize=8, color="0.35")
        ax.set_title(stem.replace("CCA-", ""), fontsize=9)
        ax.set_xlabel("interval $-$ median (s)")
        ax.legend(fontsize=6.5, frameon=False, loc="upper left")
        ax.set_yticks([])
    axes[0].set_ylabel("density")
    fig.tight_layout()
    fig.savefig(out / "fig_covert_observability.png", dpi=300)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config) if args.config else load_config()
    res = Path(cfg["paths"]["results_dir"])
    out = ensure_dir(res / "figures")
    if (res / "phase10b_leakage_stats.json").exists():
        fig_leakage(res, Path(out))
    if (res / "phase17_covert_observability.json").exists():
        fig_covert(cfg, res, Path(out))
    print(f"wrote figures to {out}")


if __name__ == "__main__":
    main()
