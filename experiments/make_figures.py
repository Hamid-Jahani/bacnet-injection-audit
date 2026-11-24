"""Generate publication figures on HELD-OUT data (consistent with the leakage-free,
within-block evaluation): feature correlation, attack signatures, reconstruction-error
distributions, per-attack MCUSUM timelines, ROC panels, AUC bars (from phase7),
explanation bars (from phase5), and SHAP panels. Run AFTER the pipeline.

All model-based reconstruction errors use within-block windows (partition_errors), so a
window's causal context never crosses a split boundary -- matching phase4/6/7.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import roc_curve, roc_auc_score

from src.config import load_config, ensure_dir
from src.eval.runner import load_model, load_split, partition_errors
from src.eval.heldout import normal_raw, covert_timing_pool, inject, ATTACKS
from src.models.tcn_ae import reconstruction_error
from src.models.baselines import all_detectors
from src.monitor.mcusum import MCUSUM
from src.explain.shap_ae import explain_indices

# Derived, not hardcoded: the manuscript's figure directory is inside this repository,
# while results_dir follows the config. A stale absolute path here silently writes figures
# somewhere the paper never reads, so regenerating them appears to do nothing.
_REPO = Path(__file__).resolve().parents[1]


def _fig_dirs(cfg: dict) -> list[Path]:
    # single destination: the manuscript's own figure folder in this repository
    return [_REPO / "paper" / "figures"]


FIG_DIRS: list[Path] = [_REPO / "paper" / "figures"]   # replaced in main() once cfg is loaded
plt.rcParams.update({"figure.dpi": 150, "font.size": 9, "axes.grid": True, "grid.alpha": 0.3})


def _seq(Xc, Xl, idx, L):
    s = idx - L + 1
    ctx = np.vstack([np.repeat(Xc[:1], -s, axis=0), Xc[:idx]]) if s < 0 else Xc[s:idx]
    return np.vstack([ctx, Xl[idx:idx + 1]])


def _save(fig, name):
    for d in FIG_DIRS:
        ensure_dir(d); fig.savefig(d / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig); print("saved", name)


class Ctx:
    def __init__(self, cfg):
        self.cfg = cfg
        self.L = cfg["model"]["seq_len"]
        self.model, self.scaler, self.cols = load_model(cfg)
        self.ix = {c: i for i, c in enumerate(self.cols)}
        split = load_split(cfg)
        self.train = np.array(split["train"]); self.calib = np.array(split["calib"])
        self.test = np.array(split["test"])
        self.Xn_raw = normal_raw(cfg, self.cols)
        self.Xn = self.scaler.transform(self.Xn_raw)
        self.cov = covert_timing_pool(cfg)
        self.rng = np.random.default_rng(cfg["seed"])
        # within-block normal test errors, aligned to last-window indices `widx`
        self.E_neg, self.widx = partition_errors(self.Xn, self.model, self.test, self.L)

    def inj(self, atype):
        return self.scaler.transform(inject(atype, self.Xn_raw.copy(), self.cols, self.rng, self.cov))

    def errs(self, atype):
        """Within-block (widx, E_neg, E_pos) for this attack; physical attacks keep
        only running-chiller windows (symmetric for normal and injected)."""
        Xi = self.inj(atype)
        E_pos, _ = partition_errors(Xi, self.model, self.test, self.L)
        widx, En, Ep = self.widx, self.E_neg, E_pos
        if atype in ("falsifying", "modifying"):
            p = self.Xn_raw[widx, self.ix["power"]]
            keep = (~np.isnan(p)) & (p > 0)
            widx, En, Ep = widx[keep], En[keep], Ep[keep]
        return Xi, widx, En, Ep


def fig_corr(c, names_dir):
    feats = ["packet_rate", "byte_rate", "bacnet_pkt_rate", "bacnet_obj_diversity", "chw_supply_temp",
             "chw_return_temp", "delta_t", "chw_flow", "power", "cooling_tons", "pump_status",
             "ahu_supply_temp", "outdoor_temp", "timing_iat_err_abs", "timing_peak_score"]
    feats = [f for f in feats if f in c.ix]
    M = c.Xn_raw[np.ix_(c.train, [c.ix[f] for f in feats])]
    M = M[~np.isnan(M).any(axis=1)]
    keep = [i for i in range(M.shape[1]) if np.std(M[:, i]) > 1e-9]   # drop constant cols
    feats = [feats[i] for i in keep]; M = M[:, keep]
    C = np.corrcoef(M, rowvar=False)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(C, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(feats))); ax.set_xticklabels(feats, rotation=90, fontsize=7)
    ax.set_yticks(range(len(feats))); ax.set_yticklabels(feats, fontsize=7)
    fig.colorbar(im, fraction=0.046); ax.set_title("Feature correlation (normal train block)")
    ax.grid(False); _save(fig, "fig_corr")


def fig_signatures(c):
    fig, ax = plt.subplots(2, 2, figsize=(9, 6))
    fal, rfal, _, _ = c.errs("falsifying")
    mod, rmod, _, _ = c.errs("modifying")
    cov, rcov, _, _ = c.errs("covert")

    def hist(ax_, n, atk, title, xl):
        ax_.hist(n, bins=25, alpha=0.6, label="normal", color="#4878a8")
        ax_.hist(atk, bins=25, alpha=0.6, label="attack", color="#d1604a")
        ax_.set_title(title); ax_.set_xlabel(xl); ax_.legend(fontsize=7)
    # standardized space (consistent with detector input), within-block windows
    hist(ax[0, 0], c.Xn[rfal, c.ix["chw_supply_temp"]], fal[rfal, c.ix["chw_supply_temp"]],
         "Falsifying: chw supply temp", "z")
    hist(ax[0, 1], c.Xn[rfal, c.ix["delta_t"]], fal[rfal, c.ix["delta_t"]], "Falsifying: delta_T", "z")
    hist(ax[1, 0], c.Xn[rmod, c.ix["pump_status"]], mod[rmod, c.ix["pump_status"]], "Modifying: pump status", "z")
    hist(ax[1, 1], c.Xn[rcov, c.ix["timing_peak_score"]], cov[rcov, c.ix["timing_peak_score"]],
         "Covert: timing peak score", "z")
    fig.suptitle("Attack feature signatures (held-out, within-block injection)")
    fig.tight_layout(); _save(fig, "fig_signatures")


def fig_error_dist(c):
    fig, ax = plt.subplots(figsize=(6.5, 4))
    data = [c.E_neg.sum(1)]; labels = ["normal"]
    for atype in ATTACKS:
        _, widx, _, Ep = c.errs(atype)
        if len(widx) < 3:
            continue
        data.append(Ep.sum(1)); labels.append(atype)
    ax.violinplot([np.log10(d + 1e-3) for d in data], showmedians=True)
    ax.set_xticks(range(1, len(labels) + 1)); ax.set_xticklabels(labels)
    ax.set_ylabel("$\\log_{10}$ reconstruction error")
    ax.set_title("Reconstruction error: held-out normal vs injected attacks")
    _save(fig, "fig_error_dist")


def fig_mcusum(c):
    E_tr, _ = partition_errors(c.Xn, c.model, c.train, c.L)
    E_ca, _ = partition_errors(c.Xn, c.model, c.calib, c.L)
    chart = MCUSUM(k=c.cfg["mcusum"]["k"]).fit(E_tr)
    H = chart.calibrate_h(E_ca, c.cfg["mcusum"]["arl0_target"])
    lead = c.E_neg[:40]                      # held-out normal lead-in (within-block)
    fig, ax = plt.subplots(3, 1, figsize=(8, 6), sharex=True)
    for i, atype in enumerate(ATTACKS):
        _, widx, _, Ep = c.errs(atype)
        if len(widx) < 3:
            continue
        Y = chart.run(np.vstack([lead, Ep]), H)["Y"]
        ax[i].plot(Y, color="purple", lw=0.9); ax[i].axhline(H, color="k", ls=":", lw=0.8)
        ax[i].axvline(len(lead), color="r", ls="--", lw=1); ax[i].set_ylabel(f"{atype}\nMCUSUM Y")
    ax[0].set_title("MCUSUM across a held-out normal$\\to$injected-attack transition")
    ax[-1].set_xlabel("window"); fig.tight_layout(); _save(fig, "fig_mcusum")


def fig_roc(c):
    dets = all_detectors(c.cfg["seed"])
    for d in dets.values():
        d.fit(c.Xn[c.train])
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.6))
    for j, atype in enumerate(ATTACKS):
        Xi, widx, En, Ep = c.errs(atype)
        if len(widx) < 3:
            continue
        y = np.r_[np.zeros(len(widx)), np.ones(len(widx))]
        for name, det in dets.items():
            s = np.r_[det.score(c.Xn[widx]), det.score(Xi[widx])]
            fpr, tpr, _ = roc_curve(y, s); ax[j].plot(fpr, tpr, lw=1, label=f"{name} ({roc_auc_score(y,s):.2f})")
        s = np.r_[En.sum(1), Ep.sum(1)]
        fpr, tpr, _ = roc_curve(y, s); ax[j].plot(fpr, tpr, lw=2, color="k", label=f"TCN-AE ({roc_auc_score(y,s):.2f})")
        ax[j].plot([0, 1], [0, 1], "k:", lw=0.6); ax[j].set_title(atype); ax[j].set_xlabel("FPR"); ax[j].legend(fontsize=6)
    ax[0].set_ylabel("TPR"); fig.suptitle("Held-out detection ROC by attack and detector")
    fig.tight_layout(); _save(fig, "fig_roc_panels")


def fig_auc_bars(cfg):
    p = Path(cfg["paths"]["results_dir"]) / "phase7_multiseed.json"
    if not p.exists():
        return
    js = json.load(open(p))["summary"]
    atks = [a for a in ATTACKS if a in js]
    dets = ["PCA", "IsolationForest", "OCSVM", "DenseAE", "TCN-AE"]
    fig, ax = plt.subplots(figsize=(8, 4)); w = 0.15
    for k, d in enumerate(dets):
        means = [js[a][d]["mean"] for a in atks]; cis = [js[a][d]["ci95"] for a in atks]
        ax.bar(np.arange(len(atks)) + k * w, means, w, yerr=cis, capsize=3, label=d)
    ax.set_xticks(np.arange(len(atks)) + 2 * w); ax.set_xticklabels(atks)
    ax.set_ylim(0.4, 1.02); ax.set_ylabel("ROC-AUC (mean $\\pm$ 95% CI)")
    ax.set_title("Detector AUC across seeds (held-out)"); ax.legend(fontsize=7, ncol=5, loc="lower center")
    fig.tight_layout(); _save(fig, "fig_auc_bars")


def fig_explanation_bars(cfg):
    p = Path(cfg["paths"]["results_dir"]) / "phase5_injected_explanation.json"
    if not p.exists():
        return
    js = json.load(open(p))
    # phase5b names the integrated row `shap_integrated_M{m}` when it sweeps the seed depth;
    # plot the depth the config reports on, falling back to the un-swept name.
    m_cfg = cfg["shap"]["top_m_error_features"]
    first = next((a for a in ATTACKS if a in js), None)
    integ = next((k for k in (f"shap_integrated_M{m_cfg}", "shap_integrated")
                  if first and k in js[first]), None)
    methods = ["error_topK", "corrmax", "shap_total"] + ([integ] if integ else [])
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for col, metric in enumerate(["direct_hit@K", "indirect_hit@K"]):
        w = 0.2
        for k, m in enumerate(methods):
            vals = [js[a][m][metric] for a in ATTACKS if a in js]
            ax[col].bar(np.arange(len(vals)) + k * w, vals, w, label=m)
        ax[col].set_xticks(np.arange(len([a for a in ATTACKS if a in js])) + 1.5 * w)
        ax[col].set_xticklabels([a for a in ATTACKS if a in js])
        ax[col].set_ylim(0, 1.05); ax[col].set_title(metric); ax[col].legend(fontsize=7)
    ax[0].set_ylabel("rate"); fig.suptitle("Explanation quality by method and attack (held-out)")
    fig.tight_layout(); _save(fig, "fig_explanation_bars")


def fig_shap_panels(c, n=8, nsamples=300):
    bg_idx = c.train[c.train >= c.L - 1]
    bg = c.Xn[c.rng.choice(bg_idx, min(c.cfg["shap"]["background_size"], len(bg_idx)), replace=False)]
    fig, ax = plt.subplots(1, 3, figsize=(12, 4))
    for j, atype in enumerate(ATTACKS):
        Xi, widx, _, _ = c.errs(atype)
        sel = np.sort(widx if len(widx) <= n else c.rng.choice(widx, n, replace=False))
        if len(sel) < 2:
            continue
        sv = []
        for i in sel:
            Xmix = c.Xn.copy(); Xmix[int(i)] = Xi[int(i)]
            sv.append(explain_indices(c.model, Xmix, [int(i)], c.L, bg, nsamples)[0])
        m = np.abs(np.vstack(sv)).mean(0); order = np.argsort(-m)[:10]
        ax[j].barh([c.cols[i] for i in order][::-1], m[order][::-1], color="#4878a8")
        ax[j].set_title(f"SHAP: {atype}"); ax[j].tick_params(labelsize=7)
    fig.suptitle("Mean $|$SHAP$|$ feature contributions by attack (held-out)")
    fig.tight_layout(); _save(fig, "fig_shap_panels")


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    global FIG_DIRS
    cfg = load_config(args.config) if args.config else load_config()
    FIG_DIRS = _fig_dirs(cfg)
    for d in FIG_DIRS:
        ensure_dir(d)
    print("figure output:", *[str(d) for d in FIG_DIRS], sep="\n  ")
    fig_auc_bars(cfg); fig_explanation_bars(cfg)
    c = Ctx(cfg)
    fig_corr(c, None); fig_signatures(c); fig_error_dist(c); fig_mcusum(c); fig_roc(c); fig_shap_panels(c)
    print("all figures generated")


if __name__ == "__main__":
    main()
