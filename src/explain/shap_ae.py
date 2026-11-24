"""SHAP attribution for the TCN autoencoder (the corr-max replacement).

Following Antwarg et al. (2020), we explain the autoencoder's reconstruction error
with kernel SHAP. The score explained is the total squared reconstruction error of a
window's features; SHAP attributes that anomaly score to the input features, against a
background of normal windows. Because the AE consumes a sequence, we explain the LAST
window's features holding its real preceding context fixed.
"""
from __future__ import annotations

import numpy as np
import torch

import shap

# Kernel SHAP must solve for EVERY feature, not a LASSO-selected subset.
#
# shap's KernelExplainer defaults to l1_reg="num_features(10)", which runs a LARS/LASSO
# selection before the Shapley regression and returns exactly phi=0 for all but 10 of the
# d features. With d=71 that silently discards 61 attributions per window, so the result is
# a Shapley solution on a selected subset rather than the attribution the paper reports --
# and because a top-K metric then breaks the 61-way zero tie by column order, the ranking
# below rank 10 is an artifact of feature ordering. l1_reg=0 is in shap's exempt list
# (_kernel.py: `self.l1_reg not in ["auto", False, 0]`) and solves for all varying features.
# The default has changed across shap releases, so requirements.txt pins the version.
L1_REG = 0


def _make_f(model, context: np.ndarray):
    """f: (n, d) candidate last-window vectors -> (n,) total last-step recon error."""
    dev = next(model.parameters()).device
    ctx = torch.tensor(context, dtype=torch.float32, device=dev)  # (seq_len-1, d)

    def f(Xlast: np.ndarray, chunk: int = 4096) -> np.ndarray:
        xl = torch.tensor(np.asarray(Xlast, dtype=np.float32), device=dev)
        outs = []
        with torch.no_grad():
            for i in range(0, xl.shape[0], chunk):
                xc = xl[i:i + chunk]
                n = xc.shape[0]
                seqs = torch.cat([ctx.unsqueeze(0).expand(n, -1, -1), xc.unsqueeze(1)], dim=1)
                xb = seqs.transpose(1, 2)  # (n, d, T)
                xh = model(xb)
                outs.append(((xb[..., -1] - xh[..., -1]) ** 2).sum(dim=1).cpu().numpy())
        return np.concatenate(outs)

    return f


def _context(X_std: np.ndarray, idx: int, seq_len: int) -> np.ndarray:
    start = idx - seq_len + 1
    if start < 0:
        pad = np.repeat(X_std[:1], -start, axis=0)
        return np.vstack([pad, X_std[max(0, start):idx]])
    return X_std[start:idx]


def explain_indices(model, X_std: np.ndarray, indices: list[int], seq_len: int,
                    background: np.ndarray, nsamples: int = 600) -> np.ndarray:
    """Return (len(indices), d) SHAP values of the TOTAL reconstruction error."""
    out = []
    for idx in indices:
        f = _make_f(model, _context(X_std, idx, seq_len))
        explainer = shap.KernelExplainer(f, background)
        sv = explainer.shap_values(X_std[idx:idx + 1], nsamples=nsamples,
                                   l1_reg=L1_REG, silent=True)
        out.append(np.asarray(sv).reshape(-1))
    return np.vstack(out)


def _make_fj(model, context: np.ndarray, j: int):
    """f: (n, d) -> (n,) the AE's reconstruction of output feature j at the last step."""
    dev = next(model.parameters()).device
    ctx = torch.tensor(context, dtype=torch.float32, device=dev)

    def f(Xlast: np.ndarray, chunk: int = 4096) -> np.ndarray:
        xl = torch.tensor(np.asarray(Xlast, dtype=np.float32), device=dev)
        outs = []
        with torch.no_grad():
            for i in range(0, xl.shape[0], chunk):
                xc = xl[i:i + chunk]
                n = xc.shape[0]
                seqs = torch.cat([ctx.unsqueeze(0).expand(n, -1, -1), xc.unsqueeze(1)], dim=1)
                xh = model(seqs.transpose(1, 2))
                outs.append(xh[:, j, -1].cpu().numpy())
        return np.concatenate(outs)

    return f


def explain_feature_recon(model, X_std: np.ndarray, idx: int, j: int, seq_len: int,
                          background: np.ndarray, nsamples: int = 600) -> np.ndarray:
    """SHAP values for predicting output feature j at window idx -> (d,) contributors."""
    f = _make_fj(model, _context(X_std, idx, seq_len), j)
    sv = shap.KernelExplainer(f, background).shap_values(
        X_std[idx:idx + 1], nsamples=nsamples, l1_reg=L1_REG, silent=True)
    return np.asarray(sv).reshape(-1)


def integrated_ranking(E_row: np.ndarray, model, X_std: np.ndarray, idx: int, seq_len: int,
                       background: np.ndarray, feature_names: list[str], top_m: int = 2,
                       nsamples: int = 400) -> list[str]:
    """Antwarg-style explanation: the top-M high reconstruction-error features, then their
    SHAP contributors (features that drive those reconstructions), de-duplicated -> ranked names.

    NOTE (metric confound): the first ``top_m`` entries are the error ranking verbatim, so a
    top-K evaluation of this ranking scores a hit on any feature with error-rank <= top_m
    regardless of what SHAP returns. Setting top_m >= K makes the top-K IDENTICAL to a plain
    reconstruction-error top-K. Any top-K metric computed on this ranking is therefore a
    function of top_m and must be reported as a sensitivity curve over it, never at a single
    arbitrary value -- see experiments/phase5d_integrated_shap_audit.py.
    """
    sv_by_j = seed_shap_vectors(E_row, model, X_std, idx, seq_len, background, top_m, nsamples)
    return rank_from_seed_vectors(E_row, sv_by_j, feature_names, top_m)


def seed_shap_vectors(E_row: np.ndarray, model, X_std: np.ndarray, idx: int, seq_len: int,
                      background: np.ndarray, top_m: int, nsamples: int = 400) -> dict[int, np.ndarray]:
    """|SHAP| of each of the top-M error features' own reconstruction, keyed by feature index.

    Cached separately from the ranking so a sweep over seed depths M' <= M can be assembled
    without recomputing kernel SHAP: the depth-M' contributor score is just the sum over the
    first M' of these vectors (see rank_from_seed_vectors).
    """
    return {int(j): np.abs(explain_feature_recon(model, X_std, idx, int(j), seq_len,
                                                 background, nsamples))
            for j in np.argsort(-E_row)[:top_m]}


def rank_from_seed_vectors(E_row: np.ndarray, sv_by_j: dict[int, np.ndarray],
                           feature_names: list[str], top_m: int) -> list[str]:
    """Assemble the depth-``top_m`` integrated ranking from cached per-seed SHAP vectors."""
    top_err = [int(j) for j in np.argsort(-E_row)[:top_m]]
    contrib = np.zeros(len(E_row))
    for j in top_err:
        sv = sv_by_j[j].copy()
        sv[j] = 0.0          # a seed feature is not a "contributor" to its own reconstruction
        contrib += sv
    ranked = list(top_err)
    for i in np.argsort(-contrib):
        if i not in ranked:
            ranked.append(int(i))
    return [feature_names[i] for i in ranked]
