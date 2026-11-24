"""Effect size of an injection at the source (R2.2) and of benign controls (R2.9).

An injection is a paired perturbation: window i is observed as x_i (benign) and as
x_i + d_i (injected). Its size is measured here in three units, all fixed by the benign
TRAIN block of the Normal capture:

  standardized_shift      per-feature shift d_ij / sigma_j. sigma_j is the benign-train
                          SD used by the scaler (raw, unclipped shift), the post-clip shift
                          the detectors actually see, or an SD computed on another benign
                          reference set (e.g. benign chiller-on windows).
  mahalanobis_displacement  D_i = sqrt(d_i' P d_i) in standardized space, with P the
                          Ledoit-Wolf precision of the standardized benign train windows
                          (lw_precision). It accounts for correlated channels: shifting a
                          feature together with its derived copies is cheaper than breaking
                          their relation.
  conditional_sigma       1 / sqrt(P_jj): the SD of feature j given all other features, so
                          d_ij / conditional_sigma_j is the shift of one feature measured
                          against what the rest of the window predicts for it.

gaussian_oracle_auc(D) = Phi(D / sqrt 2) is the ROC-AUC of the optimal (linear) detector
for a pure location shift of size D between two Gaussians with a common covariance; it is
a reference scale, not a claim that the data are Gaussian.

Everything here is pure numpy/scipy/scikit-learn; experiment plumbing lives in
experiments/phase14_effect_size.py and experiments/phase13_benign_controls.py.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm
from sklearn.covariance import LedoitWolf


# ----------------------------------------------------------------------------- scaling
def impute(scaler, X: np.ndarray) -> np.ndarray:
    """NaN -> the scaler's benign-train median (the same imputation as Standardizer)."""
    X = np.asarray(X, float)
    return np.where(np.isnan(X), np.asarray(scaler.median)[None, :], X)


def standardize(scaler, X: np.ndarray, clip: bool = True) -> np.ndarray:
    """Standardizer.transform with the clip made optional (clip=True is identical)."""
    z = (impute(scaler, X) - scaler.mean) / scaler.std
    return np.clip(z, -scaler.clip, scaler.clip) if clip else z


def reference_sigma(scaler, X_ref: np.ndarray) -> np.ndarray:
    """Per-feature SD (raw units, ddof=0, NaN imputed as the scaler does) of a benign
    reference set. Features that are constant on the reference get SD 0: they have
    zero benign support there and a shift in those units is undefined."""
    return impute(scaler, X_ref).std(axis=0)


def standardized_shift(X_orig: np.ndarray, X_inj: np.ndarray, scaler,
                       feat_idx=None, sigma_ref: np.ndarray | None = None) -> dict:
    """Per-feature shift of injected vs original rows, (n, k) arrays for the columns in
    `feat_idx` (default: all).

      raw      (x_inj - x_orig) / scaler.std          benign-train sigma, no clip
      clipped  z(x_inj) - z(x_orig)                    what the detectors see (|z| <= clip)
      ref      (x_inj - x_orig) / sigma_ref            only if sigma_ref is given; NaN where
                                                       sigma_ref == 0 (zero benign support)
    Missing values are imputed before differencing, exactly as the detectors see them."""
    k = slice(None) if feat_idx is None else np.asarray(feat_idx)
    diff = (impute(scaler, X_inj) - impute(scaler, X_orig))[:, k]
    out = {"raw": diff / np.asarray(scaler.std)[k],
           "clipped": (standardize(scaler, X_inj) - standardize(scaler, X_orig))[:, k]}
    if sigma_ref is not None:
        s = np.asarray(sigma_ref, float)[k]
        with np.errstate(divide="ignore", invalid="ignore"):
            out["ref"] = np.where(s > 1e-12, diff / np.where(s > 1e-12, s, 1.0), np.nan)
    return out


# ------------------------------------------------------------------------- Mahalanobis
def lw_precision(Z_train: np.ndarray) -> tuple[np.ndarray, dict]:
    """Ledoit-Wolf precision of the standardized benign train windows. Returns (P, info)
    with info = {shrinkage, n, d, n_zero_var}. Zero-variance columns (constant on the
    benign train block) get their variance only from the shrinkage target, so a shift
    along them is measured against the regularisation, not against benign data; they
    are listed by the callers."""
    Z = np.asarray(Z_train, float)
    lw = LedoitWolf(assume_centered=False).fit(Z)
    zero = np.where(Z.std(axis=0) < 1e-12)[0]
    return lw.precision_, {"shrinkage": float(lw.shrinkage_), "n": int(Z.shape[0]),
                           "d": int(Z.shape[1]), "n_zero_var": int(len(zero)),
                           "zero_var_idx": zero.tolist()}


def quad_form(d: np.ndarray, P: np.ndarray) -> np.ndarray:
    d = np.atleast_2d(np.asarray(d, float))
    return np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", d, P, d), 0.0))


def mahalanobis_displacement(Z_orig: np.ndarray, Z_inj: np.ndarray, P: np.ndarray,
                             idx=None) -> np.ndarray:
    """D_i = sqrt(d_i' P d_i), d_i = z_inj_i - z_orig_i (standardized). With `idx`, only
    those coordinates are kept and the matching block P[idx, idx] is used (the
    displacement along a channel subset with every other channel held fixed)."""
    d = np.asarray(Z_inj, float) - np.asarray(Z_orig, float)
    if idx is None:
        return quad_form(d, P)
    idx = np.asarray(idx)
    return quad_form(d[:, idx], P[np.ix_(idx, idx)])


def mahalanobis_from(Z: np.ndarray, mu: np.ndarray, P: np.ndarray, idx=None) -> np.ndarray:
    """Distance of each row from a centre (e.g. the benign-train mean)."""
    Z = np.atleast_2d(np.asarray(Z, float))
    return mahalanobis_displacement(np.broadcast_to(mu, Z.shape), Z, P, idx)


def class_mean_D(Z_a: np.ndarray, Z_b: np.ndarray, P: np.ndarray, idx=None) -> float:
    """Mahalanobis distance between two group means (unpaired analogue of D)."""
    d = (np.asarray(Z_b, float).mean(0) - np.asarray(Z_a, float).mean(0))[None, :]
    if idx is not None:
        idx = np.asarray(idx)
        return float(quad_form(d[:, idx], P[np.ix_(idx, idx)])[0])
    return float(quad_form(d, P)[0])


def conditional_sigma(P: np.ndarray) -> np.ndarray:
    """SD of each standardized feature conditional on all others: 1 / sqrt(P_jj)."""
    return 1.0 / np.sqrt(np.diag(P))


def gaussian_oracle_auc(D) -> np.ndarray | float:
    """Phi(D / sqrt 2): AUC of the optimal detector for a location shift of size D."""
    r = norm.cdf(np.asarray(D, float) / np.sqrt(2.0))
    return float(r) if np.ndim(r) == 0 else r


# ------------------------------------------------------------------------ summaries
def summarize(v, digits: int = 4) -> dict:
    """median, IQR, mean, root-mean-square, q95, max and n of a 1-D sample (NaNs
    dropped). For D the rms is sqrt(mean d'Pd); with discrete features (timing columns,
    pump statuses) D is often multimodal and the mean is the more stable summary."""
    v = np.asarray(v, float).ravel()
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return {"n": 0, "median": None, "q25": None, "q75": None, "mean": None,
                "rms": None, "q95": None, "max": None}
    q25, med, q75, q95 = np.percentile(v, [25, 50, 75, 95])
    r = lambda x: round(float(x), digits)  # noqa: E731
    return {"n": int(len(v)), "median": r(med), "q25": r(q25), "q75": r(q75),
            "mean": r(v.mean()), "rms": r(np.sqrt(np.mean(v ** 2))), "q95": r(q95),
            "max": r(v.max())}


def summarize_shift(shift: dict, names: list[str], digits: int = 4) -> dict:
    """Per-feature median of the signed and absolute shift for each unit in `shift`."""
    out: dict = {}
    for j, f in enumerate(names):
        out[f] = {}
        for unit, arr in shift.items():
            col = np.asarray(arr)[:, j]
            col = col[~np.isnan(col)]
            if len(col) == 0:
                out[f][unit] = None
                continue
            out[f][unit] = {"median": round(float(np.median(col)), digits),
                            "median_abs": round(float(np.median(np.abs(col))), digits),
                            "q25": round(float(np.percentile(col, 25)), digits),
                            "q75": round(float(np.percentile(col, 75)), digits)}
    return out


# --------------------------------------------------------------------------- curves
def first_crossing(x, y, target: float) -> float | None:
    """Smallest x at which the curve y(x) reaches `target`, by linear interpolation
    between grid points (same rule as phase8's detection threshold). None if never."""
    x = [float(v) for v in x]; y = [float(v) for v in y]
    if not x:
        return None
    if y[0] >= target:
        return x[0]
    for i in range(1, len(x)):
        if y[i] >= target:
            a0, a1 = y[i - 1], y[i]
            if a1 == a0:
                return x[i]
            f = (target - a0) / (a1 - a0)
            return round(x[i - 1] + f * (x[i] - x[i - 1]), 4)
    return None


def interp_at(x, y, x0: float | None) -> float | None:
    """Piecewise-linear y(x0) on an increasing grid; None outside or if x0 is None."""
    if x0 is None:
        return None
    x = np.asarray(x, float); y = np.asarray(y, float)
    if x0 < x[0] - 1e-12 or x0 > x[-1] + 1e-12:
        return None
    return round(float(np.interp(x0, x, y)), 4)
