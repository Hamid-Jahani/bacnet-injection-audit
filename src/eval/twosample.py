"""Two-sample statistics for "did the distribution move, or change shape?" (R2.8).

All functions take two samples X (n, d) and Y (m, d) whose rows are windows in TIME
ORDER (the block-permutation test relies on that order). Every distance is Euclidean,
so the caller chooses the metric by choosing the coordinates (e.g. z-scores in units of
a reference sample).

Discrepancy measures
  energy_distance       Szekely-Rizzo energy distance, unbiased U-statistic
                        2 E|X-Y| - E|X-X'| - E|Y-Y'| (zero iff the laws are equal)
  mmd2                  squared MMD, RBF kernel, median-heuristic bandwidth, U-statistic
  hotelling_lw          Hotelling T^2 with a Ledoit-Wolf pooled covariance (location)
  forstner_distance     Forstner-Moonen distance between two SPD covariance matrices,
                        sqrt(sum_i log^2 lambda_i), lambda = generalized eigenvalues
  covariance_spectrum   top eigenvalues, log-det ratio, trace ratio, Forstner distance
  per_feature_variance  per-feature log variance ratio, standardized mean difference
                        and Brown-Forsythe (median-centred Levene) test, Holm-adjusted

Location / shape decomposition
  center                subtract each sample's own mean (removes location)
  center_scale          ... and divide each feature by that sample's own s.d.
  ShapeLocationPanel    all of the above statistics in one call on index sets of a
                        pooled matrix; re-centres / re-scales each group itself, so the
                        same object gives the observed value and every permutation value

Inference
  block_permutation_test  autocorrelation-preserving permutation test: thin each sample
                        to every `thin`-th window, cut the thinned series into blocks of
                        `block` consecutive windows, and permute whole blocks between the
                        two samples (B permutations, seeded). One-sided (large = more
                        different); p = (1 + #{T_b >= T_obs}) / (B + 1). With
                        residual="center" / "center_scale" each sample is replaced by its
                        own residuals first, so the null is "equal up to location" /
                        "equal up to location and per-feature scale".
  panel_permutation_test  one block_permutation_test per null family of the panel
                        (ShapeLocationPanel.FAMILIES), same seed, merged.
  pooled_p              combine exceedance counts of several seeded runs into one p.

The energy distance after mean-centring each sample measures the part of the discrepancy
that a location shift cannot explain; its ratio to the uncentred energy distance is the
"shape share" used by experiments/phase15_shape_location.py. The two are not an additive
decomposition (energy distance is not a squared norm of a mean difference), so the share
is a descriptive ratio, not a variance fraction; it can exceed 1 when centring removes
a location difference that partly masked a shape difference.
"""
from __future__ import annotations

import math
from typing import Callable

import numpy as np
from scipy import linalg as sla
from scipy import stats as st
from sklearn.covariance import LedoitWolf

_EPS = 1e-12


# ----------------------------------------------------------------------------- basics
def _sq_dists(A: np.ndarray, B: np.ndarray | None = None) -> np.ndarray:
    """Squared Euclidean distances via the Gram matrix (BLAS); exact zeros on the
    diagonal when B is None."""
    same = B is None
    B = A if same else B
    aa = np.einsum("ij,ij->i", A, A)
    bb = aa if same else np.einsum("ij,ij->i", B, B)
    D2 = aa[:, None] + bb[None, :] - 2.0 * (A @ B.T)
    np.maximum(D2, 0.0, out=D2)
    if same:
        np.fill_diagonal(D2, 0.0)
    return D2


def _energy_from_D(D: np.ndarray, nx: int) -> float:
    """Unbiased energy distance from a pooled distance matrix whose first nx rows are X."""
    n, m = nx, D.shape[0] - nx
    if n < 2 or m < 2:
        return float("nan")
    exx = D[:n, :n].sum() / (n * (n - 1))
    eyy = D[n:, n:].sum() / (m * (m - 1))
    exy = D[:n, n:].mean()
    return float(2.0 * exy - exx - eyy)


def _mmd2_from_K(K: np.ndarray, nx: int) -> float:
    """Unbiased squared MMD from a pooled kernel matrix (diagonal excluded)."""
    n, m = nx, K.shape[0] - nx
    if n < 2 or m < 2:
        return float("nan")
    kxx = (K[:n, :n].sum() - np.trace(K[:n, :n])) / (n * (n - 1))
    kyy = (K[n:, n:].sum() - np.trace(K[n:, n:])) / (m * (m - 1))
    kxy = K[:n, n:].mean()
    return float(kxx + kyy - 2.0 * kxy)


def median_bandwidth(Z: np.ndarray, max_rows: int = 4000) -> float:
    """Median heuristic: median pairwise Euclidean distance of the pooled sample
    (off-diagonal). Uses the first max_rows rows of an evenly spaced subsample when
    the sample is larger (deterministic)."""
    if len(Z) > max_rows:
        Z = Z[np.linspace(0, len(Z) - 1, max_rows).round().astype(int)]
    D2 = _sq_dists(Z)
    iu = np.triu_indices(len(Z), 1)
    med = float(np.sqrt(np.median(D2[iu]))) if len(iu[0]) else 1.0
    return med if med > _EPS else 1.0


def center(X: np.ndarray) -> np.ndarray:
    return X - X.mean(axis=0, keepdims=True)


def center_scale(X: np.ndarray) -> np.ndarray:
    """Centre on the sample's own mean and divide each feature by the sample's own s.d.
    (ddof=1); a feature that is constant in the sample stays at zero."""
    Xc = center(X)
    sd = X.std(axis=0, ddof=1, keepdims=True) if len(X) > 1 else np.ones((1, X.shape[1]))
    return Xc / np.where(sd > _EPS, sd, 1.0)


# ----------------------------------------------------------------------------- distances
def energy_distance(X: np.ndarray, Y: np.ndarray) -> float:
    Z = np.vstack([X, Y])
    return _energy_from_D(np.sqrt(_sq_dists(Z)), len(X))


def mmd2(X: np.ndarray, Y: np.ndarray, bandwidth: float | None = None) -> tuple[float, float]:
    """Unbiased squared MMD with k(x, y) = exp(-|x-y|^2 / (2 bw^2)); bw defaults to the
    median heuristic on the pooled sample. Returns (mmd2, bandwidth)."""
    Z = np.vstack([X, Y])
    bw = median_bandwidth(Z) if bandwidth is None else float(bandwidth)
    K = np.exp(-_sq_dists(Z) / (2.0 * bw * bw))
    return _mmd2_from_K(K, len(X)), bw


def _ledoit_wolf(X: np.ndarray, assume_centered: bool = False) -> np.ndarray:
    """Ledoit-Wolf shrinkage covariance, the same estimator as
    sklearn.covariance.LedoitWolf (shrinkage toward mu*I, mu = trace/d, MLE scaling 1/n)
    written in plain numpy: it is evaluated thousands of times inside the permutation
    loops, where the sklearn wrapper's validation overhead dominates."""
    n, d = X.shape
    if d == 1 or n < 2:
        return LedoitWolf(assume_centered=assume_centered).fit(X).covariance_
    if not assume_centered:
        X = X - X.mean(axis=0)
    X2 = X * X
    emp_trace = X2.sum(axis=0) / n
    mu = emp_trace.sum() / d
    XtX = X.T @ X
    beta_ = float(np.sum(X2.T @ X2))
    delta_ = float(np.sum(XtX ** 2)) / n ** 2
    beta = (beta_ / n - delta_) / (d * n)
    delta = (delta_ - 2.0 * mu * emp_trace.sum() + d * mu ** 2) / d
    beta = min(beta, delta)
    shrink = 0.0 if beta == 0 else beta / delta
    C = (1.0 - shrink) * (XtX / n)
    C[np.diag_indices(d)] += shrink * mu
    return C


def lw_cov(X: np.ndarray, assume_centered: bool = False) -> np.ndarray:
    """Ledoit-Wolf shrinkage covariance with a tiny ridge so it is always SPD (a sample
    whose features are all constant would otherwise give the zero matrix)."""
    C = _ledoit_wolf(X, assume_centered)
    ridge = 1e-9 * max(float(np.trace(C)) / C.shape[0], 1e-12)
    return C + ridge * np.eye(C.shape[0])


def hotelling_lw(X: np.ndarray, Y: np.ndarray) -> dict:
    """Two-sample Hotelling T^2 with the Ledoit-Wolf covariance of the pooled
    within-group residuals. `p_nominal` is the textbook F reference, valid only for iid
    Gaussian rows without shrinkage; use a permutation p for inference."""
    n, m = len(X), len(Y)
    N, p = n + m, X.shape[1]
    dlt = X.mean(axis=0) - Y.mean(axis=0)
    R = np.vstack([center(X), center(Y)])
    S = lw_cov(R, assume_centered=True) * (N / max(N - 2, 1))
    q = float(dlt @ np.linalg.solve(S, dlt))
    T2 = n * m / N * q
    if N - p - 1 > 0:
        F = (N - p - 1) / (p * (N - 2)) * T2
        p_nom = float(st.f.sf(F, p, N - p - 1))
    else:
        p_nom = float("nan")
    return {"T2": float(T2), "mahalanobis_D": float(math.sqrt(max(q, 0.0))),
            "p_nominal": p_nom}


def generalized_eigs(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Eigenvalues lambda of A v = lambda B v (A, B SPD), ascending."""
    return sla.eigh(A, B, eigvals_only=True)


def forstner_distance(A: np.ndarray, B: np.ndarray) -> float:
    """Forstner-Moonen (affine-invariant) distance between SPD matrices A and B."""
    lam = np.clip(generalized_eigs(A, B), _EPS, None)
    return float(np.sqrt(np.sum(np.log(lam) ** 2)))


def covariance_spectrum(X: np.ndarray, Y: np.ndarray, top: int = 5) -> dict:
    """Covariance comparison. Top eigenvalues use the plain sample covariance (ddof=1);
    log-determinants, the generalized spectrum and the Forstner distance use the
    Ledoit-Wolf estimate (SPD even when d > n). logdet_ratio = logdet(S_Y) - logdet(S_X)
    in nats; > 0 means Y occupies more volume."""
    ex = np.sort(np.linalg.eigvalsh(np.cov(X, rowvar=False, ddof=1)))[::-1]
    ey = np.sort(np.linalg.eigvalsh(np.cov(Y, rowvar=False, ddof=1)))[::-1]
    Ax, Ay = lw_cov(X), lw_cov(Y)
    ldx = float(np.linalg.slogdet(Ax)[1]); ldy = float(np.linalg.slogdet(Ay)[1])
    lam = np.clip(generalized_eigs(Ay, Ax), _EPS, None)   # spectrum of S_X^-1 S_Y
    tx, ty = float(np.trace(np.cov(X, rowvar=False))), float(np.trace(np.cov(Y, rowvar=False)))
    return {
        "top_eigs_x": [float(v) for v in ex[:top]],
        "top_eigs_y": [float(v) for v in ey[:top]],
        "top_share_x": float(ex[:top].sum() / max(ex.sum(), _EPS)),
        "top_share_y": float(ey[:top].sum() / max(ey.sum(), _EPS)),
        "trace_x": tx, "trace_y": ty, "trace_ratio": float(ty / tx) if tx > _EPS else float("nan"),
        "logdet_x_lw": ldx, "logdet_y_lw": ldy, "logdet_ratio_lw": ldy - ldx,
        "gen_eig_max": float(lam.max()), "gen_eig_min": float(lam.min()),
        "forstner": float(np.sqrt(np.sum(np.log(lam) ** 2))),
    }


def holm(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    out = np.full(len(p), np.nan)
    ok = np.flatnonzero(~np.isnan(p))
    if len(ok) == 0:
        return out
    order = ok[np.argsort(p[ok])]
    m, run = len(ok), 0.0
    for r, i in enumerate(order):
        run = max(run, (m - r) * p[i])
        out[i] = min(1.0, run)
    return out


def per_feature_variance(X: np.ndarray, Y: np.ndarray, names: list[str],
                         X_test: np.ndarray | None = None,
                         Y_test: np.ndarray | None = None) -> list[dict]:
    """Per-feature scale and location comparison, sorted by |log variance ratio|.

    log_var_ratio = ln(var_Y / var_X) (natural log, ddof=1, eps-floored; `degenerate`
    flags a feature that is constant in either sample, whose ratio is then only a
    floor-limited sign). smd = (mean_Y - mean_X) / sqrt((var_X + var_Y) / 2).
    The Brown-Forsythe test (Levene, median-centred) runs on X_test / Y_test when given
    (the thinned samples, to weaken autocorrelation), otherwise on X / Y; p-values are
    Holm-adjusted across the features."""
    Xt = X if X_test is None else X_test
    Yt = Y if Y_test is None else Y_test
    vx, vy = X.var(axis=0, ddof=1), Y.var(axis=0, ddof=1)
    mx, my = X.mean(axis=0), Y.mean(axis=0)
    lvr = np.log((vy + _EPS) / (vx + _EPS))
    sp = np.sqrt((vx + vy) / 2.0)
    smd = np.where(sp > _EPS, (my - mx) / np.where(sp > _EPS, sp, 1.0), 0.0)
    pbf = np.full(X.shape[1], np.nan); wbf = np.full(X.shape[1], np.nan)
    for k in range(X.shape[1]):
        a, b = Xt[:, k], Yt[:, k]
        if np.ptp(a) <= _EPS and np.ptp(b) <= _EPS:
            continue
        with np.errstate(all="ignore"):
            r = st.levene(a, b, center="median")
        wbf[k], pbf[k] = float(r.statistic), float(r.pvalue)
    padj = holm(pbf)
    rows = [{"feature": names[k], "var_x": float(vx[k]), "var_y": float(vy[k]),
             "log_var_ratio": float(lvr[k]), "smd": float(smd[k]),
             "bf_W": None if np.isnan(wbf[k]) else float(wbf[k]),
             "bf_p": None if np.isnan(pbf[k]) else float(pbf[k]),
             "bf_p_holm": None if np.isnan(padj[k]) else float(padj[k]),
             "degenerate": bool(vx[k] <= 1e-10 or vy[k] <= 1e-10)}
            for k in range(X.shape[1])]
    return sorted(rows, key=lambda r: -abs(r["log_var_ratio"]))


# ----------------------------------------------------------------------------- panel
class ShapeLocationPanel:
    """Every shape/location statistic on index sets (ix, iy) of a pooled matrix Z.

    Each call re-centres (and re-scales) the two groups on their OWN means (and s.d.s),
    exactly as for the observed samples, so a permutation replicate mimics the observed
    construction. Bandwidths are fixed at construction (median heuristic on the observed
    pooled raw / centred samples) so permutation replicates use the same kernel.

    Statistics (all "larger = more different"):
      ed_total, ed_centred, ed_centred_scaled, mmd2_total, mmd2_centred,
      hotelling_T2, forstner
    """

    KEYS = ("ed_total", "ed_centred", "ed_centred_scaled", "mmd2_total", "mmd2_centred",
            "hotelling_T2", "forstner")
    # Null hypothesis of each statistic, i.e. what the permutation must leave invariant.
    # "none": X and Y identically distributed (permute the samples as they are);
    # "center": identical up to a location shift (permute the samples' own-mean residuals);
    # "center_scale": identical up to location and per-feature scale (permute the
    # samples' own standardized residuals). Permuting un-residualized data for a shape
    # statistic would mix two shifted (or rescaled) populations in every replicate and
    # inflate the null distribution, i.e. make the shape test blind whenever location
    # differs.
    FAMILIES = {"none": ("ed_total", "mmd2_total", "hotelling_T2"),
                "center": ("ed_centred", "mmd2_centred", "forstner"),
                "center_scale": ("ed_centred_scaled",)}

    def __init__(self, bw_total: float, bw_centred: float,
                 keys: tuple[str, ...] | None = None) -> None:
        self.bw_total = float(bw_total)
        self.bw_centred = float(bw_centred)
        self.keys = tuple(keys) if keys else self.KEYS

    @classmethod
    def for_samples(cls, X: np.ndarray, Y: np.ndarray) -> "ShapeLocationPanel":
        return cls(median_bandwidth(np.vstack([X, Y])),
                   median_bandwidth(np.vstack([center(X), center(Y)])))

    def restricted(self, keys) -> "ShapeLocationPanel":
        return ShapeLocationPanel(self.bw_total, self.bw_centred, tuple(keys))

    def __call__(self, Z: np.ndarray, ix: np.ndarray, iy: np.ndarray) -> dict:
        return self.compute(Z[ix], Z[iy])

    def compute(self, X: np.ndarray, Y: np.ndarray) -> dict:
        nx, k = len(X), set(self.keys)
        out = {}
        if k & {"ed_total", "mmd2_total"}:
            D2 = _sq_dists(np.vstack([X, Y]))
            if "ed_total" in k:
                out["ed_total"] = _energy_from_D(np.sqrt(D2), nx)
            if "mmd2_total" in k:
                out["mmd2_total"] = _mmd2_from_K(np.exp(-D2 / (2 * self.bw_total ** 2)), nx)
        if k & {"ed_centred", "mmd2_centred"}:
            D2c = _sq_dists(np.vstack([center(X), center(Y)]))
            if "ed_centred" in k:
                out["ed_centred"] = _energy_from_D(np.sqrt(D2c), nx)
            if "mmd2_centred" in k:
                out["mmd2_centred"] = _mmd2_from_K(np.exp(-D2c / (2 * self.bw_centred ** 2)), nx)
        if "ed_centred_scaled" in k:
            Ps = np.vstack([center_scale(X), center_scale(Y)])
            out["ed_centred_scaled"] = _energy_from_D(np.sqrt(_sq_dists(Ps)), nx)
        if "hotelling_T2" in k:
            out["hotelling_T2"] = hotelling_lw(X, Y)["T2"]
        if "forstner" in k:
            out["forstner"] = forstner_distance(lw_cov(X), lw_cov(Y))
        return {key: out[key] for key in self.keys}


def residualize(X: np.ndarray, how: str | None) -> np.ndarray:
    if how in (None, "none"):
        return X
    if how == "center":
        return center(X)
    if how == "center_scale":
        return center_scale(X)
    raise ValueError(how)


# ----------------------------------------------------------------------------- inference
def thin_and_block(n: int, thin: int, block: int) -> tuple[np.ndarray, list[np.ndarray]]:
    """Indices kept after thinning a length-n time-ordered sample to every thin-th row
    (starting at row 0), and the thinned positions cut into consecutive blocks of
    `block` (the last block may be shorter)."""
    keep = np.arange(0, n, max(1, thin))
    pos = np.arange(len(keep))
    blocks = [pos[i:i + block] for i in range(0, len(pos), max(1, block))]
    return keep, blocks


def block_permutation_test(stat_fn: Callable[[np.ndarray, np.ndarray, np.ndarray], dict],
                           X: np.ndarray, Y: np.ndarray, *, thin: int = 8, block: int = 4,
                           B: int = 1999, seed: int = 0,
                           residual: str | None = None) -> dict:
    """Block-permutation test of H0: X and Y have the same distribution, or, with
    `residual` = "center" / "center_scale", the same distribution up to location / up to
    location and per-feature scale (the thinned samples are then replaced by their own
    residuals before pooling, so the replicates never mix two shifted populations).

    X, Y must be in time order. Each is thinned to every `thin`-th row, the thinned
    series is cut into blocks of `block` consecutive rows, and whole blocks are
    reassigned between the two samples (keeping the number of blocks per sample), so the
    within-block autocorrelation is carried into every replicate. `stat_fn(Z, ix, iy)`
    returns a dict of statistics computed on rows ix (sample X) and iy (sample Y) of the
    pooled thinned matrix Z; every key is tested one-sided (large = more different).
    Exchangeability of blocks is approximate: dependence that outlasts one block
    (thin * block windows) makes the test anti-conservative.

    Returns observed (thinned) statistics, p-values, exceedance counts and the design
    (thinned sizes, block counts, log10 of the number of distinct block assignments, so a
    reader can see when B exceeds the attainable permutation count)."""
    kx, bx = thin_and_block(len(X), thin, block)
    ky, by = thin_and_block(len(Y), thin, block)
    Z = np.vstack([residualize(X[kx], residual), residualize(Y[ky], residual)])
    nx = len(kx)
    blocks = [b for b in bx] + [b + nx for b in by]
    nbx = len(bx)
    obs = stat_fn(Z, np.arange(nx), nx + np.arange(len(ky)))
    keys = list(obs)
    ge = {k: 0 for k in keys}
    rng = np.random.default_rng(seed)
    for _ in range(B):
        perm = rng.permutation(len(blocks))
        ix = np.concatenate([blocks[i] for i in perm[:nbx]])
        iy = np.concatenate([blocks[i] for i in perm[nbx:]])
        val = stat_fn(Z, ix, iy)
        for k in keys:
            o = obs[k]
            if np.isnan(o) or np.isnan(val[k]):
                continue
            if val[k] >= o - 1e-10 * max(abs(o), 1.0):
                ge[k] += 1
    p = {k: (None if np.isnan(obs[k]) else (1 + ge[k]) / (B + 1)) for k in keys}
    return {"observed": {k: float(obs[k]) for k in keys}, "p": p, "n_exceed": ge, "B": B,
            "seed": int(seed), "thin": thin, "block": block, "residual": residual or "none",
            "n_x_thin": int(nx), "n_y_thin": int(len(ky)),
            "blocks_x": int(nbx), "blocks_y": int(len(by)),
            "log10_n_assignments": _log10_comb(len(blocks), nbx)}


def _log10_comb(n: int, k: int) -> float:
    return float((math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1))
                 / math.log(10))


def panel_permutation_test(panel: "ShapeLocationPanel", X: np.ndarray, Y: np.ndarray, *,
                           thin: int = 8, block: int = 4, B: int = 1999,
                           seed: int = 0) -> dict:
    """Run block_permutation_test once per null family of the panel (same seed, hence the
    same block assignments in every family) and merge the results into one record."""
    merged: dict = {}
    for fam, keys in ShapeLocationPanel.FAMILIES.items():
        keys = [k for k in keys if k in panel.keys]
        if not keys:
            continue
        r = block_permutation_test(panel.restricted(keys), X, Y, thin=thin, block=block,
                                   B=B, seed=seed, residual=fam)
        if not merged:
            merged = {k: v for k, v in r.items() if k not in ("observed", "p", "n_exceed",
                                                               "residual")}
            merged.update(observed={}, p={}, n_exceed={}, residual={})
        merged["observed"].update(r["observed"]); merged["p"].update(r["p"])
        merged["n_exceed"].update(r["n_exceed"])
        merged["residual"].update({k: fam for k in keys})
    return merged


def pooled_p(runs: list[dict], key: str) -> float | None:
    """Combine seeded runs of block_permutation_test into one Monte-Carlo p-value,
    p = (1 + sum exceedances) / (1 + sum B)."""
    runs = [r for r in runs if r["p"].get(key) is not None]
    if not runs:
        return None
    ge = sum(r["n_exceed"][key] for r in runs)
    b = sum(r["B"] for r in runs)
    return (1 + ge) / (1 + b)


# ----------------------------------------------------------------------------- fast engine
def _permutation_indicators(blocks: list[np.ndarray], nbx: int, N: int, B: int,
                            rng: np.random.Generator) -> np.ndarray:
    """Boolean (N, B) matrix; column b marks the rows given to sample X in replicate b.
    Consumes the generator exactly like block_permutation_test (one permutation of the
    block list per replicate), so both engines see the same assignments for a seed."""
    U = np.zeros((N, B), dtype=bool)
    for b in range(B):
        perm = rng.permutation(len(blocks))
        U[np.concatenate([blocks[i] for i in perm[:nbx]]), b] = True
    return U


def _batched_pair_sums(M: np.ndarray, U: np.ndarray) -> tuple[np.ndarray, ...]:
    """For a symmetric matrix M and indicator columns U: per column, the sums of M over
    X x X, Y x Y (both excluding the diagonal) and X x Y, plus the group sizes."""
    Uf = U.astype(np.float64)
    n = Uf.sum(axis=0); m = M.shape[0] - n
    MU = M @ Uf
    sxx = (Uf * MU).sum(axis=0)
    sx_all = M.sum(axis=1) @ Uf
    sxy = sx_all - sxx
    syy = M.sum() - 2.0 * sxy - sxx
    dg = np.diag(M)
    dx = dg @ Uf; dy = dg.sum() - dx
    return sxx - dx, syy - dy, sxy, n, m


def _ed_batch(D: np.ndarray, U: np.ndarray) -> np.ndarray:
    sxx, syy, sxy, n, m = _batched_pair_sums(D, U)
    return 2.0 * sxy / (n * m) - sxx / (n * (n - 1)) - syy / (m * (m - 1))


def _mmd_batch(K: np.ndarray, U: np.ndarray) -> np.ndarray:
    sxx, syy, sxy, n, m = _batched_pair_sums(K, U)
    return sxx / (n * (n - 1)) + syy / (m * (m - 1)) - 2.0 * sxy / (n * m)


def fast_panel_permutation_test(X: np.ndarray, Y: np.ndarray, *, bw_total: float,
                                bw_centred: float, thin: int = 8, block: int = 4,
                                B: int = 1999, seed: int = 0,
                                keys: tuple[str, ...] = ShapeLocationPanel.KEYS,
                                chunk: int = 500) -> dict:
    """Vectorized equivalent of panel_permutation_test (same thinning, blocks and, for a
    given seed, the same block assignments), used for the full analysis.

    Exact correspondences with ShapeLocationPanel replicates:
      ed_total, mmd2_total          identical (pairwise sums over a fixed pooled matrix)
      ed_centred, mmd2_centred      identical: own-mean residuals are permuted and each
                                    replicate group is re-centred (only the X-Y cross
                                    distances change under re-centring; they are
                                    recomputed per replicate)
      forstner                      identical (covariances are translation invariant)
      ed_centred_scaled             identical: own-standardized residuals are permuted
                                    and each replicate group is re-standardized (full
                                    recomputation per replicate; the slowest statistic)
    Deliberate simplification (documented in the output under "statistic_notes"):
      hotelling_T2                  the replicate statistic uses a FIXED metric, the
                                    Ledoit-Wolf covariance of the pooled thinned sample
                                    (label-free, so the permutation test is exact for it);
                                    the observed value is computed with that same metric
    Re-centring / re-standardizing the replicate groups matters: the observed centred
    statistics carry an O(1/n) negative bias from estimating each sample's own mean
    (and s.d.), and a replicate must carry the same bias or the test is conservative.
    """
    keys = tuple(keys)
    kx, bx = thin_and_block(len(X), thin, block)
    ky, by = thin_and_block(len(Y), thin, block)
    Xt, Yt = X[kx], Y[ky]
    nx, N = len(kx), len(kx) + len(ky)
    blocks = [b for b in bx] + [b + nx for b in by]
    nbx = len(bx)
    rng = np.random.default_rng(seed)
    U = _permutation_indicators(blocks, nbx, N, B, rng)
    U0 = np.zeros((N, 1), dtype=bool); U0[:nx, 0] = True

    obs: dict = {}
    reps: dict = {}

    def run(fn, M, k):
        obs[k] = float(fn(M, U0)[0])
        reps[k] = np.concatenate([fn(M, U[:, i:i + chunk]) for i in range(0, B, chunk)])

    if {"ed_total", "mmd2_total", "hotelling_T2"} & set(keys):
        Z = np.vstack([Xt, Yt])
        D2 = _sq_dists(Z)
        if "ed_total" in keys:
            run(_ed_batch, np.sqrt(D2), "ed_total")
        if "mmd2_total" in keys:
            run(_mmd_batch, np.exp(-D2 / (2 * bw_total ** 2)), "mmd2_total")
        if "hotelling_T2" in keys:
            Mh = np.linalg.inv(lw_cov(Z))
            zsum = Z.sum(axis=0)

            def hot(_, UU):
                Uf = UU.astype(np.float64)
                n = Uf.sum(axis=0); m = N - n
                Sx = Z.T @ Uf
                dl = Sx / n - (zsum[:, None] - Sx) / m
                return n * m / N * np.einsum("ib,ib->b", dl, Mh @ dl)
            run(hot, None, "hotelling_T2")

    if {"ed_centred", "mmd2_centred", "forstner"} & set(keys):
        Zc = np.vstack([center(Xt), center(Yt)])
        D2c = _sq_dists(Zc)
        need_ed, need_mmd = "ed_centred" in keys, "mmd2_centred" in keys
        Dc = np.sqrt(D2c) if need_ed else None
        Kc = np.exp(-D2c / (2 * bw_centred ** 2)) if need_mmd else None
        wd = _batched_pair_sums(Dc, np.hstack([U0, U])) if need_ed else None
        wk = _batched_pair_sums(Kc, np.hstack([U0, U])) if need_mmd else None
        ed_c = np.empty(B + 1); mmd_c = np.empty(B + 1); fm = np.empty(B + 1)
        for b in range(B + 1):
            col = U0[:, 0] if b == 0 else U[:, b - 1]
            ix, iy = np.flatnonzero(col), np.flatnonzero(~col)
            if need_ed or need_mmd:
                dl = Zc[ix].mean(axis=0) - Zc[iy].mean(axis=0)
                pz = Zc @ dl
                C2 = D2c[np.ix_(ix, iy)] - 2.0 * pz[ix][:, None] + 2.0 * pz[iy][None, :] + dl @ dl
                np.maximum(C2, 0.0, out=C2)
                n, m = len(ix), len(iy)
                if need_ed:
                    sxx, syy, _, _, _ = (a[b] for a in wd)
                    ed_c[b] = 2.0 * np.sqrt(C2).mean() - sxx / (n * (n - 1)) - syy / (m * (m - 1))
                if need_mmd:
                    sxx, syy, _, _, _ = (a[b] for a in wk)
                    mmd_c[b] = (sxx / (n * (n - 1)) + syy / (m * (m - 1))
                                - 2.0 * np.exp(-C2 / (2 * bw_centred ** 2)).mean())
            if "forstner" in keys:
                fm[b] = forstner_distance(lw_cov(Zc[ix]), lw_cov(Zc[iy]))
        for k, arr in (("ed_centred", ed_c), ("mmd2_centred", mmd_c), ("forstner", fm)):
            if k in keys:
                obs[k] = float(arr[0]); reps[k] = arr[1:]

    if "ed_centred_scaled" in keys:
        Zs = np.vstack([center_scale(Xt), center_scale(Yt)])
        cs = np.empty(B + 1)
        for b in range(B + 1):
            col = U0[:, 0] if b == 0 else U[:, b - 1]
            ix, iy = np.flatnonzero(col), np.flatnonzero(~col)
            P = np.vstack([center_scale(Zs[ix]), center_scale(Zs[iy])])
            cs[b] = _energy_from_D(np.sqrt(_sq_dists(P)), len(ix))
        obs["ed_centred_scaled"] = float(cs[0]); reps["ed_centred_scaled"] = cs[1:]

    p, ge = {}, {}
    for k in keys:
        o = obs[k]
        if not np.isfinite(o):
            p[k], ge[k] = None, 0
            continue
        r = reps[k]
        ge[k] = int(np.sum(r[np.isfinite(r)] >= o - 1e-10 * max(abs(o), 1.0)))
        p[k] = (1 + ge[k]) / (B + 1)
    return {"observed": obs, "p": p, "n_exceed": ge, "B": B, "seed": int(seed),
            "thin": thin, "block": block,
            "residual": {k: next(f for f, ks in ShapeLocationPanel.FAMILIES.items() if k in ks)
                         for k in keys},
            "n_x_thin": int(nx), "n_y_thin": int(N - nx),
            "blocks_x": int(nbx), "blocks_y": int(len(by)),
            "log10_n_assignments": _log10_comb(len(blocks), nbx),
            "statistic_notes": {
                "hotelling_T2": "replicates and observed use the fixed Ledoit-Wolf metric of "
                                "the pooled thinned sample"}}
