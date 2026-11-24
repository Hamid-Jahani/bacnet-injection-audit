"""Shared statistics for the evaluation (all functions are pure numpy/scipy).

AUC inference
  auc                     ROC-AUC (Mann-Whitney, ties count 1/2)
  delong_var / delong_ci  DeLong variance and CI for one AUC (Sun & Xu fast algorithm)
  paired_delong           DeLong test for two correlated AUCs on the same windows
  block_bootstrap_auc     moving-block bootstrap over windows (autocorrelation-aware)
  hierarchical_bootstrap  resample seeds, then window blocks within each seed

Across seeds
  seed_tci                mean and t-interval over seed-level values
Proportions and multiplicity
  jeffreys_ci, clopper_pearson_ci, holm
Rankings
  kendall_tau
"""
from __future__ import annotations

import numpy as np
from scipy import stats as st


def auc(y: np.ndarray, s: np.ndarray) -> float:
    y = np.asarray(y).astype(bool); s = np.asarray(s, float)
    pos, neg = s[y], s[~y]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    r = st.rankdata(np.concatenate([pos, neg]))
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def _midrank_components(pos: np.ndarray, neg: np.ndarray):
    m, n = len(pos), len(neg)
    tx = st.rankdata(pos); ty = st.rankdata(neg)
    tz = st.rankdata(np.concatenate([pos, neg]))
    a = (tz[:m].sum() - m * (m + 1) / 2) / (m * n)
    v10 = (tz[:m] - tx) / n          # structural components of positives
    v01 = 1.0 - (tz[m:] - ty) / m    # structural components of negatives
    return a, v10, v01


def delong_var(y, s) -> tuple[float, float]:
    y = np.asarray(y).astype(bool); s = np.asarray(s, float)
    a, v10, v01 = _midrank_components(s[y], s[~y])
    var = np.var(v10, ddof=1) / len(v10) + np.var(v01, ddof=1) / len(v01)
    return float(a), float(var)


def delong_ci(y, s, level: float = 0.95) -> tuple[float, float, float]:
    a, var = delong_var(y, s)
    z = st.norm.ppf(0.5 + level / 2)
    se = np.sqrt(max(var, 0.0))
    return a, max(0.0, a - z * se), min(1.0, a + z * se)


def paired_delong(y, s1, s2) -> dict:
    """Two detectors scored on the SAME windows. Returns AUCs, difference, its SE and
    the two-sided p-value."""
    y = np.asarray(y).astype(bool)
    s1 = np.asarray(s1, float); s2 = np.asarray(s2, float)
    a1, v10a, v01a = _midrank_components(s1[y], s1[~y])
    a2, v10b, v01b = _midrank_components(s2[y], s2[~y])
    S10 = np.cov(np.vstack([v10a, v10b]))
    S01 = np.cov(np.vstack([v01a, v01b]))
    S = S10 / len(v10a) + S01 / len(v01a)
    var = S[0, 0] + S[1, 1] - 2 * S[0, 1]
    d = a1 - a2
    se = float(np.sqrt(max(var, 1e-300)))
    p = float(2 * st.norm.sf(abs(d) / se)) if var > 0 else (1.0 if d == 0 else 0.0)
    return {"auc1": float(a1), "auc2": float(a2), "diff": float(d), "se": se, "p": p}


def _block_indices(n: int, block: int, rng: np.random.Generator) -> np.ndarray:
    block = max(1, min(block, n))
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=n_blocks)
    idx = (starts[:, None] + np.arange(block)[None, :]).ravel()[:n]
    return idx


def block_bootstrap_auc(y, s, block: int = 16, B: int = 2000, seed: int = 0,
                        level: float = 0.95) -> tuple[float, float, float]:
    """Moving-block bootstrap of the AUC. Positives and negatives are resampled in
    blocks separately (each in its own time order), preserving within-class
    autocorrelation."""
    y = np.asarray(y).astype(bool); s = np.asarray(s, float)
    pos, neg = s[y], s[~y]
    rng = np.random.default_rng(seed)
    vals = np.empty(B)
    for b in range(B):
        p = pos[_block_indices(len(pos), block, rng)]
        q = neg[_block_indices(len(neg), block, rng)]
        vals[b] = auc(np.r_[np.ones(len(p)), np.zeros(len(q))], np.r_[p, q])
    lo, hi = np.nanpercentile(vals, [50 * (1 - level), 50 * (1 + level)])
    return auc(y, s), float(lo), float(hi)


def hierarchical_bootstrap(per_seed: list[tuple[np.ndarray, np.ndarray]], block: int = 16,
                           B: int = 2000, seed: int = 0, level: float = 0.95,
                           stat=None) -> tuple[float, float, float]:
    """per_seed: list of (y, score) arrays, one per training seed. Resamples seeds with
    replacement, then window blocks within each chosen seed; the statistic (default:
    mean AUC over the resampled seeds) captures both training and test-set variance."""
    rng = np.random.default_rng(seed)
    k = len(per_seed)
    point = float(np.mean([auc(y, s) for y, s in per_seed]))
    vals = np.empty(B)
    for b in range(B):
        picks = rng.integers(0, k, size=k)
        aucs = []
        for i in picks:
            y, s = per_seed[i]
            y = np.asarray(y).astype(bool); s = np.asarray(s, float)
            p, q = s[y], s[~y]
            p = p[_block_indices(len(p), block, rng)]; q = q[_block_indices(len(q), block, rng)]
            aucs.append(auc(np.r_[np.ones(len(p)), np.zeros(len(q))], np.r_[p, q]))
        vals[b] = np.mean(aucs) if stat is None else stat(aucs)
    lo, hi = np.nanpercentile(vals, [50 * (1 - level), 50 * (1 + level)])
    return point, float(lo), float(hi)


def hierarchical_bootstrap_diff(per_seed_a, per_seed_b, paired: bool = True, block: int = 16,
                                B: int = 2000, seed: int = 0, level: float = 0.95):
    """Difference of mean AUCs between two conditions (a - b). With paired=True the same
    seed index and the same window blocks are drawn for both conditions (they must be
    scored on the same windows)."""
    rng = np.random.default_rng(seed)
    k = len(per_seed_a)
    point = float(np.mean([auc(*x) for x in per_seed_a]) - np.mean([auc(*x) for x in per_seed_b]))
    vals = np.empty(B)
    for b in range(B):
        picks = rng.integers(0, k, size=k)
        da, db = [], []
        for i in picks:
            ya, sa = map(np.asarray, per_seed_a[i]); yb, sb = map(np.asarray, per_seed_b[i])
            ya = ya.astype(bool); yb = yb.astype(bool)
            if paired:
                ip = _block_indices(int(ya.sum()), block, rng); iq = _block_indices(int((~ya).sum()), block, rng)
                pa, qa = sa[ya][ip], sa[~ya][iq]; pb, qb = sb[yb][ip], sb[~yb][iq]
            else:
                pa = sa[ya][_block_indices(int(ya.sum()), block, rng)]
                qa = sa[~ya][_block_indices(int((~ya).sum()), block, rng)]
                pb = sb[yb][_block_indices(int(yb.sum()), block, rng)]
                qb = sb[~yb][_block_indices(int((~yb).sum()), block, rng)]
            da.append(auc(np.r_[np.ones(len(pa)), np.zeros(len(qa))], np.r_[pa, qa]))
            db.append(auc(np.r_[np.ones(len(pb)), np.zeros(len(qb))], np.r_[pb, qb]))
        vals[b] = np.mean(da) - np.mean(db)
    lo, hi = np.nanpercentile(vals, [50 * (1 - level), 50 * (1 + level)])
    return point, float(lo), float(hi)


def seed_tci(values, level: float = 0.95) -> tuple[float, float, float]:
    v = np.asarray(values, float)
    m = float(v.mean())
    if len(v) < 2 or np.allclose(v, v[0]):
        return m, m, m
    h = st.t.ppf(0.5 + level / 2, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return m, float(m - h), float(m + h)


def jeffreys_ci(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    a = (1 - level) / 2
    lo = 0.0 if k == 0 else st.beta.ppf(a, k + 0.5, n - k + 0.5)
    hi = 1.0 if k == n else st.beta.ppf(1 - a, k + 0.5, n - k + 0.5)
    return float(lo), float(hi)


def clopper_pearson_ci(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    a = (1 - level) / 2
    lo = 0.0 if k == 0 else st.beta.ppf(a, k, n - k + 1)
    hi = 1.0 if k == n else st.beta.ppf(1 - a, k + 1, n - k)
    return float(lo), float(hi)


def holm(pvals) -> np.ndarray:
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, (m - r) * p[i])
        adj[i] = min(1.0, run)
    return adj


def kendall_tau(a, b) -> float:
    return float(st.kendalltau(a, b).statistic)
