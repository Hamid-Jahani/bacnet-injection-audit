"""Phase 10b: statistics for the split-leakage experiment (R1.4). No training.

Reads results/phase10_protocol_leakage.json and its per-window score log and asks, per
detector x attack x severity x leaky protocol, whether the leaky protocol reports a
higher AUC than the honest one on this data.

  paired seed differences   delta_i = AUC_leaky(seed i) - AUC_honest(seed i). The same
                            seed fixes the injection draw and the initialisation in both
                            protocols, so the difference is paired. Mean, 95% t-CI,
                            sign count k/n (exact sign-test p) and the paired t-test p.
  hierarchical bootstrap    resample seeds and moving blocks of windows. All seeds score
                            the SAME honest test windows, so seeds and windows are crossed:
                            one window-block draw per replicate is shared by every
                            resampled seed (--window-resampling crossed, default); the
                            nested per-seed draws of src/eval/stats.
                            hierarchical_bootstrap_diff would shrink the test-window
                            variance by the number of seeds (kept as --window-resampling
                            nested for sensitivity, reproduced draw-for-draw). Paired
                            (same window blocks in both conditions) for the protocols that
                            score the honest windows (global_scaler, cross_block_seq,
                            random_split_pinned); for random_split and leaky_both, whose
                            test windows differ by seed, the leaky side is drawn per seed.
                            PRIMARY test: it carries both training/injection (seed) and
                            test-window variance.
  paired DeLong per seed    for the protocols that score the honest windows.
  Holm                      over the pre-stated family per protocol: 5 detectors x
                            3 attacks x s in {0.1, 0.2, 0.5} (45 tests), applied to the
                            bootstrap p (primary) and to the paired-t p (secondary).
  ranking change            Kendall tau between honest and leaky detector rankings by
                            AUC (seed means) at each severity, bootstrap CI over seeds;
                            fraction of seeds whose top detector (set, ties kept) changes.
  decomposition             random_split - honest = (pinned - honest) [leakage on the
                            honest windows] + (random_split - pinned) [test population].
  phase-8 note              why phase-10 honest differs from phase 8: deterministic
                            detectors (PCA, OCSVM) must agree exactly; stochastic ones
                            are refit per seed here.

Outputs: results/phase10b_leakage_stats.json, results/phase10_per_seed.csv

Run: python -m experiments.phase10b_leakage_stats [--boot 5000]
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import polars as pl
from scipy import stats as st

from src.config import load_config
from src.eval.scores import load_scores
from src.eval.stats import (_block_indices, auc, hierarchical_bootstrap_diff, holm,
                            kendall_tau, paired_delong, seed_tci)
from src.provenance import provenance

PHASE = "phase10_protocol_leakage"
FAMILY_SEVERITIES = [0.1, 0.2, 0.5]
DETERMINISTIC = ["PCA", "OCSVM"]
STOCHASTIC = ["IsolationForest", "DenseAE", "TCN-AE"]
DEFAULT_PAIRED = ["global_scaler", "cross_block_seq", "random_split_pinned"]


def skey(s: float) -> str:
    return f"{float(s):g}"


def _r(x, nd: int = 6):
    if x is None:
        return None
    x = float(x)
    return None if np.isnan(x) else round(x, nd)


# ------------------------------------------------------------- hierarchical bootstrap
WINDOW_RESAMPLING = {
    "crossed": "every seed scores the SAME test windows (honest and the protocols pinned "
               "to its windows), so seeds and windows are crossed factors: per replicate, "
               "seeds are resampled with replacement and ONE moving-block draw of the "
               "positive and one of the negative windows is shared by every resampled seed "
               "(and by both protocols when they score the same windows). A condition whose "
               "test windows differ by seed (random_split, leaky_both) gets independent "
               "draws per resampled seed. Resampling the shared windows independently per "
               "seed (the nested design of src.eval.stats.hierarchical_bootstrap_diff) "
               "would divide the test-window variance by the number of seeds.",
    "nested": "src.eval.stats.hierarchical_bootstrap_diff reproduced draw-for-draw: "
              "independent window-block draws within each resampled seed (anti-conservative "
              "when the seeds share their test windows; sensitivity analysis only)",
}


class HierBoot:
    """Hierarchical (seeds x window blocks) bootstrap of a difference of mean AUCs.

    Each resampled AUC is computed from multiplicity counts, (c_pos' M c_neg) / (m n)
    with M_ij = 1[p_i > q_j] + 0.5 1[p_i = q_j], and the bootstrap distribution is kept
    (for a p-value). Window resampling (see WINDOW_RESAMPLING):
      crossed  a condition whose windows are identical at every seed (`common`) gets one
               block draw per replicate shared by all resampled seeds (and by the other
               condition when paired); otherwise per-seed draws. Verified at run time
               against the loop implementation `reference_hier_diff`.
      nested   per-seed draws for every condition; consumes the random stream exactly
               as src.eval.stats.hierarchical_bootstrap_diff (verified at run time).
    Resample index sets depend only on the class sizes and the design, so they are
    cached and shared across detectors, severities and protocols with the same layout."""

    def __init__(self, B: int, block: int, seed: int, mode: str = "crossed") -> None:
        if mode not in WINDOW_RESAMPLING:
            raise ValueError(f"window resampling must be one of {list(WINDOW_RESAMPLING)}")
        self.B, self.block, self.seed, self.mode = B, block, seed, mode
        self._cache: dict = {}

    def _counts(self, rows: list, size: int) -> np.ndarray:
        if not rows:
            return np.zeros((0, size))
        idx = np.stack(rows)
        R = len(rows)
        flat = (np.arange(R)[:, None] * size + idx).ravel()
        return np.bincount(flat, minlength=R * size).reshape(R, size).astype(float)

    def _draws(self, paired: bool, ca: bool, cb: bool, ma, na, mb, nb):
        """ca / cb: condition a / b resampled crossed (one draw per replicate)."""
        key = (paired, ca, cb, ma, na, mb, nb)
        if key in self._cache:
            return self._cache[key]
        rng = np.random.default_rng(self.seed)
        blk = lambda n: _block_indices(n, self.block, rng)
        k = len(ma)
        mult = np.zeros((self.B, k))
        XA, XB = ([], []), ([], [])                       # crossed: one draw per replicate
        A = [([], [], []) for _ in range(k)]              # nested: one draw per pick
        Bc = A if paired else [([], [], []) for _ in range(k)]
        for b in range(self.B):
            picks = rng.integers(0, k, size=k)
            mult[b] = np.bincount(picks, minlength=k)
            if ca:
                XA[0].append(blk(ma[0])); XA[1].append(blk(na[0]))
            if cb and not paired:
                XB[0].append(blk(mb[0])); XB[1].append(blk(nb[0]))
            for i in picks:
                if paired:
                    if not ca:
                        ip, iq = blk(ma[i]), blk(na[i])
                        A[i][0].append(b); A[i][1].append(ip); A[i][2].append(iq)
                    continue
                if not ca:
                    ipa, iqa = blk(ma[i]), blk(na[i])
                    A[i][0].append(b); A[i][1].append(ipa); A[i][2].append(iqa)
                if not cb:
                    ipb, iqb = blk(mb[i]), blk(nb[i])
                    Bc[i][0].append(b); Bc[i][1].append(ipb); Bc[i][2].append(iqb)
        pack = lambda L, m, n: ("nested", [(np.array(L[i][0], int), self._counts(L[i][1], m[i]),
                                            self._counts(L[i][2], n[i])) for i in range(k)])
        cross = lambda X, m, n: ("crossed", (mult, self._counts(X[0], m[0]),
                                             self._counts(X[1], n[0])))
        da = cross(XA, ma, na) if ca else pack(A, ma, na)
        if paired:
            db = da
        else:
            db = cross(XB, mb, nb) if cb else pack(Bc, mb, nb)
        self._cache[key] = (da, db)
        return da, db

    def _totals(self, cond, draws) -> np.ndarray:
        kind, D = draws
        tot = np.zeros(self.B)
        if kind == "crossed":
            mult, CP, CQ = D
            for i, (pos, neg) in enumerate(cond):
                M = (pos[:, None] > neg[None, :]) + 0.5 * (pos[:, None] == neg[None, :])
                tot += mult[:, i] * ((CP @ M) * CQ).sum(1) / (len(pos) * len(neg))
            return tot
        for (pos, neg), (bidx, CP, CQ) in zip(cond, D):
            if len(bidx) == 0:
                continue
            M = (pos[:, None] > neg[None, :]) + 0.5 * (pos[:, None] == neg[None, :])
            np.add.at(tot, bidx, ((CP @ M) * CQ).sum(1) / (len(pos) * len(neg)))
        return tot

    def design(self, paired: bool, common_a: bool, common_b: bool) -> tuple[bool, bool]:
        """Which conditions are resampled crossed under this mode."""
        if self.mode == "nested":
            return False, False
        if paired:
            c = common_a and common_b
            return c, c
        return common_a, common_b

    def diff(self, cond_a, cond_b, paired: bool, common_a: bool = False,
             common_b: bool = False, level: float = 0.95) -> dict:
        """cond_*: list over seeds of (pos_scores, neg_scores), each in window order.
        common_*: the condition scores the same windows at every seed."""
        k = len(cond_a)
        ma = tuple(len(p) for p, _ in cond_a); na = tuple(len(q) for _, q in cond_a)
        mb = tuple(len(p) for p, _ in cond_b); nb = tuple(len(q) for _, q in cond_b)
        if paired and (ma != mb or na != nb):
            raise ValueError("paired bootstrap needs identical window sets")
        ca, cb = self.design(paired, common_a, common_b)
        if (ca and len(set(ma)) * len(set(na)) != 1) or (cb and len(set(mb)) * len(set(nb)) != 1):
            raise ValueError("crossed resampling needs the same windows at every seed")
        da, db = self._draws(paired, ca, cb, ma, na, mb, nb)
        vals = (self._totals(cond_a, da) - self._totals(cond_b, db)) / k
        point = float(np.mean([_auc_pn(p, q) for p, q in cond_a])
                      - np.mean([_auc_pn(p, q) for p, q in cond_b]))
        lo, hi = np.nanpercentile(vals, [50 * (1 - level), 50 * (1 + level)])
        n_le, n_ge = int(np.sum(vals <= 0)), int(np.sum(vals >= 0))
        p = min(1.0, 2 * min((1 + n_le) / (self.B + 1), (1 + n_ge) / (self.B + 1)))
        return {"point": point, "lo": float(lo), "hi": float(hi), "p": float(p),
                "frac_le0": n_le / self.B, "frac_ge0": n_ge / self.B,
                "crossed": [bool(ca), bool(cb)]}


def reference_hier_diff(cond_a, cond_b, paired: bool, ca: bool, cb: bool, block: int,
                        B: int, seed: int, level: float = 0.95):
    """Plain-loop reference of HierBoot.diff (same random stream), written in the style of
    src.eval.stats.hierarchical_bootstrap_diff; with ca = cb = False it IS that function.
    Used only to verify the vectorised engine at run time."""
    rng = np.random.default_rng(seed)
    k = len(cond_a)
    point = float(np.mean([_auc_pn(*x) for x in cond_a]) - np.mean([_auc_pn(*x) for x in cond_b]))
    vals = np.empty(B)
    for b in range(B):
        picks = rng.integers(0, k, size=k)
        if ca:
            ipa_c = _block_indices(len(cond_a[0][0]), block, rng)
            iqa_c = _block_indices(len(cond_a[0][1]), block, rng)
        if cb and not paired:
            ipb_c = _block_indices(len(cond_b[0][0]), block, rng)
            iqb_c = _block_indices(len(cond_b[0][1]), block, rng)
        da, db = [], []
        for i in picks:
            (pa, qa), (pb, qb) = cond_a[i], cond_b[i]
            if paired:
                if ca:
                    ip, iq = ipa_c, iqa_c
                else:
                    ip = _block_indices(len(pa), block, rng); iq = _block_indices(len(qa), block, rng)
                da.append(_auc_pn(pa[ip], qa[iq])); db.append(_auc_pn(pb[ip], qb[iq]))
                continue
            if ca:
                ipa, iqa = ipa_c, iqa_c
            else:
                ipa = _block_indices(len(pa), block, rng); iqa = _block_indices(len(qa), block, rng)
            if cb:
                ipb, iqb = ipb_c, iqb_c
            else:
                ipb = _block_indices(len(pb), block, rng); iqb = _block_indices(len(qb), block, rng)
            da.append(_auc_pn(pa[ipa], qa[iqa])); db.append(_auc_pn(pb[ipb], qb[iqb]))
        vals[b] = np.mean(da) - np.mean(db)
    lo, hi = np.nanpercentile(vals, [50 * (1 - level), 50 * (1 + level)])
    return point, float(lo), float(hi)


def _auc_pn(pos, neg) -> float:
    return auc(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg])


def _yz(pos, neg):
    return np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg]


# ---------------------------------------------------------------------- seed statistics
def seed_stats(delta: np.ndarray, tol: float = 1e-12) -> dict:
    m, lo, hi = seed_tci(delta)
    k_pos = int(np.sum(delta > tol)); k_neg = int(np.sum(delta < -tol))
    k_zero = int(len(delta) - k_pos - k_neg)
    n_nz = k_pos + k_neg
    p_sign = float(st.binomtest(k_pos, n_nz, 0.5).pvalue) if n_nz else 1.0
    degenerate = None
    if np.allclose(delta, delta[0], rtol=0, atol=tol):
        # zero seed variance: identical across seeds (e.g. a deterministic detector under
        # the deterministic modifying injection). All zero -> p = 1; a constant nonzero
        # difference has no seed-level test (the window-level bootstrap still applies).
        if abs(delta[0]) <= tol:
            p_t, degenerate = 1.0, "all_zero"
        else:
            p_t, degenerate = None, "constant_nonzero"
    else:
        p_t = float(st.ttest_1samp(delta, 0.0).pvalue)
    return {"mean": m, "sd": float(np.std(delta, ddof=1)) if len(delta) > 1 else 0.0,
            "ci95_t": [lo, hi], "k_pos": k_pos, "k_neg": k_neg, "k_zero": k_zero,
            "n": int(len(delta)), "p_sign": p_sign, "p_t": p_t,
            "zero_seed_variance": degenerate}


def top_set(v: np.ndarray, tol: float = 1e-12) -> frozenset:
    return frozenset(np.flatnonzero(v >= np.max(v) - tol).tolist())


def safe_tau(a, b) -> float:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t = kendall_tau(a, b)
    return float(t)


def tau_b_rows(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Kendall tau-b between matching rows of X and Y (B x D), vectorised; NaN when
    either row is constant. Equals scipy.stats.kendalltau (variant b) row by row
    (checked against src.eval.stats.kendall_tau at run time)."""
    i, j = np.triu_indices(X.shape[1], 1)
    sx, sy = np.sign(X[:, i] - X[:, j]), np.sign(Y[:, i] - Y[:, j])
    P = len(i)
    den = np.sqrt((P - (sx == 0).sum(1)) * (P - (sy == 0).sum(1)).astype(float))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, (sx * sy).sum(1) / np.where(den > 0, den, 1), np.nan)


# ----------------------------------------------------------------------- phase-8 note
def _phase8_sources(res_dir: Path, dets: list[str]):
    """Yield (label, level, {(attack, severity, seed|None, detector): auc}, seeds, meta)
    for each phase-8 output found: the score log if present (exact per-seed AUCs, one
    source per protocol value), else per-seed arrays in the JSON, else seed means."""
    found_log = False
    for sp in sorted((res_dir / "scores").glob("phase8*.parquet")):
        try:
            S = pl.read_parquet(sp)
            protos = sorted(S["protocol"].unique().to_list())
            for pv in protos:
                vals = {}
                for key, g in S.filter(pl.col("protocol") == pv).partition_by(
                        ["attack", "severity", "seed", "detector"], as_dict=True).items():
                    a, s, sd, d = key
                    v = auc(g["y"].to_numpy(), g["score"].to_numpy())
                    if s is not None and not np.isnan(v):     # cells with both classes only
                        vals[(a, float(s), int(sd), d)] = v
                if vals:
                    found_log = True
                    seeds = sorted({k[2] for k in vals})
                    meta = {"retrain": pv == "retrain"} if pv in ("retrain", "fixed_model") else {}
                    yield (f"scores/{sp.name}" + (f"[protocol={pv}]" if pv else ""),
                           "per_seed", vals, seeds, meta)
        except Exception as e:                                # unknown layout -> JSON
            print(f"phase-8 score log {sp.name} not usable ({e}); falling back to JSON")
    if found_log:
        return
    for jp in sorted(res_dir.glob("phase8_doseresponse*.json")):
        d8 = json.load(open(jp))
        grid, seeds8 = d8.get("grid", []), d8.get("seeds", [])
        meta = {k: d8[k] for k in ("retrain",) if k in d8}
        vals, level = {}, "seed_mean"
        for a, blk in d8.get("attacks", {}).items():
            # phase 8 stores auc_per_seed[detector] as [seed][grid]
            per_seed = blk.get("auc_per_seed")
            if isinstance(per_seed, dict) and all(
                    len(v) == len(seeds8) and all(len(r) == len(grid) for r in v)
                    for v in per_seed.values()):
                level = "per_seed"
                for d, rows in per_seed.items():
                    for sj, row in enumerate(rows):
                        for gi, val in enumerate(row):
                            if val is not None:
                                vals[(a, float(grid[gi]), int(seeds8[sj]), d)] = float(val)
            else:
                for d, row in blk.get("auc_by_severity", {}).items():
                    for gi, val in enumerate(row):
                        if val is not None:
                            vals[(a, float(grid[gi]), None, d)] = float(val)
        if level == "per_seed":
            meta["tolerance"] = 5e-7 + 1e-9       # JSON per-seed AUCs are rounded to 6 dp
        yield jp.name, level, vals, list(seeds8), meta


def phase8_note(res_dir: Path, J: dict, cfg_seed: int) -> dict:
    dets, sev, seeds10 = J["detectors"], J["severities"], J["seeds"]
    hon = J["per_seed"]["honest"]
    out = {"sources": []}
    split_note = None
    mp = res_dir / "model" / "split.json"
    if mp.exists():
        sj = json.load(open(mp))
        hs = J["split"]["honest"]
        same = (len(sj["train"]), len(sj["calib"]), len(sj["test"])) == (
            hs["n_train"][0], hs["n_calib"][0], hs["n_test"][0])
        split_note = {"model_split_sizes": [len(sj["train"]), len(sj["calib"]), len(sj["test"])],
                      "phase10_honest_split_sizes": [hs["n_train"][0], hs["n_calib"][0],
                                                     hs["n_test"][0]],
                      "sizes_equal": bool(same)}
        out["split_check"] = split_note
    for label, level, vals, seeds8, meta in _phase8_sources(res_dir, dets):
        common_sev = [s for s in sev if any(abs(s - k[1]) < 1e-12 for k in vals)]
        if level == "per_seed":
            cmp_seeds = [s for s in seeds8 if s in seeds10]
            tol = meta.get("tolerance", 1e-9)
        else:
            if not set(seeds8) <= set(seeds10):
                out["sources"].append({"file": label, "level": level, "comparable": False,
                                       "reason": f"phase-8 seeds {seeds8} not a subset of "
                                                 f"phase-10 seeds {seeds10}"})
                continue
            cmp_seeds = list(seeds8)
            tol = 5e-5 + 1e-9            # phase 8 stores seed means rounded to 4 dp
        jidx = [seeds10.index(s) for s in cmp_seeds]
        per_det = {}
        at_cfg_seed = {}
        for d in dets:
            diffs, diffs_cfg = [], []
            for a in J["attacks"]:
                for s in common_sev:
                    si = sev.index(s)
                    row = hon[a][d][si]
                    if level == "per_seed":
                        for sd, j in zip(cmp_seeds, jidx):
                            v8 = vals.get((a, s, sd, d))
                            if v8 is None or row[j] is None:
                                continue
                            diffs.append(row[j] - v8)
                            if sd == cfg_seed:
                                diffs_cfg.append(row[j] - v8)
                    else:
                        v8 = vals.get((a, s, None, d))
                        r = [row[j] for j in jidx]
                        if v8 is None or any(x is None for x in r):
                            continue
                        diffs.append(float(np.mean(r)) - v8)
            if diffs:
                dd = np.abs(diffs)
                per_det[d] = {"n_cells": len(diffs), "max_abs_diff": float(dd.max()),
                              "mean_signed_diff": float(np.mean(diffs)),
                              "agree": bool(dd.max() <= tol)}
            if diffs_cfg:
                at_cfg_seed[d] = {"max_abs_diff": float(np.max(np.abs(diffs_cfg))),
                                  "agree": bool(np.max(np.abs(diffs_cfg)) <= tol)}
        out["sources"].append({"file": label, "level": level, "comparable": True,
                               "seeds_compared": cmp_seeds, "severities_compared": common_sev,
                               "tolerance": tol, "per_detector": per_det,
                               "at_cfg_seed": at_cfg_seed or None, **meta})
    out["note"] = _note_text(out, cfg_seed)
    return out


def _note_text(info: dict, cfg_seed: int) -> str:
    srcs = [s for s in info["sources"] if s.get("comparable")]
    if not srcs:
        why = "; ".join(s.get("reason", "") for s in info["sources"]) or \
            "no phase-8 output (JSON or score log) found in the results directory"
        return f"Phase-8 comparison not computed: {why}."
    parts = []
    for s in srcs:
        pdx = s["per_detector"]
        fmt = lambda ds: ", ".join(f"{d} {pdx[d]['max_abs_diff']:.4f}" for d in ds if d in pdx)
        det = [d for d in DETERMINISTIC if d in pdx]
        sto = [d for d in STOCHASTIC if d in pdx]
        head = (f"{s['file']} ({s['level'].replace('_', '-')} values, seeds {s['seeds_compared']}, "
                f"severities {s['severities_compared']}, all attacks): ")
        if det and all(pdx[d]["agree"] for d in det):
            t = (f"{' and '.join(det)} -- deterministic given the training windows -- agree "
                 f"with phase-10 honest (max |diff|: {fmt(det)}; tolerance {s['tolerance']:.0e}"
                 f"{', phase-8 rounding' if s['level'] == 'seed_mean' else ''}), so both runs "
                 f"use the same split, train-only scaler, scored windows and seeded injection "
                 f"draws. ")
        else:
            t = (f"{' and '.join(det)} DISAGREE with phase-10 honest (max |diff|: {fmt(det)}): "
                 f"the split, scaler, scored windows or injection draws differ between the "
                 f"runs, so the remaining differences cannot be attributed to refitting. ")
        dif = [d for d in sto if not pdx[d]["agree"]]
        same = [d for d in sto if pdx[d]["agree"]]
        if dif:
            t += (f"{', '.join(dif)} differ (max |diff|: {fmt(dif)}; mean signed diff "
                  + ", ".join(f"{d} {pdx[d]['mean_signed_diff']:+.4f}" for d in dif)
                  + ") because phase 10 refits them for every seed (IsolationForest "
                  "random_state, DenseAE initialisation and the TCN-AE trained from scratch "
                  "all follow the seed), whereas phase 8 fits each once (seed "
                  f"{cfg_seed}; its TCN-AE is the published model) and lets the seed vary only "
                  "the injection draw. Phase-10 honest therefore carries training variance that "
                  "phase 8 does not. ")
        if same:
            t += (f"{', '.join(same)} also agree (max |diff|: {fmt(same)})"
                  f"{' -- this phase-8 run refits per seed' if s.get('retrain') else ''}. ")
        cs = s.get("at_cfg_seed")
        if cs and not s.get("retrain"):
            ag = [d for d in cs if cs[d]["agree"]]
            dg = [d for d in cs if not cs[d]["agree"]]
            t += (f"At seed {cfg_seed} (the seed of phase 8's single fit): agree "
                  f"{', '.join(ag) or 'none'}; differ {', '.join(dg) or 'none'}"
                  + (" (the TCN-AE retrained with this seed does not reproduce the published "
                     "model bit-for-bit)" if "TCN-AE" in dg else "") + ". ")
        parts.append(head + t.strip())
    sc = info.get("split_check")
    if sc:
        parts.append(f"Honest split sizes {sc['phase10_honest_split_sizes']} "
                     f"{'equal' if sc['sizes_equal'] else 'DIFFER from'} the published model's "
                     f"split {sc['model_split_sizes']}.")
    return " ".join(parts)


# ------------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default=None)
    ap.add_argument("--seeds", type=int, nargs="*", default=None,
                    help="default: cfg['seeds'] (restricted to the seeds phase 10 ran)")
    ap.add_argument("--boot", type=int, default=5000, help="hierarchical bootstrap draws")
    ap.add_argument("--rank-boot", type=int, default=2000, help="seed bootstrap for tau")
    ap.add_argument("--boot-seed", type=int, default=0)
    ap.add_argument("--block", type=int, default=None, help="window block (default seq_len)")
    ap.add_argument("--window-resampling", choices=list(WINDOW_RESAMPLING), default="crossed",
                    help="crossed (default): one window-block draw per replicate shared by "
                         "all seeds that score the same windows; nested: per-seed draws "
                         "(src.eval.stats design; sensitivity only)")
    ap.add_argument("--family-severities", type=float, nargs="*", default=FAMILY_SEVERITIES)
    ap.add_argument("--alpha", type=float, default=0.05)
    args = ap.parse_args()

    cfg = load_config(args.config) if args.config else load_config()
    res_dir = Path(cfg["paths"]["results_dir"])
    J = json.load(open(res_dir / f"{PHASE}.json"))
    S = load_scores(res_dir, PHASE)
    block = args.block or int(cfg["model"]["seq_len"])
    want = args.seeds if args.seeds else list(cfg["seeds"])
    seeds = [s for s in want if s in J["seeds"]]
    missing = [s for s in want if s not in J["seeds"]]
    if len(seeds) < 2:
        raise SystemExit(f"need >= 2 seeds present in phase 10 (have {J['seeds']})")
    if missing:
        print(f"WARNING: seeds {missing} not in phase-10 output; using {seeds}")
    jidx = [J["seeds"].index(s) for s in seeds]
    sev, dets, attacks = J["severities"], J["detectors"], J["attacks"]
    protocols = J["protocols"]
    leaky = [p for p in protocols if p != "honest"]
    paired_set = set(J.get("same_windows_as_honest", DEFAULT_PAIRED))
    fam_sev = [s for s in args.family_severities if any(abs(s - v) < 1e-12 for v in sev)]
    PS = J["per_seed"]

    # ---- per-window scores, one entry per cell, sorted by (y, window) -------------
    S = S.filter(pl.col("seed").is_in(seeds)).sort(
        ["protocol", "attack", "severity", "seed", "detector", "y", "window_idx"])
    cells = {}
    for key, g in S.partition_by(["protocol", "attack", "severity", "seed", "detector"],
                                 as_dict=True, maintain_order=True).items():
        y = g["y"].to_numpy().astype(bool)
        w = g["window_idx"].to_numpy(); s = g["score"].to_numpy()
        cells[(key[0], key[1], float(key[2]), int(key[3]), key[4])] = (
            s[y], s[~y], w[y], w[~y])

    # ---- score log must reproduce the JSON AUCs ------------------------------------
    worst = 0.0
    for (p, a, s, sd, d), (pos, neg, _, _) in cells.items():
        v = PS[p][a][d][sev.index(s)][J["seeds"].index(sd)]
        worst = max(worst, abs(_auc_pn(pos, neg) - v))
    assert worst < 1e-9, f"score log and JSON AUCs disagree (max {worst})"
    print(f"score log: {S.height} rows, {len(cells)} cells; max |AUC(log) - AUC(json)| "
          f"= {worst:.1e}")

    def same_windows_all_seeds(p, a, s, d) -> bool:
        """The condition scores the same positive and negative windows at every seed."""
        c0 = cells[(p, a, s, seeds[0], d)]
        return all(np.array_equal(cells[(p, a, s, sd, d)][2], c0[2])
                   and np.array_equal(cells[(p, a, s, sd, d)][3], c0[3]) for sd in seeds[1:])

    hb = HierBoot(args.boot, block, args.boot_seed, args.window_resampling)
    verified: set = set()

    def verify_engine(cond_a, cond_b, paired, common_a, common_b):
        """The vectorised engine must reproduce the loop implementations: the shared
        src.eval.stats.hierarchical_bootstrap_diff for nested draws, the local
        reference_hier_diff for every crossed layout (checked once per layout)."""
        ca, cb = hb.design(paired, common_a, common_b)
        kind = (paired, ca, cb)
        if kind in verified:
            return
        Bv = 300
        mine = HierBoot(Bv, block, args.boot_seed, args.window_resampling).diff(
            cond_a, cond_b, paired, common_a, common_b)
        got = (mine["point"], mine["lo"], mine["hi"])
        ref = reference_hier_diff(cond_a, cond_b, paired, ca, cb, block, Bv, args.boot_seed)
        assert np.allclose(got, ref, rtol=0, atol=1e-9), f"bootstrap mismatch {got} vs {ref}"
        if not (ca or cb):
            shared = hierarchical_bootstrap_diff([_yz(*c) for c in cond_a],
                                                 [_yz(*c) for c in cond_b], paired=paired,
                                                 block=block, B=Bv, seed=args.boot_seed)
            assert np.allclose(got, shared, rtol=0, atol=1e-9), \
                f"bootstrap mismatch {got} vs shared {shared}"
        verified.add(kind)
        print(f"hierarchical bootstrap ({'paired' if paired else 'unpaired'}, crossed "
              f"a={ca} b={cb}) reproduces the loop implementation"
              f"{' and src.eval.stats' if not (ca or cb) else ''}: {ref}")

    # ---- per-cell statistics -------------------------------------------------------
    stats: dict = {}
    for p in leaky:
        paired = p in paired_set
        stats[p] = {}
        for a in attacks:
            stats[p][a] = {}
            for si, s in enumerate(sev):
                stats[p][a][skey(s)] = {}
                for d in dets:
                    h = [PS["honest"][a][d][si][j] for j in jidx]
                    q = [PS[p][a][d][si][j] for j in jidx]
                    if any(v is None for v in h + q):
                        continue
                    h, q = np.array(h), np.array(q)
                    delta = q - h
                    cond_a = [cells[(p, a, s, sd, d)][:2] for sd in seeds]
                    cond_b = [cells[("honest", a, s, sd, d)][:2] for sd in seeds]
                    identical = None
                    if paired:
                        identical = True
                        for sd in seeds:
                            ca, cb = cells[(p, a, s, sd, d)], cells[("honest", a, s, sd, d)]
                            assert np.array_equal(ca[2], cb[2]) and np.array_equal(ca[3], cb[3]), \
                                f"{p} does not score the honest windows ({a}, {s}, {sd}, {d})"
                            identical &= bool(np.array_equal(ca[0], cb[0])
                                              and np.array_equal(ca[1], cb[1]))
                    common_a = same_windows_all_seeds(p, a, s, d)
                    common_b = same_windows_all_seeds("honest", a, s, d)
                    verify_engine(cond_a, cond_b, paired, common_a, common_b)
                    boot = hb.diff(cond_a, cond_b, paired, common_a, common_b)
                    rec = {
                        "honest": {"per_seed": h.tolist(), "mean_ci95": list(seed_tci(h))},
                        "leaky": {"per_seed": q.tolist(), "mean_ci95": list(seed_tci(q))},
                        "delta": {"per_seed": delta.tolist(), **seed_stats(delta)},
                        "hboot": {"paired": paired, "point": boot["point"],
                                  "ci95": [boot["lo"], boot["hi"]], "p": boot["p"],
                                  "windows_crossed": {"leaky": boot["crossed"][0],
                                                      "honest": boot["crossed"][1]}},
                        # scores identical to honest at every seed and window (the protocol
                        # does not touch this detector, e.g. cross_block_seq for the
                        # non-sequence detectors): structurally null, p = 1
                        "identical_to_honest": identical,
                        "n_per_class": {"honest": [int(len(cells[("honest", a, s, sd, d)][0]))
                                                   for sd in seeds],
                                        "leaky": [int(len(cells[(p, a, s, sd, d)][0]))
                                                  for sd in seeds]},
                        "in_family": any(abs(s - f) < 1e-12 for f in fam_sev),
                    }
                    if paired:
                        dl = []
                        for sd in seeds:
                            pa, na_, _, _ = cells[(p, a, s, sd, d)]
                            pb, nb_, _, _ = cells[("honest", a, s, sd, d)]
                            y = np.r_[np.ones(len(pa)), np.zeros(len(na_))]
                            r = paired_delong(y, np.r_[pa, na_], np.r_[pb, nb_])
                            dl.append({"seed": sd, "diff": r["diff"], "se": r["se"], "p": r["p"]})
                        rec["delong_per_seed"] = dl
                        rec["delong_summary"] = {
                            "n_sig_pos": sum(x["p"] < args.alpha and x["diff"] > 0 for x in dl),
                            "n_sig_neg": sum(x["p"] < args.alpha and x["diff"] < 0 for x in dl),
                            "n": len(dl), "median_p": float(np.median([x["p"] for x in dl]))}
                    stats[p][a][skey(s)][d] = rec

    # ---- Holm over the pre-stated family, per protocol -----------------------------
    summary: dict = {}
    for p in leaky:
        fam = [(a, skey(s), d) for a in attacks for s in fam_sev for d in dets
               if d in stats[p][a].get(skey(s), {})]
        pb = holm([stats[p][a][s][d]["hboot"]["p"] for a, s, d in fam]) if fam else []
        for (a, s, d), x in zip(fam, pb):
            stats[p][a][s][d]["p_boot_holm"] = float(x)
        # paired t: cells with zero seed variance and a nonzero difference have no t-test;
        # they are left out of the secondary family (counted in n_tests_t)
        fam_t = [c for c in fam if stats[p][c[0]][c[1]][c[2]]["delta"]["p_t"] is not None]
        pt = holm([stats[p][a][s][d]["delta"]["p_t"] for a, s, d in fam_t]) if fam_t else []
        for (a, s, d) in fam:
            stats[p][a][s][d]["p_t_holm"] = None
        for (a, s, d), y_ in zip(fam_t, pt):
            stats[p][a][s][d]["p_t_holm"] = float(y_)
        recs = [(a, s, d, stats[p][a][s][d]) for a, s, d in fam]
        dm = [r["delta"]["mean"] for *_, r in recs]
        imax = int(np.argmax(dm)) if dm else None
        imin = int(np.argmin(dm)) if dm else None
        by_sev = {}
        for s in sev:
            rs = [stats[p][a][skey(s)][d] for a in attacks for d in dets
                  if d in stats[p][a].get(skey(s), {})]
            if rs:
                by_sev[skey(s)] = {
                    "mean_delta": float(np.mean([r["delta"]["mean"] for r in rs])),
                    "max_delta": float(np.max([r["delta"]["mean"] for r in rs])),
                    "n_cells": len(rs),
                    "n_boot_ci_above0": sum(r["hboot"]["ci95"][0] > 0 for r in rs),
                    "n_boot_ci_below0": sum(r["hboot"]["ci95"][1] < 0 for r in rs),
                    "n_all_seeds_pos": sum(r["delta"]["k_pos"] == r["delta"]["n"] for r in rs)}
        summary[p] = {
            "paired_windows": p in paired_set,
            "family": {"severities": fam_sev, "n_tests": len(fam),
                       "n_identical_to_honest": sum(bool(r["identical_to_honest"])
                                                    for *_, r in recs),
                       "n_inflated_holm_boot": sum(r["p_boot_holm"] < args.alpha
                                                   and r["delta"]["mean"] > 0 for *_, r in recs),
                       "n_deflated_holm_boot": sum(r["p_boot_holm"] < args.alpha
                                                   and r["delta"]["mean"] < 0 for *_, r in recs),
                       "n_tests_t": len(fam_t),
                       "n_inflated_holm_t": sum(r["p_t_holm"] is not None and r["p_t_holm"] < args.alpha
                                                and r["delta"]["mean"] > 0 for *_, r in recs),
                       "n_deflated_holm_t": sum(r["p_t_holm"] is not None and r["p_t_holm"] < args.alpha
                                                and r["delta"]["mean"] < 0 for *_, r in recs),
                       "mean_delta": float(np.mean(dm)) if dm else None,
                       "max_delta": ({"value": dm[imax], "cell": list(recs[imax][:3])}
                                     if dm else None),
                       "min_delta": ({"value": dm[imin], "cell": list(recs[imin][:3])}
                                     if dm else None)},
            "by_severity": by_sev}

    # ---- ranking change ------------------------------------------------------------
    rng_rank = np.random.default_rng(args.boot_seed)
    ranking: dict = {}
    for p in leaky:
        ranking[p] = {}
        for a in attacks:
            ranking[p][a] = {}
            for si, s in enumerate(sev):
                H = [[PS["honest"][a][d][si][j] for d in dets] for j in jidx]
                Q = [[PS[p][a][d][si][j] for d in dets] for j in jidx]
                if any(v is None for row in H + Q for v in row):
                    continue
                H, Q = np.array(H), np.array(Q)
                k = len(seeds)
                tau = safe_tau(H.mean(0), Q.mean(0))
                tau_seed = [safe_tau(H[i], Q[i]) for i in range(k)]
                PK = rng_rank.integers(0, k, size=(args.rank_boot, k))
                bt = tau_b_rows(H[PK].mean(1), Q[PK].mean(1))
                ref = [safe_tau(H[pk].mean(0), Q[pk].mean(0)) for pk in PK[:20]]
                assert np.allclose(bt[:20], ref, equal_nan=True, atol=1e-12), \
                    "vectorised tau-b disagrees with src.eval.stats.kendall_tau"
                ok = ~np.isnan(bt)
                ci = (np.percentile(bt[ok], [2.5, 97.5]).tolist() if ok.any() else [None, None])
                changed = [top_set(H[i]) != top_set(Q[i]) for i in range(k)]
                order = lambda v: [dets[i] for i in np.argsort(-v, kind="stable")]
                ranking[p][a][skey(s)] = {
                    "tau_seed_mean_auc": _r(tau), "tau_boot_ci95": [_r(x) for x in ci],
                    "tau_boot_frac_undefined": float(1 - ok.mean()),
                    "tau_per_seed": [_r(t) for t in tau_seed],
                    "tau_per_seed_mean": _r(np.nanmean(tau_seed)) if not np.all(np.isnan(tau_seed)) else None,
                    "top_change_frac": float(np.mean(changed)),
                    "top_change_seeds": [sd for sd, c in zip(seeds, changed) if c],
                    "honest_order": order(H.mean(0)), "leaky_order": order(Q.mean(0)),
                    "honest_top": [dets[i] for i in sorted(top_set(H.mean(0)))],
                    "leaky_top": [dets[i] for i in sorted(top_set(Q.mean(0)))]}

    # ---- decomposition: random_split = leakage (pinned) + test population ----------
    decomp: dict = {}
    if {"random_split", "random_split_pinned"} <= set(protocols):
        for a in attacks:
            decomp[a] = {}
            for si, s in enumerate(sev):
                decomp[a][skey(s)] = {}
                for d in dets:
                    g = lambda pp: [PS[pp][a][d][si][j] for j in jidx]
                    h, pin, rs = g("honest"), g("random_split_pinned"), g("random_split")
                    if any(v is None for v in h + pin + rs):
                        continue
                    h, pin, rs = map(np.array, (h, pin, rs))
                    decomp[a][skey(s)][d] = {
                        "total_random_split_minus_honest": list(seed_tci(rs - h)),
                        "leakage_pinned_minus_honest": list(seed_tci(pin - h)),
                        "population_random_split_minus_pinned": list(seed_tci(rs - pin))}

    # ---- per-seed CSV for the supplement -------------------------------------------
    rows = []
    for p in protocols:
        for a in attacks:
            for si, s in enumerate(sev):
                for d in dets:
                    for sd, j in zip(seeds, jidx):
                        v, h = PS[p][a][d][si][j], PS["honest"][a][d][si][j]
                        c = cells.get((p, a, float(s), sd, d))
                        rows.append({"protocol": p, "attack": a, "severity": float(s),
                                     "detector": d, "seed": sd, "auc": v, "honest_auc": h,
                                     "delta_vs_honest": (v - h) if v is not None and h is not None else None,
                                     "n_per_class": int(len(c[0])) if c else None,
                                     "same_windows_as_honest": p == "honest" or p in paired_set})
    csv_path = res_dir / "phase10_per_seed.csv"
    pl.DataFrame(rows).write_csv(csv_path, float_precision=6)

    # ---- phase-8 note --------------------------------------------------------------
    p8 = phase8_note(res_dir, J, int(cfg["seed"]))

    out = {
        "source": f"{PHASE}.json + scores/{PHASE}.parquet",
        "seeds": seeds, "seeds_requested_missing": missing, "severities": sev,
        "detectors": dets, "attacks": attacks, "protocols_leaky": leaky,
        "paired_window_protocols": sorted(paired_set & set(leaky)),
        "settings": {"boot_B": args.boot, "rank_boot_B": args.rank_boot,
                     "boot_seed": args.boot_seed, "block": block, "alpha": args.alpha,
                     "window_resampling": args.window_resampling,
                     "window_resampling_definition": WINDOW_RESAMPLING[args.window_resampling],
                     "family": {"detectors": dets, "attacks": attacks,
                                "severities": fam_sev,
                                "size_per_protocol": len(dets) * len(attacks) * len(fam_sev)},
                     "primary_test": "hierarchical bootstrap (seeds x moving window blocks, "
                                     "window resampling as above) percentile p-value of "
                                     "mean(leaky) - mean(honest), Holm-adjusted within the "
                                     "family per protocol",
                     "secondary_test": "paired t-test over seeds, Holm-adjusted; conditional "
                                       "on the fixed test windows (seed variance only)",
                     "boot_p": "2 min((1 + #{d* <= 0}) / (B + 1), (1 + #{d* >= 0}) / (B + 1))"},
        "summary": summary,
        "cells": stats,
        "ranking": ranking,
        "decomposition_random_split": decomp,
        "phase8_comparison": p8,
        "per_seed_csv": csv_path.name,
        "provenance": provenance(cfg),
    }
    dst = res_dir / "phase10b_leakage_stats.json"
    with open(dst, "w") as f:
        json.dump(out, f, indent=2)

    # ---- console report ------------------------------------------------------------
    print(f"\nseeds {seeds}; bootstrap B={args.boot}, block={block}; family s in {fam_sev}")
    for p in leaky:
        sm = summary[p]["family"]
        print(f"\n=== {p} ({'paired' if p in paired_set else 'unpaired'} windows) -- "
              f"Holm over {sm['n_tests']}: inflated {sm['n_inflated_holm_boot']} "
              f"(t: {sm['n_inflated_holm_t']}), deflated {sm['n_deflated_holm_boot']} "
              f"(t: {sm['n_deflated_holm_t']}); identical to honest "
              f"{sm['n_identical_to_honest']}; family mean delta "
              f"{sm['mean_delta'] if sm['mean_delta'] is None else round(sm['mean_delta'], 4)}")
        print(f"  {'attack':10s} {'s':>5s} {'detector':16s} {'honest':>7s} {'leaky':>7s} "
              f"{'delta':>8s} {'t-CI':>17s} {'k/n':>5s} {'boot CI':>17s} {'p_holm':>7s}")
        for a in attacks:
            for s in sev:
                for d in dets:
                    r = stats[p][a][skey(s)].get(d)
                    if r is None:
                        continue
                    dl = r["delta"]
                    ph = r.get("p_boot_holm")
                    print(f"  {a:10s} {s:5g} {d:16s} {r['honest']['mean_ci95'][0]:7.3f} "
                          f"{r['leaky']['mean_ci95'][0]:7.3f} {dl['mean']:+8.4f} "
                          f"[{dl['ci95_t'][0]:+.3f},{dl['ci95_t'][1]:+.3f}] "
                          f"{dl['k_pos']:>2d}/{dl['n']:<2d} "
                          f"[{r['hboot']['ci95'][0]:+.3f},{r['hboot']['ci95'][1]:+.3f}] "
                          f"{'' if ph is None else f'{ph:7.4f}'}")
    print("\nranking (Kendall tau of seed-mean AUCs, honest vs leaky; top-change fraction)")
    for p in leaky:
        for a in attacks:
            line = " ".join(
                f"s={s:g}:{ranking[p][a][skey(s)]['tau_seed_mean_auc']}/"
                f"{ranking[p][a][skey(s)]['top_change_frac']:.1f}"
                for s in sev if skey(s) in ranking[p][a])
            print(f"  {p:20s} {a:10s} {line}")
    print(f"\nphase-8 note: {p8['note']}")
    print(f"\nwrote {dst}\nwrote {csv_path} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
