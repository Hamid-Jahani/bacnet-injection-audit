"""Phase 15: does the benign distribution change SHAPE or LOCATION across captures? (R2.8)

The submitted manuscript inferred "the benign distribution changes shape, not location"
from the failure of threshold recalibration and of reference refitting (phase 12). That
is an inference from failed repairs, not a test. This script tests it directly.

Question. Is the discrepancy between two benign samples mostly a translation (removable
by recentring) or mostly a change of spread / correlation / form?

Samples (window index sets; each kept in time order)
  normal_train            Normal capture, train block of the published split (the
                          reference the chart and the autoencoder were fitted on)
  normal_test             Normal capture, test block (held out from the autoencoder)
  normal_first/second_half  Normal capture split at its midpoint
  <capture>_benign        benign segment of each covert capture: the longest contiguous
                          run of benign windows, as in phase 12 (the single benign window
                          at a capture's start, before the covert segment, is excluded)
  <capture>_benign_first/second_half  that segment split at its midpoint (the same
                          adaptation / evaluation halves phase 12 uses)

Pairs
  cross_capture   normal_train vs <capture>_benign           (the claim; primary)
  within_target   <capture>_benign first vs second half      (non-stationarity inside the
                                                              target; this is what the
                                                              phase-12 refit_reference
                                                              strategy actually faces)
  in_day_control  normal_train vs normal_test; normal first vs second half
  robustness      normal_test vs <capture>_benign            (out-of-sample source errors)

Spaces (rows = windows, Euclidean metric in these coordinates)
  raw_all      standardized raw features: the published scaler (median imputation and
               z-score on the Normal train block, clip +/-10, i.e. the autoencoder input),
               all columns minus those all-null or constant over the union of the samples
  raw_neither  the same restricted to groups.FEATURE_SETS["neither"] (no calendar, no
               chiller placeholder / derived columns)
  error        per-window reconstruction-error vectors of the published TCN-AE with
               per-segment contexts (sequences never cross a sample's contiguous runs, so
               no covert context leaks into a benign window), whitened by the chart's own
               metric: (e - mu0) Sigma^-1/2 with mu0 and the Ledoit-Wolf Sigma of the
               normal_train errors (exactly MCUSUM.fit). Euclidean distance here equals
               the Mahalanobis distance the chart uses.
  error_neither  the error dimensions of the "neither" columns only (same published
               model and inputs; whitened by their own normal_train reference): shows
               whether the error-space verdict is carried by the calendar / placeholder
               dimensions.

Per pair and space
  energy distance (U-statistic): total; after mean-centring each sample (the part a
  location shift cannot explain); after mean-centring and per-feature scale whitening
  (the part neither location nor per-feature scale explains); shape share = centred /
  total. MMD^2 (RBF, median heuristic) total and centred. Hotelling T^2 (Ledoit-Wolf
  pooled) and the Mahalanobis distance between means. Covariance spectrum (top
  eigenvalues, trace ratio, Ledoit-Wolf log-det ratio, Forstner-Moonen distance).
  Per-feature log variance ratio, standardized mean difference and Brown-Forsythe test
  (top 10 by |log variance ratio|). Point estimates use the full samples; p-values come
  from block permutation (src.eval.twosample: thin to every 8th window, permute blocks of
  4 thinned windows, B per seed). Each statistic is permuted under its own null: the
  samples as they are (total ED, MMD, Hotelling), their own-mean residuals (centred ED,
  centred MMD, Forstner) or their own standardized residuals (centred-scaled ED), with
  every replicate group re-centred / re-standardized like the observed samples. The
  energy / MMD / Hotelling p-values pool all seeds; Forstner and centred-scaled ED (the
  slow ones, not part of the decision rule) use the first seed only. Block-length
  sensitivity (blocks of 8 and 16 thinned windows) and lag autocorrelations are stored to
  show how far the block exchangeability assumption holds.

Pre-stated decision rule (stored in the JSON before any number is read): the claim
"shape, not location" is supported for a pair in a space only if the centred energy
distance is significant (pooled block-permutation p < 0.05) AND accounts for >= 50% of the
total energy distance; otherwise the verdict is "location dominates". The manuscript
claim concerns the cross-capture pairs in the space the chart monitors (error); it is
supported overall only if all three covert captures satisfy the rule there.

Seeds only drive the permutation streams (the statistics themselves are deterministic);
per-seed p-values are stored so Monte-Carlo stability is visible.

Run: python -m experiments.phase15_shape_location [--seeds 42 1] [--B 1999]
"""
from __future__ import annotations

import argparse
import json
import os
import time
import zlib
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from src.config import ensure_dir, load_config
from src.eval import twosample as ts
from src.eval.runner import load_model, load_split, partition_errors
from src.eval.scores import ScoreLog
from src.features.groups import FEATURE_SETS
from src.models.dataset import contiguous_runs, load_labeled, to_matrix
from src.models.train import seed_everything
from src.monitor.mcusum import MCUSUM
from src.provenance import provenance

PHASE = "phase15_shape_location"
NORMAL = "Normal-traffic"
COVERT_CAPTURES = ["CCA-plaintext", "CCA-hash", "CCA-encryption"]
SPACES = ["raw_all", "raw_neither", "error", "error_neither"]
PRIMARY_SPACE = "error"
ALPHA = 0.05
MIN_SHARE = 0.5
TOP = 10
# permutation statistics run on every seed (decision + cheap) and on the first seed only
PRIMARY_KEYS = ("ed_total", "ed_centred", "mmd2_total", "mmd2_centred", "hotelling_T2")
SECONDARY_KEYS = ("forstner", "ed_centred_scaled")

DECISION_RULE = {
    "claim": "the benign distribution changes shape, not location, between the Normal "
             "capture and the covert captures' benign segments",
    "rule": "supported for a (pair, space) only if the energy distance after mean-centring "
            "each sample is significant (pooled block-permutation p < alpha) AND "
            "ed_centred / ed_total >= min_share; otherwise 'location dominates'",
    "alpha": ALPHA, "min_share": MIN_SHARE,
    "share_estimate": "ratio of unbiased energy distances (U-statistics) on the full samples",
    "significance": "block permutation on thinned samples (see settings), exceedances pooled "
                    "over the seeds",
    "overall": "the manuscript claim is supported overall only if the rule holds for every "
               "cross_capture pair in the primary space",
    "primary_space": PRIMARY_SPACE, "primary_kind": "cross_capture",
    "external_condition": "the revision plan additionally requires that phase 12's "
                          "recentre_only strategy fails; that is evaluated by phase 12, "
                          "not here",
}


def _seed_for(seed: int, *names: str) -> int:
    """Stable per-(seed, pair, space) permutation seed (no Python hash randomization)."""
    ss = np.random.SeedSequence([int(seed)] + [zlib.crc32(n.encode()) for n in names])
    return int(ss.generate_state(1)[0])


def _iso(ts_val) -> str | None:
    try:
        return str(ts_val)
    except Exception:
        return None


def _longest_run(idx: np.ndarray) -> np.ndarray:
    """Longest contiguous run of a sorted index array (first one on ties), the rule phase 12
    (segments()) uses for a capture's benign segment: the single benign-labelled window
    that precedes the covert segment at a capture's start is NOT part of the segment."""
    runs = contiguous_runs(np.asarray(idx))
    return max(runs, key=len) if runs else np.asarray(idx, dtype=int)


def _sha16(path: Path) -> str | None:
    import hashlib
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16] if path.exists() else None


def build_samples(cfg: dict, cols: list[str], scaler, split: dict) -> tuple[dict, dict]:
    """Returns (captures, samples). captures[stem] = {X_raw, X_std, window_start};
    samples[name] = {capture, idx (sorted window indices), kind/description}."""
    proc = cfg["paths"]["processed_dir"]
    caps: dict = {}
    for stem in [NORMAL] + COVERT_CAPTURES:
        p = Path(proc) / f"{stem}.labeled.parquet"
        if not p.exists():
            continue
        df = load_labeled(stem, proc)
        Xr = to_matrix(df, cols)
        caps[stem] = {"X_raw": Xr, "X_std": scaler.transform(Xr),
                      "is_attack": df["is_attack"].to_numpy().astype(bool),
                      "window_start": df["_window_start"].to_numpy()}

    samples: dict = {}
    n_norm = len(caps[NORMAL]["X_std"])
    samples["normal_train"] = {"capture": NORMAL, "idx": np.sort(np.asarray(split["train"])),
                               "description": "Normal capture, train block (published split)"}
    samples["normal_test"] = {"capture": NORMAL, "idx": np.sort(np.asarray(split["test"])),
                              "description": "Normal capture, test block (published split)"}
    allw = np.arange(n_norm)
    samples["normal_first_half"] = {"capture": NORMAL, "idx": allw[: n_norm // 2],
                                    "description": "Normal capture, first contiguous half"}
    samples["normal_second_half"] = {"capture": NORMAL, "idx": allw[n_norm // 2:],
                                     "description": "Normal capture, second contiguous half"}
    for stem in COVERT_CAPTURES:
        if stem not in caps:
            continue
        ben_all = np.flatnonzero(~caps[stem]["is_attack"])
        ben = _longest_run(ben_all)       # phase-12 benign segment (stray windows excluded)
        if len(ben) < 40:
            continue
        half = len(ben) // 2
        samples[f"{stem}_benign"] = {"capture": stem, "idx": ben,
                                     "n_stray_benign_excluded": int(len(ben_all) - len(ben)),
                                     "description": f"{stem}, benign segment (longest "
                                                    f"contiguous benign run)"}
        samples[f"{stem}_benign_first_half"] = {
            "capture": stem, "idx": ben[:half],
            "description": f"{stem}, benign segment, first half (phase-12 adaptation half)"}
        samples[f"{stem}_benign_second_half"] = {
            "capture": stem, "idx": ben[half:],
            "description": f"{stem}, benign segment, second half (phase-12 evaluation half)"}
    return caps, samples


def build_pairs(samples: dict) -> dict:
    pairs = {}
    for stem in COVERT_CAPTURES:
        if f"{stem}_benign" in samples:
            pairs[f"normal_train__{stem}"] = ("normal_train", f"{stem}_benign", "cross_capture")
    for stem in COVERT_CAPTURES:
        if f"{stem}_benign" in samples:
            pairs[f"{stem}__first_vs_second_half"] = (
                f"{stem}_benign_first_half", f"{stem}_benign_second_half", "within_target")
    pairs["normal_train__normal_test"] = ("normal_train", "normal_test", "in_day_control")
    pairs["normal__first_vs_second_half"] = ("normal_first_half", "normal_second_half",
                                             "in_day_control")
    for stem in COVERT_CAPTURES:
        if f"{stem}_benign" in samples:
            pairs[f"normal_test__{stem}"] = ("normal_test", f"{stem}_benign", "robustness")
    return pairs


def build_spaces(cfg: dict, caps: dict, samples: dict, cols: list[str], model) -> dict:
    """spaces[space] = {"features": [...], "dropped": {...}, "metric": str,
                        "data": {sample: (M (n, d), window_idx)}}"""
    L = cfg["model"]["seq_len"]
    # ---- raw: drop all-null / constant over the union of all sample rows
    raw_rows = np.vstack([caps[s["capture"]]["X_raw"][s["idx"]] for s in samples.values()])
    std_rows = np.vstack([caps[s["capture"]]["X_std"][s["idx"]] for s in samples.values()])
    all_null = [c for j, c in enumerate(cols) if np.isnan(raw_rows[:, j]).all()]
    constant = [c for j, c in enumerate(cols)
                if c not in all_null and np.ptp(std_rows[:, j]) <= 1e-12]
    keep_all = [c for c in cols if c not in set(all_null) | set(constant)]
    neither = set(FEATURE_SETS["neither"](cols))
    keep_neither = [c for c in keep_all if c in neither]

    spaces: dict = {}
    for name, keep in (("raw_all", keep_all), ("raw_neither", keep_neither)):
        j = np.array([cols.index(c) for c in keep])
        spaces[name] = {
            "features": keep,
            "dropped": {"all_null": all_null, "constant": constant,
                        "feature_set_excluded": [] if name == "raw_all"
                        else [c for c in keep_all if c not in neither]},
            "metric": "published scaler z-scores (Normal train median/mean/std, clip +/-10)",
            "data": {sn: (caps[s["capture"]]["X_std"][s["idx"]][:, j], s["idx"])
                     for sn, s in samples.items()}}

    # ---- error: per-segment contexts, whitened by the chart metric of normal_train
    E = {}
    for sn, s in samples.items():
        Es, last = partition_errors(caps[s["capture"]]["X_std"], model, s["idx"], L)
        E[sn] = (Es.astype(np.float64), last)
    union_raw = np.vstack([e for e, _ in E.values()])
    nonconst = [c for j, c in enumerate(cols) if np.ptp(union_raw[:, j]) > 1e-12]
    for name, keep_e in (("error", nonconst),
                         ("error_neither", [c for c in nonconst if c in neither])):
        je = np.array([cols.index(c) for c in keep_e])
        ref = MCUSUM(k=cfg["mcusum"]["k"]).fit(E["normal_train"][0][:, je])
        w, V = np.linalg.eigh(ref.Sinv)
        W = (V * np.sqrt(np.clip(w, 0, None))) @ V.T      # symmetric Sigma^-1/2 (ZCA)
        spaces[name] = {
            "features": keep_e,
            "dropped": {"constant": [c for c in cols if c not in nonconst],
                        "feature_set_excluded": [] if name == "error"
                        else [c for c in nonconst if c not in neither]},
            "metric": "TCN-AE squared-error vectors (published model, all inputs; per-segment "
                      "contexts), ZCA-whitened by the chart reference (e - mu0) Sigma_LW^-1/2 "
                      "fitted on the normal_train errors of these columns",
            "data": {sn: ((e[:, je] - ref.mu0) @ W, last) for sn, (e, last) in E.items()},
            "raw_errors": {sn: (e[:, je], last) for sn, (e, last) in E.items()}}
    return spaces


def mahal_scores(X: np.ndarray, Y: np.ndarray) -> dict:
    """Per-window Mahalanobis distance to sample X (Ledoit-Wolf), uncentred and with each
    sample centred on its own mean (window-level view of location vs shape)."""
    mu = X.mean(axis=0)
    Sinv = np.linalg.inv(ts.lw_cov(X))

    def md(R):
        return np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", R, Sinv, R), 0.0))
    return {"mahal_to_X": (md(X - mu), md(Y - mu)),
            "mahal_to_X_centred": (md(X - mu), md(Y - Y.mean(axis=0)))}


def _acf(x: np.ndarray, lag: int) -> float:
    if lag >= len(x) - 2 or np.ptp(x) <= 1e-12:
        return float("nan")
    a, b = x[:-lag], x[lag:]
    if a.std() <= 1e-12 or b.std() <= 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def autocorr_summary(M: np.ndarray, thin: int, block: int) -> dict:
    """Median (over features) autocorrelation of the time-ordered sample at the lags the
    block permutation relies on: one thinned step (thin windows) and one block
    (thin*block windows). Large values at the block lag mean the blocks are not
    exchangeable and the permutation p-values are optimistic. Lags are in positions of
    the sample, which equal window lags inside contiguous runs."""
    out = {}
    for name, lag in (("lag1", 1), (f"lag{thin}", thin), (f"lag{thin * block}", thin * block)):
        v = np.array([_acf(M[:, j], lag) for j in range(M.shape[1])])
        v = v[np.isfinite(v)]
        out[name] = float(np.median(v)) if len(v) else float("nan")
    return out


def analyse(X: np.ndarray, Y: np.ndarray, feats: list[str], seeds: list[int], pair: str,
            space: str, args, Xfeat: np.ndarray | None = None,
            Yfeat: np.ndarray | None = None) -> dict:
    with threadpool_limits(args.blas_threads):
        return _analyse(X, Y, feats, seeds, pair, space, args, Xfeat, Yfeat)


def _analyse(X, Y, feats, seeds, pair, space, args, Xfeat, Yfeat) -> dict:
    panel = ts.ShapeLocationPanel.for_samples(X, Y)
    full = panel.compute(X, Y)
    hot = ts.hotelling_lw(X, Y)
    cov = ts.covariance_spectrum(X, Y, top=5)

    def perm(seed, keys, block):
        return ts.fast_panel_permutation_test(
            X, Y, bw_total=panel.bw_total, bw_centred=panel.bw_centred, thin=args.thin,
            block=block, B=args.B, seed=seed, keys=keys)

    # decision / cheap statistics on every seed; the two slow secondary statistics on the
    # first seed only (their permutation loops dominate the run time)
    runs = [perm(_seed_for(s, pair, space),
                 PRIMARY_KEYS + (SECONDARY_KEYS if i == 0 else ()), args.block)
            for i, s in enumerate(seeds)]
    pooled = {k: ts.pooled_p(runs, k) for k in ts.ShapeLocationPanel.KEYS}
    per_seed = {k: [r["p"][k] for r in runs if k in r["p"]] for k in ts.ShapeLocationPanel.KEYS}
    thin_obs = runs[0]["observed"]
    # sensitivity of the two decision statistics to the block length (first seed only):
    # dependence that outlasts one block makes the block permutation anti-conservative
    sens = {}
    for blk in args.sens_blocks:
        rs = perm(_seed_for(seeds[0], pair, space, f"block{blk}"), ("ed_total", "ed_centred"), blk)
        sens[f"block{blk}"] = {"p_total": rs["p"]["ed_total"],
                               "p_centred": rs["p"]["ed_centred"],
                               "blocks_x": rs["blocks_x"], "blocks_y": rs["blocks_y"]}

    def share(num, den):
        return float(num / den) if den > 0 else float("nan")

    # per-feature table: original (unwhitened) coordinates when given; ratios, SMDs and the
    # Brown-Forsythe test are invariant to per-feature affine rescaling
    Fx = X if Xfeat is None else Xfeat
    Fy = Y if Yfeat is None else Yfeat
    rows = ts.per_feature_variance(Fx, Fy, feats, Fx[::args.thin], Fy[::args.thin])
    sig = [r for r in rows if r["bf_p_holm"] is not None and r["bf_p_holm"] < ALPHA]
    by_smd = sorted(rows, key=lambda r: -abs(r["smd"]))

    e_tot, e_c, e_cs = full["ed_total"], full["ed_centred"], full["ed_centred_scaled"]
    sh = share(e_c, e_tot)
    p_c = pooled["ed_centred"]
    supported = bool(p_c is not None and p_c < ALPHA and sh >= MIN_SHARE)
    p_t = pooled["ed_total"]
    if p_t is not None and p_t >= ALPHA and (p_c is None or p_c >= ALPHA):
        pattern = "no_detectable_difference"
    elif supported:
        pattern = "shape_not_location"
    elif p_c is not None and p_c < ALPHA:
        pattern = "shape_significant_but_location_dominates"
    else:
        pattern = "location_dominates"

    return {
        "n_x": int(len(X)), "n_y": int(len(Y)), "d": int(X.shape[1]),
        "n_x_thin": runs[0]["n_x_thin"], "n_y_thin": runs[0]["n_y_thin"],
        "blocks_x": runs[0]["blocks_x"], "blocks_y": runs[0]["blocks_y"],
        "log10_n_assignments": runs[0]["log10_n_assignments"],
        "energy": {
            "total": e_tot, "centred": e_c, "centred_scaled": e_cs,
            "share_centred": sh, "share_centred_scaled": share(e_cs, e_tot),
            "location_share": 1.0 - sh if np.isfinite(sh) else float("nan"),
            "thinned": {"total": thin_obs["ed_total"], "centred": thin_obs["ed_centred"],
                        "centred_scaled": thin_obs["ed_centred_scaled"],
                        "share_centred": share(thin_obs["ed_centred"], thin_obs["ed_total"])},
            "p_total": pooled["ed_total"], "p_centred": pooled["ed_centred"],
            "p_centred_scaled": pooled["ed_centred_scaled"],
            "per_seed_p": {"total": per_seed["ed_total"], "centred": per_seed["ed_centred"],
                           "centred_scaled": per_seed["ed_centred_scaled"]},
            "block_length_sensitivity": sens},
        "autocorrelation": {"x": autocorr_summary(X, args.thin, args.block),
                            "y": autocorr_summary(Y, args.thin, args.block)},
        "mmd": {"bandwidth_total": panel.bw_total, "bandwidth_centred": panel.bw_centred,
                "mmd2_total": full["mmd2_total"], "mmd2_centred": full["mmd2_centred"],
                "share_centred": share(full["mmd2_centred"], full["mmd2_total"]),
                "p_total": pooled["mmd2_total"], "p_centred": pooled["mmd2_centred"],
                "per_seed_p": {"total": per_seed["mmd2_total"],
                               "centred": per_seed["mmd2_centred"]}},
        "hotelling": {"T2": hot["T2"], "mahalanobis_D": hot["mahalanobis_D"],
                      "p_perm": pooled["hotelling_T2"], "p_nominal_iid_F": hot["p_nominal"],
                      "per_seed_p": per_seed["hotelling_T2"],
                      "note": "T2 and D use the Ledoit-Wolf pooled within-sample covariance "
                              "(full samples); p_perm uses the fixed Ledoit-Wolf metric of "
                              "the pooled thinned sample (label-free); p_nominal_iid_F "
                              "ignores autocorrelation and shrinkage"},
        "covariance": cov | {"p_forstner": pooled["forstner"],
                             "per_seed_p_forstner": per_seed["forstner"]},
        "per_feature": {
            "n_features": len(rows), "n_bf_sig_holm": len(sig),
            "n_degenerate": int(sum(r["degenerate"] for r in rows)),
            "median_abs_log_var_ratio": float(np.median([abs(r["log_var_ratio"]) for r in rows])),
            "median_abs_smd": float(np.median([abs(r["smd"]) for r in rows])),
            "top_by_log_var_ratio": rows[:TOP],
            "top_by_abs_smd": [{k: r[k] for k in ("feature", "smd", "log_var_ratio")}
                               for r in by_smd[:TOP]]},
        "claim_supported": supported,
        "verdict": "shape_not_location" if supported else "location_dominates",
        "pattern": pattern,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default=None)
    ap.add_argument("--seeds", type=int, nargs="*", default=None,
                    help="permutation seeds (default: cfg['seeds'])")
    ap.add_argument("--B", type=int, default=1999, help="block permutations per seed")
    ap.add_argument("--thin", type=int, default=8)
    ap.add_argument("--block", type=int, default=4)
    ap.add_argument("--sens-blocks", type=int, nargs="*", default=[8, 16],
                    help="extra block lengths (thinned windows) for a sensitivity check of "
                         "the energy-distance p-values (first seed only)")
    ap.add_argument("--spaces", nargs="*", default=SPACES, choices=SPACES)
    ap.add_argument("--pairs", nargs="*", default=None, help="subset of pair names")
    ap.add_argument("--jobs", type=int, default=1,
                    help="parallel (pair, space) analyses; results do not depend on it")
    args = ap.parse_args()
    # BLAS threads per analysis: follow BACNET_TORCH_THREADS (the repo's CPU-thread knob);
    # small matrices gain nothing from threading and oversubscribe a shared machine
    args.blas_threads = int(os.environ.get("BACNET_TORCH_THREADS", "1") or 1)

    cfg = load_config(args.config) if args.config else load_config()
    seeds = args.seeds if args.seeds else list(cfg["seeds"])
    seed_everything(seeds[0])
    t0 = time.perf_counter()

    model, scaler, cols = load_model(cfg)
    split = load_split(cfg)
    caps, samples = build_samples(cfg, cols, scaler, split)
    pairs = build_pairs(samples)
    n_prim_expected = sum(1 for v in pairs.values() if v[2] == "cross_capture")
    if args.pairs:
        unknown = sorted(set(args.pairs) - set(pairs))
        if unknown:
            ap.error(f"unknown --pairs {unknown}; available: {sorted(pairs)}")
        pairs = {k: v for k, v in pairs.items() if k in set(args.pairs)}
    spaces = build_spaces(cfg, caps, samples, cols, model)
    t_prep = time.perf_counter() - t0

    log = ScoreLog(PHASE)
    out_pairs: dict = {}
    timing: dict = {}
    tasks = []
    for pname, (xa, ya, kind) in pairs.items():
        out_pairs[pname] = {"X": xa, "Y": ya, "kind": kind, "spaces": {}}
        for space in args.spaces:
            sp = spaces[space]
            X, Y = sp["data"][xa][0], sp["data"][ya][0]
            if len(X) < 8 * args.thin or len(Y) < 8 * args.thin:
                out_pairs[pname]["spaces"][space] = {"skipped": "too few windows",
                                                     "n_x": int(len(X)), "n_y": int(len(Y))}
                continue
            Xf = Yf = None
            if space.startswith("error"):
                Xf, Yf = sp["raw_errors"][xa][0], sp["raw_errors"][ya][0]
            tasks.append((pname, space, X, Y, sp["features"], Xf, Yf))

    def one(task):
        pname, space, X, Y, feats, Xf, Yf = task
        t1 = time.perf_counter()
        res = analyse(X, Y, feats, seeds, pname, space, args, Xf, Yf)
        return pname, space, res, round(time.perf_counter() - t1, 2)

    if args.jobs > 1:
        from joblib import Parallel, delayed
        done = Parallel(n_jobs=args.jobs, backend="loky")(delayed(one)(t) for t in tasks)
    else:
        done = [one(t) for t in tasks]

    for pname, space, res, secs in done:
        xa, ya, _ = pairs[pname]
        sp = spaces[space]
        X, wx = sp["data"][xa]
        Y, wy = sp["data"][ya]
        timing[f"{pname}|{space}"] = secs
        out_pairs[pname]["spaces"][space] = res
        # per-window log: y = 0 for sample X, 1 for sample Y of the pair (protocol)
        for det, (sx, sy) in mahal_scores(X, Y).items():
            for smp, sc, w, yv in ((xa, sx, wx, 0), (ya, sy, wy, 1)):
                log.add(detector=det, y=np.full(len(sc), yv), score=sc, window_idx=w,
                        protocol=pname, feature_set=space, capture=samples[smp]["capture"])
        e = res["energy"]
        print(f"{pname:38s} {space:13s} nX={res['n_x']:4d} nY={res['n_y']:4d} "
              f"ED={e['total']:.4g} EDc={e['centred']:.4g} share={e['share_centred']:.2f} "
              f"p={e['p_total']:.4f}/{e['p_centred']:.4f} T2p={res['hotelling']['p_perm']:.4f} "
              f"FM={res['covariance']['forstner']:.2f} ({secs:.0f}s) -> {res['pattern']}",
              flush=True)

    # ---- verdicts
    verdicts = {p: {s: v["spaces"][s].get("verdict", "skipped") for s in v["spaces"]}
                for p, v in out_pairs.items()}
    prim = [p for p, v in out_pairs.items() if v["kind"] == "cross_capture"]
    prim_ok = [out_pairs[p]["spaces"].get(PRIMARY_SPACE, {}).get("claim_supported", False)
               for p in prim]
    by_kind: dict = {}
    for p, v in out_pairs.items():
        for s, r in v["spaces"].items():
            if "claim_supported" not in r:
                continue
            d = by_kind.setdefault(v["kind"], {}).setdefault(s, {"supported": 0, "n": 0,
                                                                  "patterns": {}})
            d["n"] += 1; d["supported"] += int(r["claim_supported"])
            d["patterns"][r["pattern"]] = d["patterns"].get(r["pattern"], 0) + 1
    # the claim fails overall as soon as one evaluated primary pair fails; it holds only if
    # every primary pair was evaluated and passes; otherwise it is not evaluated (None),
    # e.g. --spaces without "error" or a primary pair skipped for too few windows
    done_prim = [p for p in prim
                 if "claim_supported" in out_pairs[p]["spaces"].get(PRIMARY_SPACE, {})]
    if any(not out_pairs[p]["spaces"][PRIMARY_SPACE]["claim_supported"] for p in done_prim):
        overall = False
    elif prim and len(done_prim) == n_prim_expected:      # all captures, not a --pairs subset
        overall = True
    else:
        overall = None
    summary = {
        "claim_supported_overall": overall,
        "overall_verdict": ("not_evaluated" if overall is None
                            else "shape_not_location" if overall else "location_dominates"),
        "primary_space": PRIMARY_SPACE,
        "primary_pairs": {p: (bool(out_pairs[p]["spaces"][PRIMARY_SPACE]["claim_supported"])
                              if p in done_prim else None) for p in prim},
        "n_primary_supported": int(sum(prim_ok)), "n_primary": len(prim),
        "n_primary_evaluated": len(done_prim), "n_primary_expected": n_prim_expected,
        "by_kind_and_space": by_kind,
    }
    print(f"\noverall (cross_capture, {PRIMARY_SPACE}): {summary['overall_verdict']} "
          f"({summary['n_primary_supported']}/{summary['n_primary']} captures)")

    res_dir = ensure_dir(cfg["paths"]["results_dir"])
    doc = {
        "phase": PHASE, "reviewer_comment": "R2.8",
        "decision_rule": DECISION_RULE,
        "settings": {"seeds": seeds, "B_per_seed": args.B, "thin": args.thin,
                     "block": args.block, "sensitivity_blocks": args.sens_blocks,
                     "all_seed_statistics": list(PRIMARY_KEYS),
                     "first_seed_statistics": list(SECONDARY_KEYS),
                     "error_space_primary": PRIMARY_SPACE,
                     "seq_len": cfg["model"]["seq_len"],
                     "alpha": ALPHA, "min_share": MIN_SHARE, "spaces": args.spaces,
                     # which autoencoder produced the error spaces (results_dir/model: the
                     # published one unless phase 3 replaced it)
                     "model_sha256_16": {
                         f: _sha16(Path(cfg["paths"]["results_dir"]) / "model" / f)
                         for f in ("tcn_ae.pt", "scaler.json", "split.json",
                                   "feature_columns.json")}},
        "samples": {sn: {"capture": s["capture"], "description": s["description"],
                         "n_windows": int(len(s["idx"])),
                         "n_stray_benign_excluded": s.get("n_stray_benign_excluded"),
                         "first_window": int(s["idx"][0]), "last_window": int(s["idx"][-1]),
                         "first_window_start": _iso(caps[s["capture"]]["window_start"][s["idx"][0]]),
                         "last_window_start": _iso(caps[s["capture"]]["window_start"][s["idx"][-1]]),
                         "n_error_windows": int(len(spaces["error"]["data"][sn][1]))}
                    for sn, s in samples.items()},
        "spaces": {s: {"n_features": len(spaces[s]["features"]),
                       "features": spaces[s]["features"], "dropped": spaces[s]["dropped"],
                       "metric": spaces[s]["metric"]} for s in args.spaces},
        "pairs": out_pairs,
        "verdicts": verdicts,
        "summary": summary,
        # wall times live under provenance (with the UTC stamp) so that everything else in
        # the file is identical across reruns with the same seeds
        "provenance": provenance(cfg) | {"runtime_s": {
            "prep": round(t_prep, 2), "per_pair_space": timing,
            "total": round(time.perf_counter() - t0, 2)}},
    }
    path = Path(res_dir) / f"{PHASE}.json"
    with open(path, "w") as f:
        json.dump(doc, f, indent=2, allow_nan=True)
    sp = log.save(res_dir)
    print(f"saved {path}\nsaved {sp}")


if __name__ == "__main__":
    main()
