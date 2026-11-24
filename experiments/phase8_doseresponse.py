"""Phase 8: de-saturating the injection benchmark with a dose-response sweep.

At full attack strength every capable detector sits at ROC-AUC 1.000 and the benchmark
cannot rank them. That is a property of the operating point, not of the detectors, so
each attack is scaled by a severity s in [0, 1] (s = 1 is the documented transformation,
bit-identical to the published injection; s = 0 leaves the window unchanged) and the
smallest s at which a detector reaches a target AUC becomes its detection threshold.

Variability (R1.2, R2.9-R2.11). With --retrain (the default, used for the paper) every
seed retrains the TCN-AE on the benign training block (train_tcn, scaler fit on train
only) and refits the four baselines with that seed, and the same seed draws the
injection. Seeds therefore vary the whole detector stack, not only the injection noise.
--no-retrain keeps the earlier mode: the published TCN-AE and split are loaded from
results/model, the baselines are fit once with cfg["seed"], and seeds vary only the
injection draw.

Per seed: AUC per detector x attack x severity and the threshold s@AUC>=target by linear
interpolation between the grid points around the first crossing (right-censored,
"never", when the target is not reached within the grid). Reported: the seed-mean AUC
curve, per-detector median [min, max] of the per-seed thresholds, and for each attack the
per-seed rank of each detector by threshold, the fraction of seeds in which each detector
is the most / least sensitive, pairwise win fractions and Kendall's W of rank agreement
across seeds.

s = 0 is an identity check, not a control experiment: the injected matrix equals the
benign one, so every AUC must be exactly 0.5 (asserted). The benign-to-benign control
that R2.9 asks for is a separate experiment (phase13).

The covert column transplants timing rows from a different capture (CCA-plaintext) into
the benign capture, so its AUC mixes the attack with a capture-of-origin difference. It
is kept and marked "cross_capture_transplant_confounded": true, and excluded from the
ranking; the within-capture covert sweep (phase6d) replaces it.

Run (paper):   python -m experiments.phase8_doseresponse
Old mode:      python -m experiments.phase8_doseresponse --no-retrain
Smoke test:    python -m experiments.phase8_doseresponse --seeds 42 1
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy import stats as st

from src.config import ensure_dir, load_config
from src.eval.heldout import ATTACKS, covert_timing_pool, inject, normal_raw
from src.eval.runner import load_model, load_split, partition_errors
from src.eval.scores import ScoreLog
from src.eval.stats import auc as mw_auc
from src.models.baselines import all_detectors
from src.models.train import seed_everything, train_tcn
from src.provenance import provenance

FILES = ["Normal-traffic", "Falsifying-in-chiller", "Modifying-in-chiller",
         "CCA-plaintext", "CCA-hash", "CCA-encryption"]
DEFAULT_GRID = [0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.75, 1.0]
TARGET_AUC = 0.9
DETECTORS = ["PCA", "IsolationForest", "OCSVM", "DenseAE", "TCN-AE"]
PHYSICAL = ("falsifying", "modifying")          # need a running chiller (power > 0)
CONFOUNDED = {"covert"}                          # cross-capture timing transplant


# --------------------------------------------------------------------------- thresholds
def detection_threshold(sev: list[float], auc: list[float], target: float) -> float | None:
    """Smallest severity at which the curve first reaches `target`, by linear
    interpolation between the two grid points around the first crossing. None = the
    target is never reached within the grid (right-censored)."""
    if len(sev) and auc[0] >= target:          # already at/above target at the first point
        return float(sev[0])
    for i in range(1, len(sev)):
        if auc[i] >= target:                   # first crossing: auc[i-1] < target <= auc[i]
            a0, a1 = auc[i - 1], auc[i]
            f = (target - a0) / (a1 - a0)
            return round(float(sev[i - 1] + f * (sev[i] - sev[i - 1])), 4)
    return None


def _fmt(t: float | None) -> str:
    return "never" if t is None else f"{t:.3f}"


def threshold_summary(thr: list[float | None]) -> dict:
    """Median [min, max] over seeds; censored values ("never") sort above every finite
    threshold, so a statistic that lands on a censored seed is itself "never" (null)."""
    v = np.array([np.inf if t is None else t for t in thr], float)
    v_sorted = np.sort(v)
    n = len(v)
    # median without inf arithmetic: with an even count and the upper middle censored
    # the median is censored too
    if n % 2:
        med = v_sorted[n // 2]
    else:
        lo_mid, hi_mid = v_sorted[n // 2 - 1], v_sorted[n // 2]
        med = np.inf if not np.isfinite(hi_mid) else 0.5 * (lo_mid + hi_mid)
    conv = lambda x: None if not np.isfinite(x) else round(float(x), 4)
    out = {"median": conv(med), "min": conv(v_sorted[0]), "max": conv(v_sorted[-1]),
           "n_censored": int(np.isinf(v).sum()), "n_seeds": n}
    out["display"] = f"{_fmt(out['median'])} [{_fmt(out['min'])}, {_fmt(out['max'])}]"
    return out


# ------------------------------------------------------------------------------ ranking
def kendall_w(R: np.ndarray) -> tuple[float, float, float]:
    """Kendall's coefficient of concordance for an (m raters x n objects) matrix of
    ranks (ties as average ranks), with the standard tie correction. Returns
    (W, chi2 = m (n-1) W, p from chi2 with n-1 df)."""
    m, n = R.shape
    if m < 2 or n < 2:
        return float("nan"), float("nan"), float("nan")
    Rj = R.sum(axis=0)
    S = float(((Rj - Rj.mean()) ** 2).sum())
    T = 0.0
    for row in R:
        _, counts = np.unique(row, return_counts=True)
        T += float((counts ** 3 - counts).sum())
    den = m ** 2 * (n ** 3 - n) - m * T
    if den <= 0:
        return float("nan"), float("nan"), float("nan")
    W = 12.0 * S / den
    chi2 = m * (n - 1) * W
    return float(W), float(chi2), float(st.chi2.sf(chi2, n - 1))


def ranking(names: list[str], thr_per_seed: dict[str, list[float | None]]) -> dict:
    """Per-seed ranks by detection threshold (1 = most sensitive = smallest threshold;
    censored thresholds tie for last; ties get average ranks)."""
    m = len(thr_per_seed[names[0]])
    T = np.array([[np.inf if thr_per_seed[d][k] is None else thr_per_seed[d][k]
                   for d in names] for k in range(m)], float)          # (seeds, dets)
    R = np.vstack([st.rankdata(row, method="average") for row in T])
    most = {d: 0.0 for d in names}
    least = {d: 0.0 for d in names}
    all_cens = 0
    for row in T:
        fin = np.isfinite(row)
        if fin.any():                     # most sensitive: smallest finite threshold
            w = np.flatnonzero(row == row[fin].min())
            for j in w:
                most[names[j]] += 1.0 / len(w)
        else:
            all_cens += 1
        w = np.flatnonzero(row == row.max())   # least sensitive: largest (censored = inf)
        for j in w:
            least[names[j]] += 1.0 / len(w)
    W, chi2, p = kendall_w(R)
    wins = {a: {b: round(float(np.mean(T[:, i] < T[:, j])), 4)
                for j, b in enumerate(names) if b != a} for i, a in enumerate(names)}
    nan_none = lambda x, nd=4: None if np.isnan(x) else round(float(x), nd)
    return {
        "rank_per_seed": {d: R[:, j].tolist() for j, d in enumerate(names)},
        "mean_rank": {d: round(float(R[:, j].mean()), 4) for j, d in enumerate(names)},
        "median_rank": {d: float(np.median(R[:, j])) for j, d in enumerate(names)},
        "min_rank": {d: float(R[:, j].min()) for j, d in enumerate(names)},
        "max_rank": {d: float(R[:, j].max()) for j, d in enumerate(names)},
        "frac_most_sensitive": {d: round(most[d] / m, 4) for d in names},
        "frac_least_sensitive": {d: round(least[d] / m, 4) for d in names},
        "pairwise_more_sensitive_frac": wins,
        "n_seeds_all_censored": all_cens,
        "kendall_w": nan_none(W),
        "kendall_w_chi2": nan_none(chi2),
        "kendall_w_p": None if np.isnan(p) else float(p),
        "n_seeds": m, "n_detectors": len(names),
        "rules": ("rank 1 = smallest s@AUC target; censored ('never') thresholds tie for "
                  "last; ties take average ranks; most/least-sensitive credit is split "
                  "equally among tied detectors; a seed in which every detector is "
                  "censored gives no most-sensitive credit; pairwise fraction = share of "
                  "seeds with a strictly smaller threshold (censored = +inf); Kendall's W "
                  "with tie correction, chi2 = m(n-1)W on n-1 df"),
    }


# --------------------------------------------------------------------------- the sweep
def build_stack(cfg: dict, seed: int, retrain: bool, stems: list[str], fixed: dict | None):
    """Return (model, scaler, columns, train_idx, test_idx, detectors) for one seed."""
    if not retrain:
        return (fixed["model"], fixed["scaler"], fixed["columns"], fixed["train"],
                fixed["test"], fixed["dets"])
    model, scaler, columns, (tr, _ca, te) = train_tcn(cfg, seed, "Normal-traffic", stems)
    Xs = scaler.transform(normal_raw(cfg, columns))
    dets = all_detectors(seed)
    for d in dets.values():
        d.fit(Xs[tr])
    return model, scaler, columns, np.asarray(tr), np.asarray(te), dets


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--seeds", type=int, nargs="*", default=None,
                    help="default cfg['seeds']; with --retrain a seed sets the TCN-AE "
                         "training, the baseline fits and the injection draw")
    ap.add_argument("--grid", type=float, nargs="*", default=DEFAULT_GRID)
    ap.add_argument("--attacks", nargs="*", default=ATTACKS, choices=ATTACKS)
    ap.add_argument("--target-auc", type=float, default=TARGET_AUC)
    ap.add_argument("--retrain", action=argparse.BooleanOptionalAction, default=True,
                    help="retrain the TCN-AE and refit the baselines per seed (default); "
                         "--no-retrain reuses the published model (seeds vary only the "
                         "injection draw)")
    ap.add_argument("--out", default=None, help="JSON path (default results/<phase>.json)")
    args = ap.parse_args()

    cfg = load_config(args.config) if args.config else load_config()
    seeds = list(args.seeds) if args.seeds else list(cfg["seeds"])
    grid = [float(s) for s in args.grid]
    if any(b <= a for a, b in zip(grid, grid[1:])):
        raise SystemExit("--grid must be strictly increasing")
    phase = "phase8_doseresponse" if args.retrain else "phase8_doseresponse_fixedmodel"
    protocol = "retrain" if args.retrain else "fixed_model"
    L = cfg["model"]["seq_len"]
    proc = cfg["paths"]["processed_dir"]
    stems = [s for s in FILES if (Path(proc) / f"{s}.labeled.parquet").exists()]
    cov = covert_timing_pool(cfg)

    fixed = None
    if not args.retrain:
        seed_everything(cfg["seed"])      # pins torch threads + deterministic kernels
        model, scaler, columns = load_model(cfg)
        split = load_split(cfg)
        tr, te = np.array(split["train"]), np.array(split["test"])
        dets = all_detectors(cfg["seed"])
        Xs = scaler.transform(normal_raw(cfg, columns))
        for d in dets.values():
            d.fit(Xs[tr])
        fixed = {"model": model, "scaler": scaler, "columns": columns, "train": tr,
                 "test": te, "dets": dets}

    names = list(DETECTORS)
    log = ScoreLog(phase)
    # auc[a][det] -> (n_seeds, n_grid)
    auc = {a: {d: np.full((len(seeds), len(grid)), np.nan) for d in names} for a in args.attacks}
    n_win = {a: [] for a in args.attacks}
    s0 = {a: {"max_abs_diff_std": [], "auc": {d: [] for d in names}} for a in args.attacks}
    split_sizes, columns_seen, seed_time = [], None, []
    print(f"phase8 mode={protocol}  seeds={seeds}\nseverity grid: {grid}\n", flush=True)

    for k, seed in enumerate(seeds):
        t0 = time.perf_counter()
        model, scaler, columns, tr, te, dets = build_stack(cfg, seed, args.retrain, stems, fixed)
        if columns_seen is None:
            columns_seen = list(columns)
        elif list(columns) != columns_seen:
            raise RuntimeError("feature columns changed between seeds")
        ix = {c: i for i, c in enumerate(columns)}
        Xn_raw = normal_raw(cfg, columns)
        Xn = scaler.transform(Xn_raw)
        E_neg_full, widx_full = partition_errors(Xn, model, te, L)
        split_sizes.append({"seed": seed, "train": int(len(tr)), "test": int(len(te)),
                            "test_scorable_windows": int(len(widx_full))})

        for a in args.attacks:
            keep = np.ones(len(widx_full), bool)
            if a in PHYSICAL:
                p = Xn_raw[widx_full, ix["power"]]
                keep = (~np.isnan(p)) & (p > 0)
            widx = widx_full[keep]
            n_win[a].append(int(len(widx)))
            if len(widx) < 5:
                continue
            y = np.r_[np.zeros(len(widx)), np.ones(len(widx))].astype(np.int8)
            # benign scores on exactly the rows (and batch shape) the positives use, as
            # phase10 does: a row's score from a batched BLAS/MKL call can differ in the
            # last bit with the batch size, which would break the exact s=0 identity check
            neg_scores = {n: det.score(Xn[widx]) for n, det in dets.items()}
            neg_scores["TCN-AE"] = E_neg_full.sum(1)[keep]
            for si, s in enumerate(grid):
                # the same seed draws the injection at every severity (common random
                # numbers), exactly as phase10 does, so overlapping cells coincide
                rng = np.random.default_rng(seed)
                Xi = scaler.transform(inject(a, Xn_raw.copy(), columns, rng, cov, severity=s))
                E_pos, widx_pos = partition_errors(Xi, model, te, L)
                assert np.array_equal(widx_pos, widx_full)
                pos_scores = {n: det.score(Xi[widx]) for n, det in dets.items()}
                pos_scores["TCN-AE"] = E_pos.sum(1)[keep]
                for d in names:
                    sc = np.r_[neg_scores[d], pos_scores[d]]
                    auc[a][d][k, si] = mw_auc(y, sc)
                    log.add(detector=d, y=y, score=sc, window_idx=np.r_[widx, widx],
                            seed=seed, attack=a, severity=s, protocol=protocol,
                            feature_set="all", capture="Normal-traffic")
                if s == 0.0:
                    diff = float(np.max(np.abs(Xi[te] - Xn[te]))) if len(te) else 0.0
                    s0[a]["max_abs_diff_std"].append(diff)
                    for d in names:
                        s0[a]["auc"][d].append(float(auc[a][d][k, si]))
                    bad = {d: auc[a][d][k, si] for d in names if auc[a][d][k, si] != 0.5}
                    assert not bad, (f"s=0 identity check failed (seed {seed}, {a}): AUC "
                                     f"{bad}, max |Xi-Xn| on test = {diff:g}")
        seed_time.append(time.perf_counter() - t0)
        print(f"seed {seed}: done in {seed_time[-1]:.1f} s  "
              f"(scorable test windows {len(widx_full)})", flush=True)

    # ------------------------------------------------------------------ aggregate
    out: dict = {
        "phase": phase, "mode": protocol, "retrain": bool(args.retrain),
        "grid": grid, "seeds": seeds, "target_auc": args.target_auc, "detectors": names,
        "seed_role": ("training seed of the TCN-AE and the baselines, and injection draw"
                      if args.retrain else
                      "injection draw only (published TCN-AE; baselines fit once with "
                      f"seed {cfg['seed']})"),
        "threshold_rule": ("s@AUC>=target: linear interpolation between the grid points "
                           "around the FIRST crossing of the target; null = never reached "
                           "within the grid (right-censored)"),
        "auc_estimator": "Mann-Whitney ROC-AUC (ties count 1/2), src/eval/stats.py:auc",
        "negatives": ("held-out benign test windows whose 16-step context lies within one "
                      "test block; physical attacks keep only chiller-on windows (power>0); "
                      "positives are the same windows after injection"),
        "n_features": len(columns_seen),
        "split_sizes_per_seed": split_sizes,
        "attacks": {}, "ranking": {},
    }
    for a in args.attacks:
        if not np.isfinite(auc[a]["TCN-AE"]).all():
            out["attacks"][a] = {"n_windows": int(n_win[a][0]) if n_win[a] else 0,
                                 "n_windows_per_seed": n_win[a],
                                 "skipped": "fewer than 5 scorable windows in some seed"}
            continue
        A = auc[a]
        mean_curve = {d: [round(float(v), 4) for v in A[d].mean(0)] for d in names}
        thr_seed = {d: [detection_threshold(grid, list(A[d][k]), args.target_auc)
                        for k in range(len(seeds))] for d in names}
        entry = {
            "n_windows": int(n_win[a][0]),
            "n_windows_per_seed": n_win[a],
            "cross_capture_transplant_confounded": a in CONFOUNDED,
            "in_ranking_table": a not in CONFOUNDED,
            # seed-mean AUC per severity (key read by make_audit_figures)
            "auc_by_severity": mean_curve,
            "auc_per_seed": {d: [[round(float(v), 6) for v in row] for row in A[d]]
                             for d in names},
            "auc_sd_by_severity": {d: [round(float(v), 4) for v in
                                       (A[d].std(0, ddof=1) if len(seeds) > 1
                                        else np.zeros(len(grid)))] for d in names},
            "auc_min_by_severity": {d: [round(float(v), 4) for v in A[d].min(0)] for d in names},
            "auc_max_by_severity": {d: [round(float(v), 4) for v in A[d].max(0)] for d in names},
            # threshold of the SEED-MEAN curve (key read by verify_paper_numbers)
            "detection_threshold": {d: detection_threshold(grid, mean_curve[d], args.target_auc)
                                    for d in names},
            "detection_threshold_definition": "threshold of the seed-mean AUC curve",
            "threshold_per_seed": thr_seed,
            "threshold_summary": {d: threshold_summary(thr_seed[d]) for d in names},
        }
        if 0.0 in grid:
            entry["s0_identity"] = {
                "all_auc_exactly_0.5": all(v == 0.5 for d in names for v in s0[a]["auc"][d]),
                "max_abs_diff_std_per_seed": s0[a]["max_abs_diff_std"],
                "note": ("identity check: at s=0 the injected matrix equals the benign one, "
                         "so AUC = 0.5 holds by construction; it tests the harness, not "
                         "the detectors"),
            }
        if a in CONFOUNDED:
            entry["confound_note"] = (
                "covert rows are transplanted from the CCA-plaintext capture into the "
                "benign capture, so the AUC mixes the attack with a capture-of-origin "
                "difference; excluded from the ranking (see phase6d within-capture sweep)")
        out["attacks"][a] = entry
        if a not in CONFOUNDED:
            out["ranking"][a] = ranking(names, thr_seed)

    # ------------------------------------------------------------------ report
    for a, e in out["attacks"].items():
        if "skipped" in e:
            print(f"--- {a}: skipped ({e['skipped']})")
            continue
        flag = "  [cross-capture transplant: confounded, not ranked]" if a in CONFOUNDED else ""
        print(f"\n--- {a}  (n={e['n_windows']} windows, {len(seeds)} seeds){flag}")
        print(f"{'detector':16s} " + " ".join(f"{s:>6g}" for s in grid)
              + f"   s@AUC{args.target_auc}: median [min, max]")
        for d in names:
            print(f"{d:16s} " + " ".join(f"{v:6.3f}" for v in e["auc_by_severity"][d])
                  + f"   {e['threshold_summary'][d]['display']}")
        if a in out["ranking"]:
            r = out["ranking"][a]
            print("  mean rank: " + ", ".join(f"{d} {r['mean_rank'][d]:.2f}" for d in names))
            print("  most sensitive (share of seeds): "
                  + ", ".join(f"{d} {r['frac_most_sensitive'][d]:.2f}" for d in names))
            print("  least sensitive (share of seeds): "
                  + ", ".join(f"{d} {r['frac_least_sensitive'][d]:.2f}" for d in names))
            print(f"  Kendall's W = {r['kendall_w']}  (chi2 = {r['kendall_w_chi2']}, "
                  f"p = {r['kendall_w_p']})")
    print(f"\nwall time per seed: mean {np.mean(seed_time):.1f} s "
          f"(min {np.min(seed_time):.1f}, max {np.max(seed_time):.1f})")

    out["provenance"] = provenance(cfg)
    res_dir = ensure_dir(cfg["paths"]["results_dir"])
    dst = Path(args.out) if args.out else Path(res_dir) / f"{phase}.json"
    with open(dst, "w") as f:
        json.dump(out, f, indent=2)
    sp = log.save(res_dir)
    print(f"wrote {dst}\nwrote {sp}")


if __name__ == "__main__":
    main()
