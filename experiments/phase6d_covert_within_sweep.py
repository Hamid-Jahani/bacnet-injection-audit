"""Phase 6d: within-capture covert severity sweep (replaces the cross-capture covert column).

The cross-capture covert dose curve (phase8) interpolates Normal-capture timing rows toward
CCA-plaintext covert rows; the two captures differ in benign timing too, so its AUC mixes
attack signal with capture of origin. Here every quantity stays inside one covert capture:

  * Split, scaler and detectors are exactly those of phase6b v2 (benign segment cut by
    time_blocks into train / calib / test chunks; Standardizer on benign-train timing;
    the four baselines and a TCN-AE (latent_for(5) = 2) fit on benign train, the TCN
    early-stopped on calib; guard band around the covert/benign label boundary).
  * Positives are the capture's own benign TEST windows with their five period-relative
    timing columns interpolated toward timing rows drawn (seeded) from the covert rows of
    the SAME capture:  Y + s (pool - Y),  s in GRID  (src/attacks/inject.inject_covert).
  * The whole test chunks are injected, so the TCN's 16-window context carries the
    injection (as in phase8); baselines score the same target windows row by row.
  * Paired design: the AUC compares each injected window with its own original, per
    detector and per seed (detector fit and injection draw both use the seed; the same
    pool draws are reused at every s -- common random numbers). s = 0 is the identity
    check and gives AUC 0.5 exactly.
  * Detection threshold: smallest s at which the AUC reaches TARGET_AUC, by linear
    interpolation on the grid; "not reached" within the grid is reported as censored
    (None, censored = true).

Per-window scores: results/scores/phase6d_covert_within_sweep.parquet (severity = s;
y = 0 original, 1 injected; window_idx = row of the capture's labeled parquet).

Run: python -m experiments.phase6d_covert_within_sweep [--seeds ...] [--grid ...]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from experiments.phase6b_covert_within import (CCA_FILES, DETN, GUARD, TCN, _r, fit_baselines,
                                               fit_capture_tcn, load_capture, scorable,
                                               summarize, tcn_scores)
from src.attacks.inject import inject_covert
from src.config import ensure_dir, load_config
from src.eval.heldout import TIMING_COLS
from src.eval.scores import ScoreLog
from src.eval.stats import auc
from src.models.train import latent_for, seed_everything
from src.provenance import provenance

DEFAULT_GRID = [0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0]
TARGET_AUC = 0.9
PHASE = "phase6d_covert_within_sweep"


def detection_threshold(grid: list[float], curve: list[float], target: float) -> float | None:
    """Smallest severity at which `curve` reaches `target` (linear interpolation between
    grid points); None when the target is not reached within the grid (censored)."""
    for i, a in enumerate(curve):
        if a >= target:
            if i == 0:
                return float(grid[0])
            a0 = curve[i - 1]
            return float(grid[i - 1] + (target - a0) / (a - a0) * (grid[i] - grid[i - 1]))
    return None


def censored_median(vals: list[float | None]) -> float | None:
    """Median of thresholds where censored values (None) count as +inf; None if the
    median itself falls on a censored value."""
    v = np.sort(np.array([np.inf if x is None else x for x in vals], float))
    n = len(v)
    mid = v[(n - 1) // 2: n // 2 + 1]
    return None if not np.all(np.isfinite(mid)) else float(mid.mean())


def threshold_summary(grid, per_seed_curves: list[list[float]], target: float) -> dict:
    per_seed = [detection_threshold(grid, c, target) for c in per_seed_curves]
    mean_curve = list(np.mean(per_seed_curves, axis=0))
    t = detection_threshold(grid, mean_curve, target)
    return {"mean_curve": _r(t, 4), "censored": t is None,
            "per_seed": [_r(x, 4) for x in per_seed],
            "n_censored": int(sum(x is None for x in per_seed)),
            "median_over_seeds": _r(censored_median(per_seed), 4)}


def capture_sweep(stem: str, cfg: dict, seeds: list[int], grid: list[float], target: float,
                  guard: int, log: ScoreLog) -> dict | None:
    cs = load_capture(stem, cfg, guard)
    if cs is None:
        print(f"skip {stem}: missing or too few windows")
        return None
    L = cfg["model"]["seq_len"]
    lat = latent_for(len(TIMING_COLS), cfg["model"]["latent_dim"])
    ben_w, _ = scorable(cs, L)
    pool = cs.raw[cs.covert]
    pool = pool[np.all(np.isfinite(pool), axis=1)]     # NaN pool rows would perturb s = 0
    n = len(ben_w)
    y = np.r_[np.zeros(n, int), np.ones(n, int)]
    wpair = np.r_[ben_w, ben_w]
    print(f"{stem}: {n} benign test windows scored ({len(cs.test)} in test chunks), "
          f"covert pool {len(pool)} rows", flush=True)

    curves = {d: [] for d in DETN}           # [seed][s]
    for seed in seeds:
        t0 = time.perf_counter()
        dets = fit_baselines(cs, seed)
        model = fit_capture_tcn(cs, cfg, seed, lat)
        orig = {name: det.score(cs.Xs[ben_w]) for name, det in dets.items()}
        orig[TCN] = tcn_scores(model, cs.Xs, cs.vmap, cs.test, L, ben_w)
        row = {d: [] for d in DETN}
        for s in grid:
            rng = np.random.default_rng(seed)          # same pool draws at every s
            Xi_raw = cs.raw.copy()
            Xi_raw[cs.test] = inject_covert(cs.raw[cs.test], TIMING_COLS, rng, pool,
                                            TIMING_COLS, severity=s)[0]
            Xi = cs.scaler.transform(Xi_raw)
            inj = {name: det.score(Xi[ben_w]) for name, det in dets.items()}
            inj[TCN] = tcn_scores(model, Xi, cs.vmap, cs.test, L, ben_w)
            for d in DETN:
                sc = np.r_[orig[d], inj[d]].astype(float)
                if not np.all(np.isfinite(sc)):
                    raise RuntimeError(f"{stem} seed {seed} s={s} {d}: non-finite scores")
                row[d].append(auc(y, sc))
                if s == 0.0 and row[d][-1] != 0.5:
                    raise RuntimeError(f"s=0 identity check failed ({stem}, seed {seed}, {d}): "
                                       f"AUC {row[d][-1]}")
                log.add(detector=d, y=y, score=sc, window_idx=wpair, seed=seed,
                        attack="covert", severity=float(s), protocol="within_capture_sweep",
                        feature_set="timing5", capture=stem)
        for d in DETN:
            curves[d].append(row[d])
        print(f"  seed {seed:>3d} ({time.perf_counter() - t0:.1f}s) s=1: " +
              " ".join(f"{d}={row[d][-1]:.3f}" for d in DETN), flush=True)

    out = {"n_windows": int(n), "n_test_chunk_windows": int(len(cs.test)),
           "n_pool": int(len(pool)),
           "n_pool_unique_rows": int(len(np.unique(pool, axis=0))),
           "pool_share_placeholder": _r(np.mean(np.all(pool == 0, axis=1)), 4),
           "benign_test_share_placeholder": _r(np.mean(np.all(cs.raw[ben_w] == 0, axis=1)), 4),
           "auc_by_severity": {}, "auc_ci_lo": {}, "auc_ci_hi": {},
           "auc_per_seed": {}, "detection_threshold": {}}
    for d in DETN:
        per_s = [summarize([c[j] for c in curves[d]]) for j in range(len(grid))]
        out["auc_by_severity"][d] = [p["mean"] for p in per_s]
        out["auc_ci_lo"][d] = [p["ci_lo"] for p in per_s]
        out["auc_ci_hi"][d] = [p["ci_hi"] for p in per_s]
        out["auc_per_seed"][d] = [[_r(v) for v in c] for c in curves[d]]
        out["detection_threshold"][d] = threshold_summary(grid, curves[d], target)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default=None)
    ap.add_argument("--seeds", type=int, nargs="*", default=None, help="default: cfg['seeds']")
    ap.add_argument("--grid", type=float, nargs="*", default=DEFAULT_GRID)
    ap.add_argument("--target-auc", type=float, default=TARGET_AUC)
    ap.add_argument("--captures", nargs="*", default=CCA_FILES)
    ap.add_argument("--guard", type=int, default=GUARD)
    args = ap.parse_args()
    cfg = load_config(args.config) if args.config else load_config()
    seeds = args.seeds if args.seeds else list(cfg["seeds"])
    grid = sorted(args.grid)
    seed_everything(seeds[0])
    t_start = time.perf_counter()

    log = ScoreLog(PHASE)
    per_capture = {}
    for stem in args.captures:
        r = capture_sweep(stem, cfg, seeds, grid, args.target_auc, args.guard, log)
        if r is not None:
            per_capture[stem] = r

    # mean over captures: per seed, average the capture curves, then summarize over seeds
    mean_cap = {"auc_by_severity": {}, "auc_ci_lo": {}, "auc_ci_hi": {}, "detection_threshold": {}}
    if per_capture:
        for d in DETN:
            cs_curves = np.mean([v["auc_per_seed"][d] for v in per_capture.values()], axis=0)
            per_s = [summarize(list(cs_curves[:, j])) for j in range(len(grid))]
            mean_cap["auc_by_severity"][d] = [p["mean"] for p in per_s]
            mean_cap["auc_ci_lo"][d] = [p["ci_lo"] for p in per_s]
            mean_cap["auc_ci_hi"][d] = [p["ci_hi"] for p in per_s]
            mean_cap["detection_threshold"][d] = threshold_summary(grid, cs_curves.tolist(),
                                                                   args.target_auc)

    for stem, v in list(per_capture.items()) + [("MEAN over captures", mean_cap)]:
        print(f"\n--- {stem}" + (f" (n={v['n_windows']} paired windows)" if "n_windows" in v else ""))
        print(f"{'detector':16s} " + " ".join(f"{s:>6g}" for s in grid) + f"  {'s@AUC' + str(args.target_auc):>10s}")
        for d in DETN:
            t = v["detection_threshold"][d]
            ts = f"{t['mean_curve']:.3f}" if t["mean_curve"] is not None else "censored"
            print(f"{d:16s} " + " ".join(f"{a:6.3f}" for a in v["auc_by_severity"][d]) +
                  f"  {ts:>10s} (censored seeds {t['n_censored']}/{len(seeds)})")

    res = ensure_dir(cfg["paths"]["results_dir"])
    out = {"design": "within-capture paired severity sweep: benign test windows of each covert "
                     "capture interpolated toward that capture's own covert timing rows",
           "grid": grid, "seeds": seeds, "target_auc": args.target_auc, "detectors": DETN,
           "timing_cols": TIMING_COLS, "guard_band": args.guard,
           "tcn_latent": latent_for(len(TIMING_COLS), cfg["model"]["latent_dim"]),
           "per_capture": per_capture, "mean_over_captures": mean_cap,
           "provenance": provenance(cfg)}
    dst = Path(res) / f"{PHASE}.json"
    with open(dst, "w") as f:
        json.dump(out, f, indent=2)
    sp = log.save(res)
    print(f"\nsaved {dst}\nsaved {sp}\nwall time {time.perf_counter() - t_start:.1f}s")


if __name__ == "__main__":
    main()
