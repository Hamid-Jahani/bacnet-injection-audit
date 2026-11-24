"""Phase 13: benign-to-benign controls of comparable magnitude (R2.9, and the P2
capture-of-origin control for the cross-capture covert transplant).

The s = 0 point of the dose-response sweep is an identity check (the window is
unchanged), not a negative control. A real control perturbs benign windows with OTHER
BENIGN data of comparable size, through the same channels the attack touches, and asks
whether the detectors flag that too. Every control below is scored exactly like phase 8:
paired ROC-AUC on the within-block Normal test windows (chiller-on windows only for the
physical families), perturbed copy vs original, for the four baselines (refit per seed on
the benign train block) and the TCN-AE (published model; --retrain-tcn refits it per seed).

  (a) covert benign-row transplant. Normal test windows' period-relative timing is
      interpolated toward rows drawn from the BENIGN segment of each covert capture
      (heldout.covert_timing_pool(..., segment="normal")) over the phase-8 grid, next to
      the same transplant from that capture's COVERT segment. Benign rows carry no covert
      channel, so whatever AUC they reach is capture of origin; the difference
      covert - benign at equal severity is the covert signal the cross-capture transplant
      can claim. inject() draws pool rows i.i.d., so consecutive windows get unrelated
      timing; a temporal detector (TCN-AE) flags that incoherence whatever the rows hold.
      A sensitivity run at the largest severity therefore also transplants a contiguous,
      time-ordered block of pool rows (block_draw_sensitivity; not a D_max candidate).
  (b) physical donor substitution. chw_supply_temp of each chiller-on Normal test window
      is replaced with that of a benign train/calibration chiller-on window whose supply
      temperature differs by 4-5 degC if one exists, else the largest available difference;
      derived features are recomputed (substitute_features(..., recompute="falsifying")).
      Donor rules: "matched" (|delta| in [4,5], else max |delta|), "raise" (delta in [4,5],
      else max delta, the attack's direction) and "ge4" (any delta >= 4, else max delta; a
      donor-diversity sensitivity). Donor diversity and the realised delta are reported. For
      the modifying attack the benign support of a pump-off chiller-on window is checked;
      with none, no donor exists.
  (c) lag substitution. The attacked channels (falsifying: chw_supply_temp + derived;
      modifying: both pump statuses + pump_flow_violation; covert: the five timing
      columns) are replaced with the same channels k windows earlier, k in 1..128. For
      the physical families a STATE-MATCHED variant is also run: a window whose lag donor
      is in the other chiller state (running vs off) keeps its own channels. Without it,
      long lags copy chiller-off values (pump off, warm supply water) into running-chiller
      windows, which recreates the attack signature itself (e.g. condenser pump off while
      the chiller runs) rather than benign variability.

Every control records the Mahalanobis displacement D of the perturbed windows from their
originals (src/eval/effect_size.py, the same metric as phase 14), so attacks and controls
share one AUC-vs-D axis. Per family the script reports D_max (the largest median D any
STATE-CONSISTENT benign control reaches; for the physical families a control is
state-consistent when no scored window receives a donor in the other chiller state), the
severity s_eq at which the attack's median D equals D_max (the attack is then rerun at
exactly s_eq), and the control AUC at D_max vs the attack AUC at s_eq, with seed-level and
hierarchical-bootstrap CIs of the paired difference. The same analysis over ALL controls
(state-inconsistent ones included, the literal lag rule) is kept under "all_controls".

ScoreLog: `capture` is always the Normal capture (every scored window is a Normal window);
the control configuration, including the source capture of transplanted rows, is in
`protocol` (e.g. transplant_benign:CCA-hash, donor_matched, lag_k128, lag_matched_k128,
attack, attack_at_s_eq).

Run: python -m experiments.phase13_benign_controls [--seeds 42 1] [--grid ...]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl

from experiments.phase14_effect_size import (DETECTORS, NORMAL, PHASE8_GRID, PHYSICAL,
                                             Context, Scorer, load_context, log_pair,
                                             paired_auc, r4, seed_mean)
from src.attacks.inject import substitute_features
from src.config import ensure_dir, load_config
from src.eval import effect_size as es
from src.eval.heldout import (ATTACKS, COVERT_CAPTURES, COVERT_POOL_CAPTURE, TIMING_COLS,
                              covert_timing_pool, inject)
from src.eval.scores import ScoreLog
from src.eval.stats import auc, hierarchical_bootstrap_diff, seed_tci
from src.models.dataset import load_labeled
from src.provenance import provenance

LAGS = [1, 2, 4, 8, 16, 32, 64, 128]
CHANNELS = {"falsifying": (["chw_supply_temp"], "falsifying"),
            "modifying": (["pump_status", "condenser_pump_status"], "modifying"),
            "covert": (list(TIMING_COLS), None)}
FALSIFY_RANGE = (4.0, 5.0)      # documented falsifying offset, degC


# ============================================================================ helpers
def reference_covert_pool(cfg: dict) -> np.ndarray:
    """Independent restatement of the covert_timing_pool default (genuine covert windows of
    COVERT_POOL_CAPTURE whose timing look-back is non-empty and starts inside a covert
    window), via an as-of join instead of index arithmetic; asserted equal below."""
    cca = load_labeled(COVERT_POOL_CAPTURE, cfg["paths"]["processed_dir"]).sort("_window_start")
    lab = cca.select(pl.col("_window_start").cast(pl.Float64).alias("_t"),
                     pl.col("attack_type").alias("_ctx_type"))
    x = (cca.filter(pl.col("_timing_ctx_start").is_not_nan())
         .with_columns(pl.col("_timing_ctx_start").cast(pl.Float64))
         .sort("_timing_ctx_start")
         .join_asof(lab, left_on="_timing_ctx_start", right_on="_t", strategy="backward")
         .filter((pl.col("attack_type") == "covert") & (pl.col("_ctx_type") == "covert"))
         .sort("_window_start"))
    return x.select(TIMING_COLS).to_numpy()


class Runner:
    """Scores perturbed copies of the Normal capture for every seed and keeps the paired
    scores so differences can be bootstrapped later."""

    def __init__(self, ctx: Context, scorers: dict, seeds: list[int], log: ScoreLog,
                 dlog: ScoreLog):
        self.ctx, self.scorers, self.seeds, self.log, self.dlog = ctx, scorers, seeds, log, dlog
        self.store: dict = {}
        self.results: dict = {}

    def evaluate(self, key: str, family: str, make, **keys) -> dict:
        """make(seed) -> perturbed raw Normal matrix. Returns per-seed AUCs and D.
        Each key is evaluated (and logged) once; a repeated key returns the stored result."""
        if key in self.results:
            return self.results[key]
        ctx = self.ctx
        mask, rows = ctx.mask(family), ctx.rows(family)
        res = {"auc": {d: [] for d in DETECTORS}, "D_median": [], "D_q25": [], "D_q75": [],
               "D_mean": [], "D_max": [], "frac_changed": []}
        self.store[key] = {}
        for seed in self.seeds:
            Xp = make(seed)
            Zp = ctx.scaler.transform(Xp)
            D = es.mahalanobis_displacement(ctx.Z[rows], Zp[rows], ctx.P)
            sm = es.summarize(D)
            res["D_median"].append(sm["median"]); res["D_q25"].append(sm["q25"])
            res["D_q75"].append(sm["q75"]); res["D_max"].append(sm["max"])
            res["D_mean"].append(sm["mean"])
            res["frac_changed"].append(r4(np.mean(D > 1e-9)))
            sc = self.scorers[seed]
            pos = sc.score(Zp)
            for d in DETECTORS:
                res["auc"][d].append(round(paired_auc(sc.neg[d], pos[d], mask), 6))
            log_pair(self.log, sc, pos, mask, attack=family, feature_set="all", **keys)
            self.dlog.add(detector="mahalanobis_D", y=np.ones(len(rows)), score=D,
                          window_idx=rows, seed=seed, attack=family, feature_set="all",
                          capture=NORMAL, **keys)
            n = int(mask.sum())
            y = np.r_[np.zeros(n), np.ones(n)]
            self.store[key][seed] = {d: (y, np.r_[sc.neg[d][mask], pos[d][mask]]) for d in DETECTORS}
        res["auc_mean"] = {d: seed_mean(v) for d, v in res["auc"].items()}
        res["D_median_mean"] = seed_mean(res["D_median"])
        res["D_mean_mean"] = seed_mean(res["D_mean"])
        res["D_max_window"] = r4(max(res["D_max"]))
        self.results[key] = res
        return res

    def curve(self, key: str, family: str, grid: list[float], make_s, **keys) -> dict:
        """evaluate() over a severity grid; make_s(s, seed) -> perturbed raw matrix."""
        cur = {"severity": list(grid), "auc": {d: [] for d in DETECTORS},
               "auc_mean": {d: [] for d in DETECTORS}, "D_median": [], "D_median_mean": [],
               "D_q25_mean": [], "D_q75_mean": [], "D_mean": [], "D_mean_mean": [],
               "D_max_window": []}
        for s in grid:
            r = self.evaluate(f"{key}@{s:g}", family, lambda seed, s=s: make_s(s, seed),
                              severity=s, **keys)
            for d in DETECTORS:
                cur["auc"][d].append(r["auc"][d]); cur["auc_mean"][d].append(r["auc_mean"][d])
            cur["D_median"].append(r["D_median"]); cur["D_median_mean"].append(r["D_median_mean"])
            cur["D_q25_mean"].append(seed_mean(r["D_q25"])); cur["D_q75_mean"].append(seed_mean(r["D_q75"]))
            cur["D_max_window"].append(r["D_max_window"])
            cur["D_mean"].append(r["D_mean"]); cur["D_mean_mean"].append(r["D_mean_mean"])
        return cur

    def point(self, cur: dict, i: int, key: str) -> dict:
        """One severity of a curve, in the record format of evaluate()."""
        return {"auc": {d: cur["auc"][d][i] for d in DETECTORS},
                "auc_mean": {d: cur["auc_mean"][d][i] for d in DETECTORS},
                "D_median": cur["D_median"][i], "D_median_mean": cur["D_median_mean"][i],
                "D_mean": cur["D_mean"][i], "D_mean_mean": cur["D_mean_mean"][i],
                "D_max_window": cur["D_max_window"][i], "_key": key,
                "state_consistent": True}

    def diff(self, key_a: str, key_b: str, boot: int, block: int, seed: int = 0) -> dict:
        """Paired AUC difference a - b per detector: per-seed values, seed t-CI and a
        hierarchical (seed x window-block) bootstrap CI. a and b share their negatives."""
        out = {}
        for d in DETECTORS:
            pa = [self.store[key_a][s][d] for s in self.seeds]
            pb = [self.store[key_b][s][d] for s in self.seeds]
            per = [round(auc(*x) - auc(*y), 6) for x, y in zip(pa, pb)]
            m, lo, hi = seed_tci(per)
            e = {"per_seed": per, "mean": r4(m), "seed_ci": [r4(lo), r4(hi)]}
            if boot > 0:
                p, blo, bhi = hierarchical_bootstrap_diff(pa, pb, paired=True, block=block,
                                                          B=boot, seed=seed)
                e["boot_ci"] = [r4(blo), r4(bhi)]
            out[d] = e
        return out


def monotone(v: list) -> list:
    """Running maximum (a median-D curve should not decrease with severity; guards the
    interpolation against seed noise)."""
    return np.maximum.accumulate(np.asarray([0.0 if x is None else x for x in v], float)).tolist()


# ============================================================================ controls
def supply_temp_donors(ctx: Context, rng: np.random.Generator, mode: str):
    """Donor rows for the falsifying control. Recipients are the chiller-on windows of the
    test blocks (the scored windows and their TCN context); donors are chiller-on benign
    train/calibration windows. Returns (donor_rows, info)."""
    j = ctx.ix["chw_supply_temp"]
    T = ctx.X_raw[:, j]
    pool = np.r_[ctx.train_idx, ctx.calib_idx]
    pool = pool[ctx.on_all[pool] & ~np.isnan(T[pool])]
    rec = ctx.test_idx[ctx.on_all[ctx.test_idx] & ~np.isnan(T[ctx.test_idx])]
    lo, hi = FALSIFY_RANGE
    if mode == "ge4":
        hi = np.inf
    donor_rows = ctx.X_raw.copy()
    chosen = np.full(len(ctx.X_raw), -1)
    tier = np.zeros(len(ctx.X_raw), int)
    n_elig = np.zeros(len(ctx.X_raw), int)
    for i in rec:
        delta = T[pool] - T[i]
        t1 = np.where((delta >= lo) & (delta <= hi))[0]
        t2 = np.where((np.abs(delta) >= lo) & (np.abs(delta) <= hi))[0] if mode == "matched" else []
        n_elig[i] = len(t1)
        if len(t1):
            k, tier[i] = pool[rng.choice(t1)], 1
        elif len(t2):
            k, tier[i] = pool[rng.choice(t2)], 2
        else:
            k = pool[int(np.argmax(np.abs(delta) if mode == "matched" else delta))]
            tier[i] = 3
        chosen[i] = k
        donor_rows[i] = ctx.X_raw[k]
    scored = ctx.widx[ctx.on]
    sc = scored[chosen[scored] >= 0]
    dlt = T[chosen[sc]] - T[sc]
    jstd, jon = ctx.scaler.std[j], ctx.sigma_on[j]
    uniq, cnt = np.unique(chosen[sc], return_counts=True)
    info = {"mode": mode, "n_pool": int(len(pool)), "n_recipients_test_blocks": int(len(rec)),
            "n_scored_recipients": int(len(sc)),
            "tier_counts_scored": {"in_range_same_sign": int(np.sum(tier[sc] == 1)),
                                   "in_range_abs": int(np.sum(tier[sc] == 2)),
                                   "largest_available": int(np.sum(tier[sc] == 3))},
            "delta_degC": es.summarize(dlt), "abs_delta_degC": es.summarize(np.abs(dlt)),
            "abs_delta_sigma_train": es.summarize(np.abs(dlt) / jstd),
            "abs_delta_sigma_chiller_on": es.summarize(np.abs(dlt) / jon) if jon > 0 else None,
            "n_eligible_donors_per_recipient": es.summarize(n_elig[sc]),
            "n_unique_donors": int(len(uniq)),
            "top_donor_share": r4(cnt.max() / cnt.sum()) if len(cnt) else None,
            "donor_windows": [{"window": int(k), "count": int(c), "supply_temp": r4(T[k]),
                               "power": r4(ctx.X_raw[k, ctx.ix["power"]])}
                              for k, c in zip(uniq, cnt)][:20],
            "n_pool_supply_temp_ge_test_max_plus_4": int(np.sum(T[pool] >= np.max(T[rec]) + lo)),
            "n_pool_supply_temp_ge_test_min_plus_4": int(np.sum(T[pool] >= np.min(T[rec]) + lo)),
            "pool_supply_temp_range": [r4(np.min(T[pool])), r4(np.max(T[pool]))],
            "test_supply_temp_range": [r4(np.min(T[rec])), r4(np.max(T[rec]))]}
    return donor_rows, info


def pump_support(ctx: Context) -> dict:
    """Benign support for the modifying attack: chiller-on windows with a pump off."""
    out = {}
    pool = np.r_[ctx.train_idx, ctx.calib_idx]
    for p in ("pump_status", "condenser_pump_status"):
        if p not in ctx.ix:
            continue
        v = ctx.X_raw[:, ctx.ix[p]]
        on = ctx.on_all
        out[p] = {"chiller_on_values": sorted({r4(x) for x in v[on & ~np.isnan(v)]})[:20],
                  "off_while_on_all": int(np.sum(on & (v < 0.5))),
                  "off_while_on_donor_pool": int(np.sum(on[pool] & (v[pool] < 0.5))),
                  "partial_while_on_all": int(np.sum(on & (v > 0) & (v < 1)))}
    if "pump_flow_violation" in ctx.ix:
        v = ctx.X_raw[:, ctx.ix["pump_flow_violation"]]
        out["pump_flow_violation_nonzero_all"] = int(np.nansum(v > 0))
    out["donor_exists"] = any(isinstance(x, dict) and x["off_while_on_donor_pool"] > 0
                              for x in out.values())
    return out


def pump_donors(ctx: Context, rng: np.random.Generator) -> np.ndarray:
    pool = np.r_[ctx.train_idx, ctx.calib_idx]
    off = np.zeros(len(ctx.X_raw), bool)
    for p in ("pump_status", "condenser_pump_status"):
        if p in ctx.ix:
            off |= ctx.X_raw[:, ctx.ix[p]] < 0.5
    pool = pool[ctx.on_all[pool] & off[pool]]
    donor_rows = ctx.X_raw.copy()
    rec = ctx.test_idx[ctx.on_all[ctx.test_idx]]
    donor_rows[rec] = ctx.X_raw[pool[rng.integers(0, len(pool), size=len(rec))]]
    return donor_rows


def block_transplant(ctx: Context, pool: np.ndarray, rng: np.random.Generator,
                     severity: float = 1.0) -> tuple[np.ndarray, int]:
    """Sensitivity variant of the covert transplant: the same interpolation as
    inject_covert (Y + s (pool - Y) on TIMING_COLS), but window i of the Normal capture
    takes pool row start + i, so consecutive windows receive consecutive pool rows. The
    i.i.d. draw of inject() makes the transplanted timing jump at random from window to
    window, which a temporal model (the TCN-AE) flags whatever the rows contain; this
    variant keeps the pool's own time order. One random start per seed (wraps only if
    the pool is shorter than the capture)."""
    n = len(ctx.X_raw)
    start = int(rng.integers(0, len(pool) - n + 1)) if len(pool) >= n else int(rng.integers(0, len(pool)))
    rows = pool[(start + np.arange(n)) % len(pool)]
    Y = ctx.X_raw.copy()
    for j, c in enumerate(TIMING_COLS):
        if c in ctx.ix:
            Y[:, ctx.ix[c]] = Y[:, ctx.ix[c]] + severity * (rows[:, j] - Y[:, ctx.ix[c]])
    return Y, start


def lag_rows(ctx: Context, k: int, family: str, state_matched: bool = False
             ) -> tuple[np.ndarray, dict]:
    """Donor rows k windows earlier (by index; windows with i < k keep their own row).
    state_matched=True keeps a window's own row when its lag donor is in the other
    chiller state. Diagnostics are over the family's scored windows."""
    n = len(ctx.X_raw)
    own = np.arange(n)
    idx = own - k
    idx[idx < 0] = own[idx < 0]
    mismatch = ctx.on_all[idx] != ctx.on_all
    if state_matched:
        idx = np.where(mismatch, own, idx)
    stride = float(ctx.cfg["windowing"]["stride_s"])
    w = ctx.rows(family)
    ok = np.abs((ctx.t[w] - ctx.t[idx[w]]) - k * stride) < 0.5
    return ctx.X_raw[idx], {
        "state_matched": state_matched,
        "frac_scored_time_consistent": r4(ok.mean()),
        "frac_scored_donor_chiller_on": r4(ctx.on_all[idx[w]].mean()),
        # share of scored windows whose k-lag donor is in the other chiller state (the
        # literal lag rule substitutes these; the state-matched variant leaves them as is)
        "frac_scored_lag_donor_state_mismatch": r4(mismatch[w].mean()),
        "frac_scored_substituted": r4(np.mean(idx[w] != w))}


# ========================================================================= equivalence
def equivalence(fam: str, attack: dict, controls: list[tuple[str, dict]], runner: Runner,
                make_attack, boot: int, block: int, stat: str = "median",
                state_consistent_only: bool = True) -> dict:
    """D_max over the family's benign controls, s_eq on the attack's D curve, the attack
    rerun at s_eq, and the paired difference attack(s_eq) - control(D_max). `stat` picks
    the per-config summary of the window-level D ("median", the primary, or "mean").
    With state_consistent_only (the primary), controls that hand a scored window a donor
    from the other chiller state are not benign variability and are not candidates."""
    pool = [(n, r) for n, r in controls
            if r.get("state_consistent", True) or not state_consistent_only]
    col = f"D_{stat}_mean"
    cands = [(n, r[col], r["_key"]) for n, r in pool if r[col] is not None]
    base = {"statistic": stat, "control_set": ("state_consistent" if state_consistent_only
                                               else "all_controls"),
            "n_candidate_controls": len(cands)}
    if not cands:
        return {**base, "note": "no benign control available"}
    name, dmax, key = max(cands, key=lambda c: c[1])
    grid = attack["severity"]
    Dcurve = monotone(attack[col])
    out = {**base, "D_max": dmax, "D_max_control": name,
           "D_max_window_any_control": r4(max(r["D_max_window"] for _, r in pool)),
           f"attack_D_at_s{grid[-1]:g}": attack[col][-1],
           "controls_ranked_by_D": sorted([(n, d) for n, d, _ in cands], key=lambda c: -c[1])[:10]}
    if dmax <= 0:
        out.update({"s_eq": 0.0, "s_eq_grid_interpolated": 0.0, "note": (
            "no benign control in this set moves the attacked channels on any scored window "
            "(D_max = 0): the attack signature has zero benign support, so every severity "
            "s > 0 exceeds benign variability; no matched-displacement comparison exists")})
        return out
    s_eq = solve_s_eq(runner.ctx, fam, make_attack, runner.seeds, dmax, stat, grid, Dcurve)
    out["s_eq"] = s_eq
    out["s_eq_grid_interpolated"] = es.first_crossing(grid, Dcurve, dmax)
    if s_eq is None:
        out["note"] = ("benign variability exceeds the full-strength attack displacement; "
                       "compared with the attack at the largest grid severity")
        s_cmp = grid[-1]
    else:
        s_cmp = s_eq
    # reuse the attack curve's cell when s_cmp is a grid point; otherwise evaluate once
    akey = f"attack:{fam}@{s_cmp:g}"
    if akey not in runner.results:
        akey = f"equiv:{fam}@{s_cmp:g}"
    r_att = runner.evaluate(akey, fam, lambda seed: make_attack(s_cmp, seed),
                            severity=s_cmp, protocol="attack_at_s_eq")
    ctrl = dict(pool)[name]
    keep = ("auc", "auc_mean", "D_median", "D_median_mean", "D_mean", "D_mean_mean")
    out["attack_at_s_eq"] = {"severity": s_cmp, **{k: r_att[k] for k in keep}}
    out["control_at_D_max"] = {"name": name, **{k: ctrl[k] for k in keep}}
    out["diff_attack_minus_control"] = runner.diff(akey, key, boot, block)
    return out


def solve_s_eq(ctx: Context, fam: str, make_attack, seeds: list[int], target: float,
               stat: str, grid: list[float], Dcurve: list[float], iters: int = 25) -> float | None:
    """Severity at which the attack's displacement (seed mean of the per-seed median or
    mean D) first reaches `target`: bracketed on the grid curve, then bisected on the
    exact D(s) (no scoring needed). None if the attack never reaches it on the grid."""
    rows = ctx.rows(fam)

    def Dstat(s: float) -> float:
        v = []
        for seed in seeds:
            Zp = ctx.scaler.transform(make_attack(s, seed))
            D = es.mahalanobis_displacement(ctx.Z[rows], Zp[rows], ctx.P)
            v.append(float(np.median(D)) if stat == "median" else float(D.mean()))
        return float(np.mean(v))

    if target <= 0:
        return 0.0
    hi_i = next((i for i, d in enumerate(Dcurve) if d >= target), None)
    if hi_i is None:
        return None
    lo, hi = (grid[hi_i - 1] if hi_i > 0 else 0.0), grid[hi_i]
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if Dstat(mid) >= target:
            hi = mid
        else:
            lo = mid
    return round(hi, 5)


def attach_same_D(controls: list[tuple[str, dict]], attack: dict) -> None:
    """For each control: the attack AUC at the control's median D and the excess
    control - attack. The severity whose (running-max) attack D first reaches the
    control's D is found on the grid, then the AUC curve is read at that severity (the D
    curve has plateaus, so AUC is not interpolated against D directly)."""
    grid = attack["severity"]
    Dcurve = monotone(attack["D_median_mean"])
    for _, r in controls:
        D = r["D_median_mean"]
        s_at = None if D is None else es.first_crossing(grid, Dcurve, D)
        r["attack_severity_at_same_D"] = s_at
        r["attack_auc_at_same_D"] = {}
        r["excess_auc_vs_attack"] = {}
        for d in DETECTORS:
            a = es.interp_at(grid, attack["auc_mean"][d], s_at)
            r["attack_auc_at_same_D"][d] = a
            r["excess_auc_vs_attack"][d] = None if a is None else r4(r["auc_mean"][d] - a)


def strip(r: dict) -> dict:
    return {k: v for k, v in r.items() if not k.startswith("_")}


# ================================================================================ main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default=None)
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--grid", type=float, nargs="*", default=PHASE8_GRID)
    ap.add_argument("--lags", type=int, nargs="*", default=LAGS)
    ap.add_argument("--captures", nargs="*", default=COVERT_CAPTURES)
    ap.add_argument("--boot", type=int, default=1000, help="hierarchical bootstrap draws (0 = off)")
    ap.add_argument("--boot-block", type=int, default=16)
    ap.add_argument("--retrain-tcn", action="store_true",
                    help="retrain the TCN-AE per seed instead of using the published model")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config) if args.config else load_config()
    seeds = args.seeds if args.seeds else list(cfg["seeds"])
    grid = sorted(float(s) for s in args.grid)
    if any(b <= a for a, b in zip(grid, grid[1:])):
        raise SystemExit("--grid must not contain duplicates")
    t0 = time.time()

    # the generalised pool's default must equal its documented definition
    pool_default = covert_timing_pool(cfg)
    assert np.array_equal(pool_default, reference_covert_pool(cfg), equal_nan=True), \
        "covert_timing_pool() default differs from its definition"

    ctx = load_context(cfg)
    cols = ctx.columns
    # recomputing derived features on unmodified rows must be the identity
    ident = {}
    for fam, (feats, rec) in CHANNELS.items():
        Xs = substitute_features(ctx.X_raw, cols, ctx.X_raw, feats, rec)[0]
        ident[fam] = r4(np.max(np.abs(ctx.scaler.transform(Xs)[ctx.widx] - ctx.Z[ctx.widx])))
    print(f"scored windows {len(ctx.widx)} (chiller on {int(ctx.on.sum())}); "
          f"identity check (max |dz|) {ident}")

    scorers = {}
    for seed in seeds:
        ts = time.time()
        scorers[seed] = Scorer(ctx, seed, retrain=args.retrain_tcn)
        print(f"  fitted detectors for seed {seed} in {time.time() - ts:.1f}s")
    log = ScoreLog("phase13_benign_controls")
    dlog = ScoreLog("phase13_benign_controls_D")
    run = Runner(ctx, scorers, seeds, log, dlog)

    def make_attack(a):
        return lambda s, seed: inject(a, ctx.X_raw.copy(), cols, np.random.default_rng(seed),
                                      pool_default, severity=s)

    # ---- attack reference curves on the same windows (phase-8 injections)
    attacks = {}
    for a in ATTACKS:
        attacks[a] = run.curve(f"attack:{a}", a, grid, make_attack(a), protocol="attack")
        print(f"attack {a:10s} D " + " ".join(f"{v:.2f}" for v in attacks[a]["D_median_mean"]))

    controls: dict = {"transplant": {}, "donor_supply_temp": {}, "donor_pump": {}, "lag": {}}
    family_controls: dict = {a: [] for a in ATTACKS}

    # ---- (a) covert benign-row transplant, per covert capture
    for stem in args.captures:
        if not (Path(cfg["paths"]["processed_dir"]) / f"{stem}.labeled.parquet").exists():
            continue
        pools = {"benign": covert_timing_pool(cfg, stem, "normal"),
                 "covert": covert_timing_pool(cfg, stem, "covert")}
        entry = {"pool_size": {k: int(len(v)) for k, v in pools.items()},
                 "pool_nan_rows": {k: int(np.isnan(v).any(1).sum()) for k, v in pools.items()}}
        if min(len(v) for v in pools.values()) == 0:
            entry["note"] = "a segment is empty in this capture; transplant skipped"
            controls["transplant"][stem] = entry
            continue
        for kind, pool in pools.items():
            # the scored windows are Normal windows: the pool's capture goes in protocol
            entry[kind] = run.curve(
                f"transplant:{stem}:{kind}", "covert", grid,
                lambda s, seed, pool=pool: inject("covert", ctx.X_raw.copy(), cols,
                                                  np.random.default_rng(seed), pool, severity=s),
                protocol=f"transplant_{kind}:{stem}")
        # paired difference covert - benign at every severity (seed CI), bootstrap at s=1
        entry["diff_covert_minus_benign"] = {}
        for s in grid:
            entry["diff_covert_minus_benign"][f"{s:g}"] = run.diff(
                f"transplant:{stem}:covert@{s:g}", f"transplant:{stem}:benign@{s:g}",
                args.boot if s == grid[-1] else 0, args.boot_block)
        # sensitivity at the largest severity: time-ordered (contiguous) pool rows instead
        # of i.i.d. draws, separating capture of origin from temporal incoherence
        s_top = grid[-1]
        blk = {"severity": s_top, "note": (
            "window i takes pool row start+i (one random start per seed); compare with the "
            "i.i.d. transplant at the same severity. Not a D_max candidate.")}
        for kind, pool in pools.items():
            starts = {}

            def make_blk(seed, pool=pool, starts=starts):
                Y, starts[seed] = block_transplant(ctx, pool, np.random.default_rng(seed), s_top)
                return Y

            r = run.evaluate(f"transplant_block:{stem}:{kind}", "covert", make_blk,
                             severity=s_top, protocol=f"transplant_block_{kind}:{stem}")
            blk[kind] = {**strip(r), "pool_start_per_seed": [starts[s] for s in seeds]}
            iid = entry[kind]["auc_mean"]
            blk[kind]["auc_mean_iid_same_severity"] = {d: iid[d][-1] for d in DETECTORS}
        blk["diff_covert_minus_benign"] = run.diff(
            f"transplant_block:{stem}:covert", f"transplant_block:{stem}:benign",
            args.boot, args.boot_block)
        entry["block_draw_sensitivity"] = blk
        controls["transplant"][stem] = entry
        for i, s in enumerate(grid):
            if s > 0:
                family_controls["covert"].append((f"transplant_benign:{stem}@{s:g}", run.point(
                    entry["benign"], i, f"transplant:{stem}:benign@{s:g}")))
        b1 = entry["benign"]["auc_mean"]; c1 = entry["covert"]["auc_mean"]
        print(f"transplant {stem:15s} s={grid[-1]:g} AUC covert/benign: " + "  ".join(
            f"{d} {c1[d][-1]:.3f}/{b1[d][-1]:.3f}" for d in DETECTORS))
        bb, bc = blk["benign"]["auc_mean"], blk["covert"]["auc_mean"]
        print(f"  block draw {stem:15s} AUC covert/benign: " + "  ".join(
            f"{d} {bc[d]:.3f}/{bb[d]:.3f}" for d in DETECTORS))

    # ---- (b) physical donor substitution
    for mode in ("matched", "raise", "ge4"):
        infos = {}

        def make(seed, mode=mode, infos=infos):
            rows, info = supply_temp_donors(ctx, np.random.default_rng(seed), mode)
            infos[seed] = info
            return substitute_features(ctx.X_raw, cols, rows, ["chw_supply_temp"], "falsifying")[0]

        key = f"donor_supply_temp:{mode}"
        r = run.evaluate(key, "falsifying", make, protocol=f"donor_{mode}")
        r["_key"] = key
        r["state_consistent"] = True    # chiller-on donors for chiller-on recipients
        r["donor"] = {str(s): infos[s] for s in seeds}
        controls["donor_supply_temp"][mode] = r
        family_controls["falsifying"].append((f"donor_{mode}", r))
        i0 = infos[seeds[0]]
        print(f"donor {mode:7s}: tiers {i0['tier_counts_scored']}, |delta| median "
              f"{i0['abs_delta_degC']['median']} degC, unique donors {i0['n_unique_donors']}, "
              f"D {r['D_median_mean']}, AUC " + " ".join(f"{d} {v:.3f}" for d, v in r["auc_mean"].items()))

    sup = pump_support(ctx)
    controls["donor_pump"] = {"benign_support": sup, "result": None}
    if sup["donor_exists"]:
        key = "donor_pump"
        r = run.evaluate(key, "modifying", lambda seed: substitute_features(
            ctx.X_raw, cols, pump_donors(ctx, np.random.default_rng(seed)),
            CHANNELS["modifying"][0], "modifying")[0], protocol="donor_pump")
        r["_key"] = key
        r["state_consistent"] = True
        controls["donor_pump"]["result"] = r
        family_controls["modifying"].append(("donor_pump", r))
    else:
        controls["donor_pump"]["note"] = ("no benign chiller-on window has a pump off: the "
                                          "modifying signature has zero benign support, so "
                                          "no donor exists")
    print(f"pump support: {sup}")

    # ---- (c) lag substitution: the literal rule for every family, plus a state-matched
    # variant for the physical families (chiller-state is what makes them benign)
    controls["lag_state_matched"] = {}
    for fam, (feats, rec) in CHANNELS.items():
        variants = [("lag", False)] + ([("lag_state_matched", True)] if fam in PHYSICAL else [])
        for group, matched in variants:
            controls[group][fam] = {}
            for k in args.lags:
                rows, info = lag_rows(ctx, k, fam, state_matched=matched)
                Xp = substitute_features(ctx.X_raw, cols, rows, feats, rec)[0]
                tag = f"lag_matched_k{k}" if matched else f"lag_k{k}"
                key = f"{group}:{fam}:{k}"
                r = run.evaluate(key, fam, lambda seed, Xp=Xp: Xp, protocol=tag)
                r.update(info); r["_key"] = key; r["k"] = k
                # timing channels do not depend on the chiller state; for the physical
                # families a cross-state donor makes the window physically inconsistent
                r["state_consistent"] = (fam not in PHYSICAL or matched
                                         or info["frac_scored_lag_donor_state_mismatch"] == 0)
                controls[group][fam][str(k)] = r
                family_controls[fam].append((tag, r))
            print(f"{group:17s} {fam:10s} D " + " ".join(
                f"k{k}:{controls[group][fam][str(k)]['D_median_mean']}" for k in args.lags))

    # ---- equivalence at matched displacement + plot-ready AUC-vs-D
    equiv, auc_vs_D = {}, {}
    for fam in ATTACKS:
        attach_same_D(family_controls[fam], attacks[fam])
        eq = lambda stat, sc: equivalence(fam, attacks[fam], family_controls[fam], run,  # noqa: E731
                                          make_attack(fam), args.boot, args.boot_block, stat, sc)
        equiv[fam] = eq("median", True)
        equiv[fam]["by_mean_D"] = eq("mean", True)
        # the literal analysis over every control, kept for transparency; recomputed only
        # when a state-inconsistent control would change the D_max control
        all_c = {}
        for stat, prim in (("median", equiv[fam]), ("mean", equiv[fam]["by_mean_D"])):
            col = f"D_{stat}_mean"
            top = max(((n, r[col]) for n, r in family_controls[fam] if r[col] is not None),
                      key=lambda c: c[1], default=(None, None))
            if top[0] is not None and top[0] == prim.get("D_max_control"):
                all_c[stat] = {"same_as_state_consistent": True}
            else:
                all_c[stat] = eq(stat, False)
        equiv[fam]["all_controls"] = all_c["median"]
        equiv[fam]["all_controls"]["by_mean_D"] = all_c["mean"]
        auc_vs_D[fam] = {
            "attack": {d: {"D": attacks[fam]["D_median_mean"], "D_mean": attacks[fam]["D_mean_mean"],
                           "auc": attacks[fam]["auc_mean"][d]} for d in DETECTORS},
            "controls": [{"name": n, "D": r["D_median_mean"], "D_mean": r["D_mean_mean"],
                          "auc": r["auc_mean"], "state_consistent": r.get("state_consistent", True),
                          "attack_auc_at_same_D": r["attack_auc_at_same_D"]}
                         for n, r in family_controls[fam]]}
        for label, e in (("state-consistent", equiv[fam]),
                         ("all controls", equiv[fam]["all_controls"])):
            if "attack_at_s_eq" in e:
                print(f"{fam:10s} [{label}] D_max {e['D_max']} ({e['D_max_control']}), s_eq "
                      f"{e['s_eq']}: " + "  ".join(
                          f"{d} att {e['attack_at_s_eq']['auc_mean'][d]:.3f} / ctl "
                          f"{e['control_at_D_max']['auc_mean'][d]:.3f}" for d in DETECTORS))
            elif "D_max" in e or "note" in e:
                print(f"{fam:10s} [{label}] D_max {e.get('D_max')} ({e.get('D_max_control')}): "
                      f"{e.get('note', '')}")

    controls_out = {
        "transplant": controls["transplant"],
        "donor_supply_temp": {m: strip(r) for m, r in controls["donor_supply_temp"].items()},
        "donor_pump": {k: (strip(v) if isinstance(v, dict) and "_key" in v else v)
                       for k, v in controls["donor_pump"].items()},
        "lag": {f: {k: strip(r) for k, r in v.items()} for f, v in controls["lag"].items()},
        "lag_state_matched": {f: {k: strip(r) for k, r in v.items()}
                              for f, v in controls["lag_state_matched"].items()},
    }
    out = {
        "grid": grid, "seeds": seeds, "lags": args.lags, "captures": args.captures,
        "detectors": DETECTORS,
        "tcn": "retrained per seed" if args.retrain_tcn else "published model",
        "baselines": "refit per seed on the benign train block",
        "metric": {"D": "sqrt(d' P d), d = z(perturbed) - z(original) post-clip, "
                        "P = Ledoit-Wolf precision of the standardized benign train block",
                   "lw_shrinkage": ctx.lw["shrinkage"]},
        "n_scored": {"all": int(len(ctx.widx)), "chiller_on": int(ctx.on.sum())},
        "pool_default_unchanged": True,
        "derived_recompute_identity_max_abs_dz": ident,
        "bootstrap": {"B": args.boot, "block": args.boot_block},
        "attacks": attacks,
        "controls": controls_out,
        "equivalence": equiv,
        "auc_vs_D": auc_vs_D,
    }
    out["runtime_s"] = round(time.time() - t0, 1)
    out["provenance"] = provenance(cfg)
    res = ensure_dir(cfg["paths"]["results_dir"])
    dst = Path(args.out) if args.out else Path(res) / "phase13_benign_controls.json"
    with open(dst, "w") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {dst}\nwrote {log.save(res)}\nwrote {dlog.save(res)}")
    print(f"runtime {out['runtime_s']} s")


if __name__ == "__main__":
    main()
