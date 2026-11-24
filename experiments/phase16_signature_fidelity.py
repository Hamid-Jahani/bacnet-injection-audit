"""Phase 16: does the injected attack signature resemble the REAL attack captures? (R2.15)

The injection study writes each attack's DOCUMENTED transformation into benign windows:
  falsifying  chw_supply_temp += U(4, 5) degC (derived delta_t etc. recomputed),
              so the supply temperature rises by ~4.5 degC and delta_t goes negative;
  modifying   both pump statuses inverted (y -> 1 - y), pump_flow_violation recomputed.
This script checks whether the real Falsifying / Modifying captures carry those signatures.

Populations (all restricted to chiller-on windows, power > POWER_EPS exactly as in
src/features/windowize.py, because both physical attacks act on a running chiller):
  benign_all            Normal capture, every chiller-on window
  benign_test           Normal capture, chiller-on windows of the held-out test block
  injected_falsifying   benign_test after the s=1 falsifying injection, one draw per seed
  injected_modifying    benign_test after the s=1 modifying injection (deterministic at s=1:
                        the seeds give identical draws, kept for a uniform layout)
  real_falsifying       Falsifying-in-chiller capture
  real_modifying        Modifying-in-chiller capture

Measures: delta_t<0 rate; pump_flow_violation rate; chilled-water / condenser pump status
versus chiller state (pump-on rate during chiller-on = agreement); supply-temperature and
delta_t distributions (median, IQR). Rates carry Jeffreys intervals (iid) and moving-block
bootstrap (MBB) intervals over the time-ordered windows (autocorrelation-aware). The
supply-temperature shift is a Hodges-Lehmann estimate (median of pairwise differences,
real - benign) compared with the documented +4.5 degC (+U(4,5)); KS and Wasserstein
distances get a block-permutation p-value (non-overlapping blocks of consecutive windows
are permuted between the two samples).

Signature match matrix: rows = populations, columns = documented signature components
  F1 supply +4-5 degC       HL shift(row - reference) / 4.5
  F2 delta_t < 0            (rate_row - rate_ref) / (rate_injF - rate_benign_test)
  M1 pump statuses inverted mean over the two pumps of the normalised drop in the
                            pump-on rate:  (on_ref - on_row) / (on_benign_test - on_injM)
  M2 pump-flow violation    (rate_row - rate_ref) / (rate_injM - rate_benign_test)
The reference is benign_all for real captures and benign_test for injected rows. A score
of 1 reproduces the documented (injected) effect, 0 is benign-like, negative is the
opposite direction. CIs: MBB of row and reference, injected denominators held fixed.

Time coverage of every capture: first/last window, covered hours (union of windows),
gaps between consecutive windows > 5 min.

Raw-capture attribution re-score: cached whole-capture reconstruction-error vectors of
the published model (src/eval/runner.error_vectors) for the real Falsifying / Modifying
windows, top-K features by error and by corr-max (MCUSUM reference fit on the Normal train
block, as in phase5b), hit rates against the DOCUMENTED ground truth
(cfg attack_ground_truth) and against the ground truth of the OBSERVED signature (the
documented signature with the highest match score), so P4's raw-capture statement can be
re-grounded.

Outputs: results/phase16_signature_fidelity.json, results/phase16_summary.md,
results/scores/phase16_signature_fidelity.parquet.

Run: python -m experiments.phase16_signature_fidelity [--seeds 42 1 ...]
"""
from __future__ import annotations

import argparse
import json
import time
import zlib
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy import stats as st

from src.config import ensure_dir, load_config
from src.eval.heldout import inject
from src.eval.runner import error_vectors, load_model, load_split, partition_errors
from src.eval.scores import ScoreLog
from src.eval.stats import jeffreys_ci
from src.explain.attribution_eval import evaluate, top_k_names
from src.explain.corrmax import corrmax_contributions
from src.features.windowize import POWER_EPS
from src.models.dataset import load_labeled, to_matrix
from src.monitor.mcusum import MCUSUM
from src.provenance import provenance

PHASE = "phase16_signature_fidelity"
NORMAL = "Normal-traffic"
REAL = {"falsifying": "Falsifying-in-chiller", "modifying": "Modifying-in-chiller"}
# Documented falsifying offset (src/attacks/inject.py: chw_supply_temp += U(4, 5) degC).
DOC_OFFSET_RANGE = (4.0, 5.0)
DOC_OFFSET_MEAN = 0.5 * (DOC_OFFSET_RANGE[0] + DOC_OFFSET_RANGE[1])
# Raw columns read for the signature analysis.
SIG_COLS = ["chw_supply_temp", "chw_return_temp", "delta_t", "pump_status",
            "condenser_pump_status", "pump_flow_violation", "chw_flow", "power", "chiller_on"]
DIST_FEATS = ["chw_supply_temp", "delta_t"]
LOG_FEATS = ["chw_supply_temp", "delta_t", "pump_status", "condenser_pump_status",
             "pump_flow_violation"]
GAP_S = 300.0                       # report gaps between consecutive windows > 5 min
MATCH_COLS = ["F1_supply_plus_4to5C", "F2_delta_t_negative",
              "M1_pump_statuses_inverted", "M2_pump_flow_violation"]
SIGNATURE_OF = {"F1_supply_plus_4to5C": "falsifying", "F2_delta_t_negative": "falsifying",
                "M1_pump_statuses_inverted": "modifying", "M2_pump_flow_violation": "modifying"}
OBSERVED_MIN_SCORE = 0.5            # a signature counts as observed above this match score


# ----------------------------------------------------------------------------- utilities
def _rng(base: int, label: str) -> np.random.Generator:
    """Independent, order-free bootstrap stream per statistic (stable across runs)."""
    return np.random.default_rng([int(base), zlib.crc32(label.encode())])


def _f(x, nd: int = 6):
    """JSON-safe rounded float (NaN/inf -> None)."""
    if x is None:
        return None
    x = float(x)
    return round(x, nd) if np.isfinite(x) else None


def _fl(xs, nd: int = 6) -> list:
    return [_f(x, nd) for x in xs]


def _iso(epoch_s: float) -> str:
    return datetime.fromtimestamp(float(epoch_s), tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _mbb_rows(n: int, block: int, rng: np.random.Generator) -> np.ndarray:
    """Moving-block bootstrap row indices for a time-ordered series of length n."""
    block = max(1, min(block, n))
    nb = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=nb)
    return (starts[:, None] + np.arange(block)[None, :]).ravel()[:n]


def _nb_blocks(n: int, block: int) -> list[np.ndarray]:
    return [np.arange(i, min(i + block, n)) for i in range(0, n, block)]


def _ci(vals: np.ndarray, level: float = 0.95) -> list:
    v = np.asarray(vals, float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return [None, None]
    lo, hi = np.percentile(v, [50 * (1 - level), 50 * (1 + level)])
    return [_f(lo), _f(hi)]


def hodges_lehmann(x: np.ndarray, y: np.ndarray) -> float:
    """Two-sample Hodges-Lehmann shift: median of all pairwise differences x_i - y_j."""
    return float(np.median(np.subtract.outer(np.asarray(x, float), np.asarray(y, float))))


def ks_stat(x: np.ndarray, y: np.ndarray) -> float:
    x = np.sort(x); y = np.sort(y)
    z = np.concatenate([x, y])
    return float(np.max(np.abs(np.searchsorted(x, z, side="right") / len(x)
                               - np.searchsorted(y, z, side="right") / len(y))))


def w1_stat(x: np.ndarray, y: np.ndarray) -> float:
    return float(st.wasserstein_distance(x, y))


def block_perm_test(x: np.ndarray, y: np.ndarray, block: int, n_perm: int,
                    rng: np.random.Generator) -> dict:
    """KS and Wasserstein-1 with a block-permutation p-value. Each time-ordered sample is
    cut into non-overlapping blocks of `block` consecutive windows; the blocks are pooled
    and reassigned at random (the first sample keeps its number of blocks), preserving
    within-block autocorrelation. p = (1 + #{T* >= T}) / (1 + n_perm)."""
    t_ks, t_w = ks_stat(x, y), w1_stat(x, y)
    pool = [x[b] for b in _nb_blocks(len(x), block)] + [y[b] for b in _nb_blocks(len(y), block)]
    nbx = int(np.ceil(len(x) / block))
    c_ks = c_w = 0
    for _ in range(n_perm):
        perm = rng.permutation(len(pool))
        xs = np.concatenate([pool[j] for j in perm[:nbx]])
        ys = np.concatenate([pool[j] for j in perm[nbx:]])
        c_ks += ks_stat(xs, ys) >= t_ks - 1e-12
        c_w += w1_stat(xs, ys) >= t_w - 1e-12
    return {"ks": _f(t_ks), "w1": _f(t_w), "p_block_perm_ks": _f((1 + c_ks) / (1 + n_perm)),
            "p_block_perm_w1": _f((1 + c_w) / (1 + n_perm)), "n_x": int(len(x)),
            "n_y": int(len(y)), "n_blocks_x": nbx,
            "n_blocks_y": int(np.ceil(len(y) / block))}


# ----------------------------------------------------------------------------- populations
class Group:
    """Time-ordered chiller-on windows of one population. V[f] is (n, r): r = 1 for a real
    capture, r = number of injection seeds for an injected population (column j = seed j)."""

    def __init__(self, name: str, capture: str, attack: str, widx: np.ndarray, ws: np.ndarray,
                 V: dict[str, np.ndarray], seeds: list[int] | None = None, y: int = 0) -> None:
        self.name, self.capture, self.attack = name, capture, attack
        self.widx, self.ws, self.V = widx, ws, V
        self.seeds = seeds
        self.y = y

    @property
    def n(self) -> int:
        return len(self.widx)

    @property
    def r(self) -> int:
        return next(iter(self.V.values())).shape[1]

    def rows(self, idx: np.ndarray) -> dict[str, np.ndarray]:
        return {k: v[idx] for k, v in self.V.items()}


def _chiller_on(power: np.ndarray) -> np.ndarray:
    p = np.asarray(power, float)
    return np.isfinite(p) & (p > POWER_EPS)


def _complete(M: np.ndarray, cols: list[str]) -> np.ndarray:
    need = [cols.index(c) for c in SIG_COLS if c != "chiller_on"]
    return np.all(np.isfinite(M[:, need]), axis=1)


def real_group(name: str, stem: str, attack: str, cfg: dict, y: int,
               subset: np.ndarray | None = None) -> tuple[Group, dict]:
    df = load_labeled(stem, cfg["paths"]["processed_dir"])
    M = to_matrix(df, SIG_COLS)
    ws = df["_window_start"].to_numpy().astype(float)
    on = _chiller_on(M[:, SIG_COLS.index("power")])
    keep = on & _complete(M, SIG_COLS)
    if subset is not None:
        mask = np.zeros(len(M), bool); mask[subset] = True
        keep &= mask
    idx = np.where(keep)[0]
    V = {c: M[idx, j][:, None] for j, c in enumerate(SIG_COLS)}
    info = {"n_windows_total": int(len(M) if subset is None else len(subset)),
            "n_chiller_on": int((on if subset is None else on[subset]).sum()),
            "n_used": int(len(idx)),
            "n_dropped_incomplete": int((on if subset is None else on[subset]).sum() - len(idx))}
    return Group(name, stem, attack, idx, ws[idx], V, None, y), info


def injected_group(atype: str, Xn_raw: np.ndarray, columns: list[str], ws_n: np.ndarray,
                   test_idx: np.ndarray, seeds: list[int]) -> Group:
    ix = {c: i for i, c in enumerate(columns)}
    on = _chiller_on(Xn_raw[:, ix["power"]])
    keep = np.zeros(len(Xn_raw), bool); keep[test_idx] = True
    keep &= on & np.all(np.isfinite(Xn_raw[:, [ix[c] for c in SIG_COLS if c != "chiller_on"]]), axis=1)
    idx = np.where(keep)[0]
    per_seed = []
    for s in seeds:
        rng = np.random.default_rng(s)
        # inject on the FULL Normal matrix (as phases 5b/8 do), then select rows
        Y = inject(atype, Xn_raw.copy(), columns, rng, np.zeros((1, 5)), severity=1.0)
        per_seed.append(Y[idx])
    V = {c: np.stack([Y[:, ix[c]] for Y in per_seed], axis=1) for c in SIG_COLS}
    return Group(f"injected_{atype}", NORMAL, atype, idx, ws_n[idx], V, list(seeds), 1)


# ----------------------------------------------------------------------------- measures
def indicator_measures(ref_supply_median: float) -> dict:
    return {
        "delta_t_negative": lambda V: V["delta_t"] < 0,
        "pump_flow_violation": lambda V: V["pump_flow_violation"] >= 0.5,
        "chw_pump_on": lambda V: V["pump_status"] >= 0.5,
        "condenser_pump_on": lambda V: V["condenser_pump_status"] >= 0.5,
        "both_pumps_off": lambda V: (V["pump_status"] < 0.5) & (V["condenser_pump_status"] < 0.5),
        "supply_ge_benign_median_plus_4C":
            lambda V: V["chw_supply_temp"] >= ref_supply_median + DOC_OFFSET_RANGE[0],
    }


def rate_summary(g: Group, fn, block: int, B: int, boot_seed: int, label: str) -> dict:
    ind = fn(g.V).astype(float)                       # (n, r)
    rate = float(ind.mean())
    k_eff = float(ind.mean(axis=1).sum())             # seed-averaged count (= k when r = 1)
    lo, hi = jeffreys_ci(k_eff, g.n)
    rng = _rng(boot_seed, f"rate|{g.name}|{label}")
    boots = np.array([ind[_mbb_rows(g.n, block, rng)].mean() for _ in range(B)])
    out = {"rate": _f(rate), "k": _f(k_eff, 3), "n": g.n, "jeffreys_95": [_f(lo), _f(hi)],
           "mbb_95": _ci(boots)}
    if g.r > 1:
        out["per_seed"] = _fl(ind.mean(axis=0))
    return out


def _dist_stats(x: np.ndarray) -> dict:
    q25, q50, q75 = np.percentile(x, [25, 50, 75])
    return {"median": q50, "q25": q25, "q75": q75, "iqr": q75 - q25, "mean": float(np.mean(x))}


def dist_summary(g: Group, feat: str, block: int, B: int, boot_seed: int) -> dict:
    X = g.V[feat]
    d = _dist_stats(X.ravel())
    rng = _rng(boot_seed, f"dist|{g.name}|{feat}")
    bm, bi = np.empty(B), np.empty(B)
    for b in range(B):
        s = _dist_stats(X[_mbb_rows(g.n, block, rng)].ravel())
        bm[b], bi[b] = s["median"], s["iqr"]
    out = {k: _f(v) for k, v in d.items()} | {"n": g.n, "median_mbb_95": _ci(bm),
                                              "iqr_mbb_95": _ci(bi)}
    if g.r > 1:
        per = [_dist_stats(X[:, j]) for j in range(g.r)]
        out["per_seed"] = {k: _fl([p[k] for p in per]) for k in ("median", "iqr")}
    return out


def hl_with_ci(gx: Group, gy: Group, feat: str, block: int, B: int, boot_seed: int):
    X, Y = gx.V[feat], gy.V[feat]
    point = hodges_lehmann(X.ravel(), Y.ravel())
    rng = _rng(boot_seed, f"hl|{gx.name}|{gy.name}|{feat}")
    boots = np.array([hodges_lehmann(X[_mbb_rows(gx.n, block, rng)].ravel(),
                                     Y[_mbb_rows(gy.n, block, rng)].ravel()) for _ in range(B)])
    return point, boots


def two_sample(gx: Group, gy: Group, feat: str, block: int, B: int, n_perm: int,
               boot_seed: int, with_p: bool) -> dict:
    point, boots = hl_with_ci(gx, gy, feat, block, B, boot_seed)
    out = {"hodges_lehmann_shift": _f(point), "hl_mbb_95": _ci(boots)}
    # distances per injection seed (the real/benign samples have r = 1)
    res = []
    for jx in range(gx.r):
        for jy in range(gy.r):
            x, y = gx.V[feat][:, jx], gy.V[feat][:, jy]
            if with_p:
                rng = _rng(boot_seed, f"perm|{gx.name}|{gy.name}|{feat}|{jx}|{jy}")
                res.append(block_perm_test(x, y, block, n_perm, rng))
            else:
                res.append({"ks": _f(ks_stat(x, y)), "w1": _f(w1_stat(x, y)),
                            "n_x": int(len(x)), "n_y": int(len(y))})
    if len(res) == 1:
        out |= res[0]
    else:   # one side is injected: report per-seed arrays and their summary
        out["ks"] = _f(np.mean([r["ks"] for r in res]))
        out["w1"] = _f(np.mean([r["w1"] for r in res]))
        out["per_seed"] = {"ks": [r["ks"] for r in res], "w1": [r["w1"] for r in res]}
        if with_p:
            for key in ("p_block_perm_ks", "p_block_perm_w1"):
                out["per_seed"][key] = [r[key] for r in res]
                out[key + "_max"] = _f(max(r[key] for r in res))
        out["n_x"], out["n_y"] = res[0]["n_x"], res[0]["n_y"]
        out["distance_note"] = "mean over injection seeds"
    if not with_p:
        out["p_note"] = ("no p-value: injected windows are the benign_test windows plus the "
                         "attack (paired by construction)")
    return out


def segment_scan(g: Group, ref_supply_median: float, w: int, stride: float) -> dict:
    """Is the documented signature present ANYWHERE in time? Rolling stretches of `w`
    consecutive chiller-on windows (within time-contiguous runs): the largest rolling
    median supply shift over the benign median and the largest rolling rate of each
    indicator. Only for single-draw populations (r = 1)."""
    from numpy.lib.stride_tricks import sliding_window_view as swv
    V = {k: v[:, 0] for k, v in g.V.items()}
    ind = {"delta_t_negative": V["delta_t"] < 0,
           "chw_pump_off": V["pump_status"] < 0.5,
           "condenser_pump_off": V["condenser_pump_status"] < 0.5,
           "pump_flow_violation": V["pump_flow_violation"] >= 0.5}
    runs = np.split(np.arange(g.n), np.where(np.diff(g.ws) > stride + 1e-6)[0] + 1)
    best = {k: 0.0 for k in ind}
    best_shift, best_at, n_str, n_ge4, n_ge4_late, n_joint = -np.inf, None, 0, 0, 0, 0
    max_off, min_dt = -1, np.inf
    for run in runs:
        if len(run) < w:
            continue
        med = np.median(swv(V["chw_supply_temp"][run], w), axis=1) - ref_supply_median
        dtm = np.median(swv(V["delta_t"][run], w), axis=1)
        hi = med >= DOC_OFFSET_RANGE[0]
        off = np.arange(len(med))                     # stretch offset from the run (chiller) start
        n_str += len(med); n_ge4 += int(hi.sum()); n_ge4_late += int((hi & (off >= w)).sum())
        n_joint += int((hi & (dtm < 0)).sum())
        if hi.any():
            max_off = max(max_off, int(off[hi].max()))
        min_dt = min(min_dt, float(dtm.min()))
        if med.max() > best_shift:
            best_shift, best_at = float(med.max()), _iso(g.ws[run[int(np.argmax(med))]])
        for k, x in ind.items():
            best[k] = max(best[k], float(swv(x[run].astype(float), w).mean(axis=1).max()))
    return {"stretch_windows": w, "n_time_contiguous_runs": len(runs),
            "n_runs_ge_stretch": int(sum(len(r) >= w for r in runs)), "n_stretches": n_str,
            "max_rolling_median_supply_shift": _f(best_shift), "max_shift_stretch_start": best_at,
            "n_stretches_median_shift_ge_4C": n_ge4,
            "max_run_offset_of_shift_ge_4C_stretch": max_off if max_off >= 0 else None,
            "n_stretches_shift_ge_4C_after_startup": n_ge4_late,
            "min_rolling_median_delta_t": _f(min_dt),
            "n_stretches_joint_falsifying_signature": n_joint,
            "note": ("offset = windows since the start of the chiller-on run; 'after startup' = "
                     "offset >= stretch length; joint = median supply shift >= 4 degC AND median "
                     "delta_t < 0 (the documented falsifying pattern: supply raised, return unchanged)"),
            "max_rolling_rate": {k: _f(v) for k, v in best.items()}}


# ----------------------------------------------------------------------------- match matrix
def match_scores(groups: dict[str, Group], block: int, B: int, boot_seed: int,
                 rate_tab: dict) -> dict:
    meas = indicator_measures(float(np.median(groups["benign_all"].V["chw_supply_temp"])))
    bt = "benign_test"
    den = {
        "F2_delta_t_negative": rate_tab["injected_falsifying"]["delta_t_negative"]["rate"]
                               - rate_tab[bt]["delta_t_negative"]["rate"],
        "M2_pump_flow_violation": rate_tab["injected_modifying"]["pump_flow_violation"]["rate"]
                                  - rate_tab[bt]["pump_flow_violation"]["rate"],
        "chw_pump_on": rate_tab[bt]["chw_pump_on"]["rate"]
                       - rate_tab["injected_modifying"]["chw_pump_on"]["rate"],
        "condenser_pump_on": rate_tab[bt]["condenser_pump_on"]["rate"]
                             - rate_tab["injected_modifying"]["condenser_pump_on"]["rate"],
    }

    def _safe(a, d):
        return a / d if d and abs(d) > 1e-12 else float("nan")

    def score(Vr: dict, Vb: dict) -> dict:
        r = lambda V, m: float(meas[m](V).mean())
        pumps = [_safe(r(Vb, p) - r(Vr, p), den[p]) for p in ("chw_pump_on", "condenser_pump_on")]
        return {
            "F1_supply_plus_4to5C": hodges_lehmann(Vr["chw_supply_temp"].ravel(),
                                                   Vb["chw_supply_temp"].ravel()) / DOC_OFFSET_MEAN,
            "F2_delta_t_negative": _safe(r(Vr, "delta_t_negative") - r(Vb, "delta_t_negative"),
                                         den["F2_delta_t_negative"]),
            "M1_pump_statuses_inverted": float(np.nanmean(pumps)) if np.isfinite(pumps).any() else float("nan"),
            "M2_pump_flow_violation": _safe(r(Vr, "pump_flow_violation") - r(Vb, "pump_flow_violation"),
                                            den["M2_pump_flow_violation"]),
        }

    rows = {}
    for row, ref in (("real_falsifying", "benign_all"), ("real_modifying", "benign_all"),
                     ("injected_falsifying", bt), ("injected_modifying", bt), (bt, "benign_all")):
        gr, gb = groups[row], groups[ref]
        pt = score(gr.V, gb.V)
        rng = _rng(boot_seed, f"match|{row}|{ref}")
        boots = {c: np.empty(B) for c in MATCH_COLS}
        for b in range(B):
            s = score(gr.rows(_mbb_rows(gr.n, block, rng)), gb.rows(_mbb_rows(gb.n, block, rng)))
            for c in MATCH_COLS:
                boots[c][b] = s[c]
        sig = {}
        for name in ("falsifying", "modifying"):
            cs = [c for c in MATCH_COLS if SIGNATURE_OF[c] == name]
            sig[name] = {"score": _f(np.mean([pt[c] for c in cs])),
                         "mbb_95": _ci(np.mean([boots[c] for c in cs], axis=0))}
        best = max(sig, key=lambda k: sig[k]["score"] if sig[k]["score"] is not None else -np.inf)
        observed = best if (sig[best]["score"] or -np.inf) >= OBSERVED_MIN_SCORE else "none"
        rows[row] = {"reference": ref,
                     "cells": {c: {"score": _f(pt[c]), "mbb_95": _ci(boots[c])} for c in MATCH_COLS},
                     "signature_scores": sig, "observed_signature": observed,
                     "is_reference_row": not row.startswith("real_")}
    return {"columns": MATCH_COLS, "signature_of_column": SIGNATURE_OF,
            "denominators": {k: _f(v) for k, v in den.items()} | {"F1_supply_plus_4to5C": DOC_OFFSET_MEAN},
            "observed_min_score": OBSERVED_MIN_SCORE, "rows": rows,
            "definition": ("F1 = HL shift(row - ref) of chw_supply_temp / 4.5 degC; F2, M2 = rate "
                           "difference / injected-minus-benign_test rate difference; M1 = mean over "
                           "the two pumps of the normalised drop in the chiller-on pump-on rate. "
                           "1 = documented (injected) effect, 0 = benign-like. Signature score = "
                           "mean of its two columns; observed signature = the higher signature "
                           f"score if >= {OBSERVED_MIN_SCORE}, else 'none'.")}


# ----------------------------------------------------------------------------- coverage
def coverage(stem: str, cfg: dict) -> dict:
    df = load_labeled(stem, cfg["paths"]["processed_dir"])
    w, s = float(cfg["windowing"]["window_s"]), float(cfg["windowing"]["stride_s"])
    ws = df["_window_start"].to_numpy().astype(float)
    if len(ws) == 0:
        return {"n_windows": 0}

    def covered(starts):
        if len(starts) == 0:
            return 0.0
        tot, cur_lo, cur_hi = 0.0, starts[0], starts[0] + w
        for t in starts[1:]:
            if t <= cur_hi:
                cur_hi = max(cur_hi, t + w)
            else:
                tot += cur_hi - cur_lo; cur_lo, cur_hi = t, t + w
        return tot + cur_hi - cur_lo

    d = np.diff(ws)
    gaps = [{"after_window_start": _iso(ws[i]), "next_window_start": _iso(ws[i + 1]),
             "start_to_start_min": _f(d[i] / 60, 2), "uncovered_min": _f((d[i] - w) / 60, 2)}
            for i in np.where(d > GAP_S)[0]]
    labels = df["attack_type"].to_list()
    out = {"n_windows": int(len(ws)), "first_window_start": _iso(ws[0]),
           "last_window_end": _iso(ws[-1] + w),
           "span_h": _f((ws[-1] + w - ws[0]) / 3600, 3),
           "covered_h": _f(covered(ws) / 3600, 3),
           "n_gaps_gt_5min": len(gaps), "gaps_gt_5min": gaps,
           "label_counts": {k: labels.count(k) for k in sorted(set(labels))},
           "nominal_stride_s": s}
    if "power" in df.columns:
        p = df["power"].cast(float).to_numpy()
        on = _chiller_on(p)
        out["n_power_null"] = int((~np.isfinite(p)).sum())
        out["n_chiller_on"] = int(on.sum())
        if on.any():
            out["chiller_on_first"] = _iso(ws[on][0]); out["chiller_on_last_end"] = _iso(ws[on][-1] + w)
            out["chiller_on_covered_h"] = _f(covered(ws[on]) / 3600, 3)
    return out


# ----------------------------------------------------------------------------- agreement
def pump_chiller_agreement(stem_or_group: str, M: np.ndarray, cols: list[str]) -> dict:
    """Pump status versus chiller state over ALL windows with a defined power value."""
    p = M[:, cols.index("power")]
    ok = np.isfinite(p)
    on = p[ok] > POWER_EPS
    out = {"n": int(ok.sum()), "n_chiller_on": int(on.sum())}
    for pump in ("pump_status", "condenser_pump_status"):
        v = M[ok, cols.index(pump)]
        pon = v >= 0.5
        out[pump] = {"agreement": _f(np.mean(pon == on)),
                     "pump_on_given_chiller_on": _f(pon[on].mean()) if on.any() else None,
                     "pump_on_given_chiller_off": _f(pon[~on].mean()) if (~on).any() else None,
                     "table": {"on_on": int((on & pon).sum()), "on_off": int((on & ~pon).sum()),
                               "off_on": int((~on & pon).sum()), "off_off": int((~on & ~pon).sum())}}
    return out


# ----------------------------------------------------------------------------- attribution
def feature_family(f: str) -> str:
    if f.startswith(("ahu_",)):
        return "ahu"
    if f.startswith("vav_"):
        return "vav"
    if f.startswith("outdoor_"):
        return "weather"
    if f.startswith("timing_"):
        return "timing"
    if f in ("hour_sin", "hour_cos", "dow_sin", "dow_cos"):
        return "calendar"
    if f in ("pump_status", "condenser_pump_status", "pump_flow_violation"):
        return "pump"
    if f in ("chw_supply_temp", "supply_temp", "delta_t", "delta_t_negative", "capacity_check",
             "chw_return_temp", "return_temp"):
        return "chw_temperature"
    if f.startswith(("chw_", "condenser_", "cooling_", "chiller_")) or f in (
            "power", "efficiency", "flow_is_missing"):
        return "chiller_other"
    return "network_bacnet"


def attribution_rescore(cfg: dict, model, scaler, columns, split: dict, k: int, block: int,
                        B: int, boot_seed: int, observed: dict, log: ScoreLog) -> dict:
    L = cfg["model"]["seq_len"]
    Xn = scaler.transform(to_matrix(load_labeled(NORMAL, cfg["paths"]["processed_dir"]), columns))
    E_tr, _ = partition_errors(Xn, model, np.array(split["train"]), L)
    chart = MCUSUM(k=cfg["mcusum"]["k"]).fit(E_tr)
    gts = {a: cfg["attack_ground_truth"][a] for a in ("falsifying", "modifying")}
    out = {"reference": "MCUSUM mu0/Sinv fit on Normal train-block within-block errors (as phase5b)",
           "top_k": k, "ground_truths": gts}
    for atype, stem in REAL.items():
        r = error_vectors(stem, cfg, model, scaler, columns)
        E, last = r["E"], r["last_idx"].astype(int)
        df = load_labeled(stem, cfg["paths"]["processed_dir"])
        power = df["power"].cast(float).to_numpy()[last]
        on = _chiller_on(power)
        scores = {"error_topK": E, "corrmax": corrmax_contributions(E, chart.mu0, chart.Sinv)}
        obs = observed.get(f"real_{atype}", "none")
        cap = {"documented_gt": atype, "observed_signature": obs,
               "observed_gt": obs if obs in gts else None, "n_windows": int(len(E)),
               "n_chiller_on": int(on.sum())}
        log.add(detector="error_total", y=r["is_attack"], score=r["total"], window_idx=last,
                attack=atype, protocol="raw_capture_attribution", capture=stem)
        for method, S in scores.items():
            order = np.argsort(-S, axis=1)                       # use_abs=False as phase5b
            rank = np.empty_like(order); rank[np.arange(len(S))[:, None], order] = np.arange(1, S.shape[1] + 1)
            topk_all = top_k_names(S, columns, k, use_abs=False)
            cap[method] = {}
            for scope, m in (("all", np.ones(len(S), bool)), ("chiller_on", on)):
                sel = np.where(m)[0]
                if len(sel) == 0:
                    continue
                tk = [topk_all[i] for i in sel]
                res = {}
                for gname, gt in gts.items():
                    ev = evaluate(tk, gt["direct"], gt["indirect"], k)
                    ds, rs = set(gt["direct"]), set(gt["direct"]) | set(gt["indirect"])
                    dh = np.array([any(f in ds for f in row) for row in tk], float)
                    ih = np.array([any(f in rs for f in row) for row in tk], float)
                    for lbl, h in (("direct", dh), ("indirect", ih)):
                        lo, hi = jeffreys_ci(float(h.sum()), len(h))
                        rng = _rng(boot_seed, f"attr|{stem}|{method}|{scope}|{gname}|{lbl}")
                        bs = [h[_mbb_rows(len(h), block, rng)].mean() for _ in range(B)]
                        ev[f"{lbl}_hit_jeffreys_95"] = [_f(lo), _f(hi)]
                        ev[f"{lbl}_hit_mbb_95"] = _ci(np.array(bs))
                        if scope == "all":
                            log.add(detector=f"hit:{method}|{gname}_gt|{lbl}", y=r["is_attack"],
                                    score=h, window_idx=last, attack=atype,
                                    protocol="raw_capture_attribution", capture=stem)
                    ev["role"] = "+".join(lbl for lbl, ok in (("documented", gname == atype),
                                                              ("observed", gname == obs)) if ok)
                    res[f"{gname}_gt"] = ev
                # which features occupy the top-K slots
                flat = [f for row in tk for f in row]
                uniq, cnt = np.unique(flat, return_counts=True)
                o = np.argsort(-cnt, kind="stable")[:10]
                fam = {}
                for f in flat:
                    fam[feature_family(f)] = fam.get(feature_family(f), 0) + 1
                gt_feats = sorted(set().union(*[set(g["direct"]) | set(g["indirect"]) for g in gts.values()]))
                res["top_features_share_of_windows"] = {str(uniq[i]): _f(cnt[i] / len(tk), 4) for i in o}
                res["family_share_of_topk_slots"] = {kf: _f(v / len(flat), 4) for kf, v in sorted(fam.items())}
                res["gt_feature_rank"] = {
                    f: {"median_rank": _f(np.median(rank[sel, columns.index(f)]), 1),
                        "in_topk_rate": _f(np.mean(rank[sel, columns.index(f)] <= k), 4)}
                    for f in gt_feats if f in columns}
                res["n"] = int(len(sel))
                cap[method][scope] = res
        out[stem] = cap
    return out


# ----------------------------------------------------------------------------- summary md
def _ci_s(ci, nd=3):
    if not ci or ci[0] is None:
        return "--"
    return f"[{ci[0]:.{nd}f}, {ci[1]:.{nd}f}]"


def _v(x, nd=3):
    return "--" if x is None else f"{x:.{nd}f}"


def write_summary(res: dict, path: Path) -> None:
    L = [f"# Phase 16 - injected vs real attack signatures (R2.15)", "",
         f"Seeds (injection draws): {res['settings']['seeds']}; MBB block "
         f"{res['settings']['block']} windows, B={res['settings']['n_boot']}, "
         f"block permutations={res['settings']['n_perm']}. All signature measures use "
         f"chiller-on windows (power > {POWER_EPS}).", ""]
    L += ["## Time coverage", "",
          "| capture | windows | first start (UTC) | last end (UTC) | span h | covered h | gaps > 5 min | chiller-on windows |",
          "|---|---:|---|---|---:|---:|---|---:|"]
    for stem, c in res["time_coverage"].items():
        gaps = "; ".join(f"{g['start_to_start_min']:.1f} min after {g['after_window_start'][11:16]}"
                         for g in c.get("gaps_gt_5min", [])) or "none"
        L.append(f"| {stem} | {c['n_windows']} | {c.get('first_window_start', '')} | "
                 f"{c.get('last_window_end', '')} | {_v(c.get('span_h'), 2)} | {_v(c.get('covered_h'), 2)} | "
                 f"{gaps} | {c.get('n_chiller_on', '--')} |")
    G = list(res["rates"])
    L += ["", "## Signature rates (chiller-on windows; MBB 95% CI)", "",
          "| population | n | delta_t<0 | pump-flow violation | CHW pump on | condenser pump on | supply >= benign median + 4 C |",
          "|---|---:|---|---|---|---|---|"]
    for g in G:
        rr = res["rates"][g]
        cell = lambda m: f"{rr[m]['rate']:.3f} {_ci_s(rr[m]['mbb_95'])}"
        L.append(f"| {g} | {rr['delta_t_negative']['n']} | {cell('delta_t_negative')} | "
                 f"{cell('pump_flow_violation')} | {cell('chw_pump_on')} | {cell('condenser_pump_on')} | "
                 f"{cell('supply_ge_benign_median_plus_4C')} |")
    L += ["", "## Distributions (median [IQR]; MBB 95% CI of the median)", "",
          "| population | supply temp degC | median CI | delta_t degC | median CI |", "|---|---|---|---|---|"]
    for g in G:
        d = res["distributions"][g]
        s, t = d["chw_supply_temp"], d["delta_t"]
        L.append(f"| {g} | {s['median']:.3f} [{s['q25']:.3f}, {s['q75']:.3f}] | {_ci_s(s['median_mbb_95'])} | "
                 f"{t['median']:.3f} [{t['q25']:.3f}, {t['q75']:.3f}] | {_ci_s(t['median_mbb_95'])} |")
    L += ["", "## Two-sample comparisons", "",
          "| comparison | feature | HL shift (x - y) | HL MBB CI | KS | W1 | block-perm p (KS / W1) |",
          "|---|---|---:|---|---:|---:|---|"]
    for comp, feats in res["two_sample"].items():
        for f, c in feats.items():
            p = "n/a (paired)"
            if "p_block_perm_ks" in c:
                p = f"{c['p_block_perm_ks']:.4f} / {c['p_block_perm_w1']:.4f}"
            elif "p_block_perm_ks_max" in c:
                p = f"max {c['p_block_perm_ks_max']:.4f} / {c['p_block_perm_w1_max']:.4f}"
            L.append(f"| {comp} | {f} | {c['hodges_lehmann_shift']:.3f} | {_ci_s(c['hl_mbb_95'])} | "
                     f"{c['ks']:.3f} | {c['w1']:.3f} | {p} |")
    dc = res["documented_shift_check"]
    L += ["", f"Documented falsifying shift: +{DOC_OFFSET_MEAN} degC (U{DOC_OFFSET_RANGE}).", ""]
    for row, c in dc.items():
        L.append(f"- {row}: HL supply shift {c['hl_shift']:.3f} degC, MBB CI {_ci_s(c['hl_mbb_95'])}, "
                 f"{c['fraction_of_documented']:.3f} of documented; CI overlaps [4, 5]: "
                 f"{c['ci_overlaps_documented_range']}")
    sc = res["segment_scan"]
    w = next(iter(sc.values()))["stretch_windows"]
    L += ["", f"## Segment scan: worst {w}-window chiller-on stretch (time-contiguous runs)", "",
          "| population | stretches | max rolling median supply shift degC (start) | shift >= 4 C: all / max run offset / after startup | "
          "joint (shift >= 4 C and median delta_t < 0) | min rolling median delta_t | max delta_t<0 rate | "
          "max CHW pump off | max condenser pump off | max violation |",
          "|---|---:|---|---|---:|---:|---:|---:|---:|---:|"]
    for g, c in sc.items():
        m = c["max_rolling_rate"]
        mo = c["max_run_offset_of_shift_ge_4C_stretch"]
        L.append(f"| {g} | {c['n_stretches']} | {_v(c['max_rolling_median_supply_shift'])} "
                 f"({c['max_shift_stretch_start']}) | {c['n_stretches_median_shift_ge_4C']} / "
                 f"{'--' if mo is None else mo} / {c['n_stretches_shift_ge_4C_after_startup']} | "
                 f"{c['n_stretches_joint_falsifying_signature']} | {_v(c['min_rolling_median_delta_t'])} | "
                 f"{_v(m['delta_t_negative'])} | {_v(m['chw_pump_off'])} | {_v(m['condenser_pump_off'])} | "
                 f"{_v(m['pump_flow_violation'])} |")
    L += ["", next(iter(sc.values()))["note"] + "."]
    sm = res["signature_match"]
    L += ["", "## Signature match matrix (1 = documented/injected effect, 0 = benign-like)", "",
          "| row | " + " | ".join(MATCH_COLS) + " | falsifying sig. | modifying sig. | observed |",
          "|---|" + "---|" * (len(MATCH_COLS) + 3)]
    for row, c in sm["rows"].items():
        cells = " | ".join(f"{_v(c['cells'][m]['score'], 2)} {_ci_s(c['cells'][m]['mbb_95'], 2)}"
                           for m in MATCH_COLS)
        tag = " (reference)" if c["is_reference_row"] else ""
        L.append(f"| {row}{tag} | {cells} | {_v(c['signature_scores']['falsifying']['score'], 2)} | "
                 f"{_v(c['signature_scores']['modifying']['score'], 2)} | {c['observed_signature']} |")
    L += ["", sm["definition"], ""]
    ag = res["pump_chiller_agreement_all_windows"]
    L += ["## Pump status vs chiller state, all windows (agreement = pump on <=> chiller on)", "",
          "| population | n | CHW pump agreement | P(on given chiller on/off) | condenser pump agreement | P(on given chiller on/off) |",
          "|---|---:|---:|---|---:|---|"]
    for g, a in ag.items():
        cp, cc = a["pump_status"], a["condenser_pump_status"]
        L.append(f"| {g} | {a['n']} | {_v(cp['agreement'])} | {_v(cp['pump_on_given_chiller_on'])} / "
                 f"{_v(cp['pump_on_given_chiller_off'])} | {_v(cc['agreement'])} | "
                 f"{_v(cc['pump_on_given_chiller_on'])} / {_v(cc['pump_on_given_chiller_off'])} |")
    at = res["attribution_raw_capture"]
    L += ["", f"## Raw-capture attribution re-score (published model, top-{at['top_k']})", "",
          "| capture | method | scope | n | GT | role | direct hit (MBB CI) | indirect hit | top features (share of windows) |",
          "|---|---|---|---:|---|---|---|---:|---|"]
    for stem in REAL.values():
        cap = at[stem]
        for method in ("error_topK", "corrmax"):
            for scope, rr in cap[method].items():
                top = ", ".join(f"{f} {v:.2f}" for f, v in list(rr["top_features_share_of_windows"].items())[:4])
                for gname in ("falsifying_gt", "modifying_gt"):
                    e = rr[gname]
                    L.append(f"| {stem} | {method} | {scope} | {rr['n']} | {gname} | {e['role'] or '-'} | "
                             f"{e['direct_hit@K']:.3f} {_ci_s(e['direct_hit_mbb_95'])} | "
                             f"{e['indirect_hit@K']:.3f} | {top if gname == 'falsifying_gt' else ''} |")
    L += ["", "## Verdicts (auto-generated)", ""] + [f"- {v}" for v in res["verdicts"]]
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def _fmt(x, spec: str) -> str:
    """Format a JSON number that may be None (a NaN/inf mapped by _f) without crashing."""
    return "--" if x is None else format(x, spec)


def _verdicts(res: dict) -> list[str]:
    out = []
    sm = res["signature_match"]["rows"]
    for row in ("real_falsifying", "real_modifying"):
        c = sm[row]
        f, m = c["signature_scores"]["falsifying"]["score"], c["signature_scores"]["modifying"]["score"]
        doc = row.split("_", 1)[1]
        out.append(f"{row}: falsifying-signature score {_fmt(f, '.2f')}, modifying-signature score "
                   f"{_fmt(m, '.2f')}; observed signature = {c['observed_signature']} "
                   f"(documented attack: {doc}).")
    for row, c in res["documented_shift_check"].items():
        if row.startswith("real_"):
            out.append(f"{row}: supply-temperature HL shift {_fmt(c['hl_shift'], '+.3f')} degC "
                       f"(CI {_ci_s(c['hl_mbb_95'])}) vs documented +{DOC_OFFSET_MEAN}; "
                       f"documented range {'NOT ' if not c['ci_overlaps_documented_range'] else ''}reached.")
    for row in ("real_falsifying", "real_modifying"):
        c = res["segment_scan"][row]
        mo = c["max_run_offset_of_shift_ge_4C_stretch"]
        out.append(f"{row}: worst {c['stretch_windows']}-window stretch has median supply shift "
                   f"{_fmt(c['max_rolling_median_supply_shift'], '+.3f')} degC; "
                   f"{c['n_stretches_median_shift_ge_4C']} of "
                   f"{c['n_stretches']} stretches reach +4 degC, all within "
                   f"{'--' if mo is None else mo} windows of a chiller start "
                   f"({c['n_stretches_shift_ge_4C_after_startup']} after start-up); "
                   f"{c['n_stretches_joint_falsifying_signature']} stretches show the joint pattern "
                   f"(shift >= 4 degC with median delta_t < 0); min stretch median delta_t "
                   f"{_fmt(c['min_rolling_median_delta_t'], '+.3f')} degC.")
    at = res["attribution_raw_capture"].get(REAL["falsifying"], {})
    for method in ("error_topK", "corrmax"):
        rr = at.get(method, {}).get("all")
        if rr:
            obs = at.get("observed_gt")
            s = (f"raw Falsifying windows, {method}: direct/indirect hit vs documented GT "
                 f"{rr['falsifying_gt']['direct_hit@K']:.3f}/{rr['falsifying_gt']['indirect_hit@K']:.3f}")
            if obs:
                s += (f", vs observed-signature ({obs}) GT {rr[obs + '_gt']['direct_hit@K']:.3f}/"
                      f"{rr[obs + '_gt']['indirect_hit@K']:.3f}")
            out.append(s + ".")
    return out


# ----------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default=None)
    ap.add_argument("--seeds", type=int, nargs="*", default=None,
                    help="injection-draw seeds (default: cfg seeds)")
    ap.add_argument("--block", type=int, default=16, help="block length in windows (MBB, permutation)")
    ap.add_argument("--boot", type=int, default=2000, help="moving-block bootstrap replicates")
    ap.add_argument("--perm", type=int, default=2000, help="block-permutation replicates")
    ap.add_argument("--top-k", type=int, default=None, help="attribution K (default cfg shap.top_k_explain)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    t0 = time.perf_counter()

    cfg = load_config(args.config) if args.config else load_config()
    seeds = list(args.seeds) if args.seeds else list(cfg["seeds"])
    k = args.top_k or cfg["shap"]["top_k_explain"]
    boot_seed = int(cfg["seed"])
    res_dir = ensure_dir(cfg["paths"]["results_dir"])
    log = ScoreLog(PHASE)

    model, scaler, columns = load_model(cfg)
    split = load_split(cfg)
    test_idx = np.array(split["test"])
    ndf = load_labeled(NORMAL, cfg["paths"]["processed_dir"])
    Xn_raw = to_matrix(ndf, columns)
    ws_n = ndf["_window_start"].to_numpy().astype(float)

    # --- populations
    groups, ginfo = {}, {}
    groups["benign_all"], ginfo["benign_all"] = real_group("benign_all", NORMAL, "normal", cfg, 0)
    groups["benign_test"], ginfo["benign_test"] = real_group("benign_test", NORMAL, "normal", cfg, 0,
                                                             subset=test_idx)
    for atype in ("falsifying", "modifying"):
        g = injected_group(atype, Xn_raw, columns, ws_n, test_idx, seeds)
        groups[g.name] = g
        ginfo[g.name] = {"n_used": g.n, "n_seeds": g.r, "base": "benign_test", "severity": 1.0}
    for atype, stem in REAL.items():
        groups[f"real_{atype}"], ginfo[f"real_{atype}"] = real_group(f"real_{atype}", stem, atype, cfg, 1)
    assert np.array_equal(groups["benign_test"].widx, groups["injected_falsifying"].widx)
    t_load = time.perf_counter()

    for g in groups.values():
        for f in LOG_FEATS:
            for j in range(g.r):
                log.add(detector=f"value:{f}", y=np.full(g.n, g.y), score=g.V[f][:, j],
                        window_idx=g.widx, seed=(g.seeds[j] if g.seeds else -1), attack=g.attack,
                        severity=(1.0 if g.seeds else float("nan")), protocol=g.name, capture=g.capture)

    # --- rates and distributions
    meas = indicator_measures(float(np.median(groups["benign_all"].V["chw_supply_temp"])))
    rates = {gn: {m: rate_summary(g, fn, args.block, args.boot, boot_seed, m) for m, fn in meas.items()}
             for gn, g in groups.items()}
    dists = {gn: {f: dist_summary(g, f, args.block, args.boot, boot_seed) for f in DIST_FEATS}
             for gn, g in groups.items()}
    t_rates = time.perf_counter()

    # --- two-sample comparisons
    comps = [("real_falsifying", "benign_all", True), ("real_modifying", "benign_all", True),
             ("real_falsifying", "injected_falsifying", True),
             ("real_modifying", "injected_falsifying", True),
             ("injected_falsifying", "benign_test", False), ("injected_modifying", "benign_test", False)]
    two = {}
    for gx, gy, with_p in comps:
        two[f"{gx}_vs_{gy}"] = {f: two_sample(groups[gx], groups[gy], f, args.block, args.boot,
                                              args.perm, boot_seed, with_p) for f in DIST_FEATS}
    shift = {}
    for gx, gy in (("real_falsifying", "benign_all"), ("real_modifying", "benign_all"),
                   ("injected_falsifying", "benign_test")):
        c = two[f"{gx}_vs_{gy}"]["chw_supply_temp"]
        lo, hi = c["hl_mbb_95"]
        shift[gx] = {"reference": gy, "hl_shift": c["hodges_lehmann_shift"], "hl_mbb_95": c["hl_mbb_95"],
                     "documented_mean": DOC_OFFSET_MEAN, "documented_range": list(DOC_OFFSET_RANGE),
                     "fraction_of_documented": _f(c["hodges_lehmann_shift"] / DOC_OFFSET_MEAN),
                     "ci_overlaps_documented_range": bool(hi >= DOC_OFFSET_RANGE[0] and lo <= DOC_OFFSET_RANGE[1]),
                     "ci_excludes_zero": bool(lo > 0 or hi < 0)}
    t_two = time.perf_counter()

    # --- is the documented signature present in ANY stretch of the real captures?
    ref_med = float(np.median(groups["benign_all"].V["chw_supply_temp"]))
    scan = {gn: segment_scan(groups[gn], ref_med, args.block, float(cfg["windowing"]["stride_s"]))
            for gn in ("benign_all", "real_falsifying", "real_modifying")}

    # --- signature match matrix
    match = match_scores(groups, args.block, args.boot, boot_seed, rates)
    observed = {row: c["observed_signature"] for row, c in match["rows"].items()}
    t_match = time.perf_counter()

    # --- supplementary: pump/chiller agreement over all windows; chiller state from the BO
    agree = {}
    agree["benign_all"] = pump_chiller_agreement("benign_all", to_matrix(ndf, SIG_COLS), SIG_COLS)
    agree["benign_test"] = pump_chiller_agreement("benign_test", to_matrix(ndf, SIG_COLS)[test_idx], SIG_COLS)
    ixc = {c: i for i, c in enumerate(columns)}
    Ym = inject("modifying", Xn_raw.copy(), columns, np.random.default_rng(seeds[0]), np.zeros((1, 5)), 1.0)
    agree["injected_modifying"] = pump_chiller_agreement(
        "injected_modifying", Ym[test_idx][:, [ixc[c] for c in SIG_COLS]], SIG_COLS)
    bo = {}
    for atype, stem in REAL.items():
        M = to_matrix(load_labeled(stem, cfg["paths"]["processed_dir"]), SIG_COLS)
        agree[f"real_{atype}"] = pump_chiller_agreement(stem, M, SIG_COLS)
    for name, stem, sub in (("benign_all", NORMAL, None), ("real_falsifying", REAL["falsifying"], None),
                            ("real_modifying", REAL["modifying"], None)):
        M = to_matrix(load_labeled(stem, cfg["paths"]["processed_dir"]), SIG_COLS)
        b = M[:, SIG_COLS.index("chiller_on")]
        on = np.isfinite(b) & (b >= 0.5) & _complete(M, SIG_COLS)
        V = {c: M[on, j] for j, c in enumerate(SIG_COLS)}
        bo[name] = {"n": int(on.sum()),
                    "chw_pump_on": _f(np.mean(V["pump_status"] >= 0.5)),
                    "condenser_pump_on": _f(np.mean(V["condenser_pump_status"] >= 0.5)),
                    "pump_flow_violation": _f(np.mean(V["pump_flow_violation"] >= 0.5)),
                    "delta_t_negative": _f(np.mean(V["delta_t"] < 0)),
                    "supply_median": _f(np.median(V["chw_supply_temp"]))}

    # --- time coverage
    cov = {}
    for f in cfg["files"]:
        stem = Path(f["name"]).stem
        try:
            cov[stem] = coverage(stem, cfg)
        except FileNotFoundError:
            cov[stem] = {"n_windows": 0, "missing": True}
    t_cov = time.perf_counter()

    # --- raw-capture attribution re-score
    attr = attribution_rescore(cfg, model, scaler, columns, split, k, args.block, args.boot,
                               boot_seed, observed, log)
    t_attr = time.perf_counter()

    res = {
        "phase": PHASE,
        "settings": {"seeds": seeds, "block": args.block, "n_boot": args.boot, "n_perm": args.perm,
                     "top_k": k, "power_eps": POWER_EPS,
                     "chiller_on_rule": "power > POWER_EPS (src/features/windowize.py)",
                     "documented_falsifying_offset": {"mean": DOC_OFFSET_MEAN, "range": list(DOC_OFFSET_RANGE)},
                     "bootstrap": "moving-block over time-ordered chiller-on windows; injected "
                                  "populations resample windows with all seed draws attached",
                     "jeffreys": "iid; for injected populations k = seed-averaged count"},
        "groups": ginfo,
        "time_coverage": cov,
        "rates": rates,
        "distributions": dists,
        "two_sample": two,
        "documented_shift_check": shift,
        "segment_scan": scan,
        "signature_match": match,
        "pump_chiller_agreement_all_windows": agree,
        "robustness_chiller_state_from_bo": bo,
        "attribution_raw_capture": attr,
    }
    res["verdicts"] = _verdicts(res)
    res["provenance"] = provenance(cfg)
    out = Path(args.out) if args.out else Path(res_dir) / f"{PHASE}.json"
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2)
    write_summary(res, Path(res_dir) / "phase16_summary.md")
    sp = log.save(res_dir)

    for v in res["verdicts"]:
        print(v)
    print(f"\nwrote {out}\n      {Path(res_dir) / 'phase16_summary.md'}\n      {sp}")
    print(f"timing: load {t_load - t0:.1f}s, rates {t_rates - t_load:.1f}s, two-sample {t_two - t_rates:.1f}s, "
          f"match {t_match - t_two:.1f}s, coverage/agreement {t_cov - t_match:.1f}s, "
          f"attribution {t_attr - t_cov:.1f}s, total {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
