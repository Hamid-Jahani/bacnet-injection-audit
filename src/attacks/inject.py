"""Controlled attack injection in feature space (for rigorous explanation evaluation).

Each function applies an attack's documented transformation (dataset documentation:
Moosavi et al., Data in Brief 2024, and its simulation notebooks) to a matrix of real
NORMAL feature windows, so the injected windows differ from their own normal only by
the attack. Derived features are recomputed with the same rules as
src/features/windowize.py:_add_derived so the injection is internally consistent.

Severity s in [0, 1] scales each attack toward its documented magnitude:
  falsifying  chw_supply_temp += s * U(4, 5) degC
  modifying   each pump status y -> y + s (1 - 2y). Statuses are window means of a
              binary signal, so this equals holding the pump inverted for a fraction s of
              the window (benign chiller-on statuses are constant 0 or 1). The derived
              pump_flow_violation uses the pipeline's 0.5 cut-off and therefore switches
              at s = 0.5.
  covert      period-relative timing columns interpolated toward rows drawn from a covert
              pool: Y + s (pool - Y).

Matrices are (n_windows, n_features) raw (unstandardized) values aligned to `cols`.
"""
from __future__ import annotations

import numpy as np

CAPACITY_SCALE = 500.0
FLOW_EPS = 1.0


def _ix(cols: list[str]) -> dict:
    return {c: i for i, c in enumerate(cols)}


def recompute_falsifying_derived(Y: np.ndarray, ix: dict) -> set:
    """Recompute the features derived from chw_supply_temp in place; returns the set of
    columns written."""
    mod = set()
    if "chw_supply_temp" not in ix:
        return mod
    s = ix["chw_supply_temp"]
    if {"delta_t", "chw_return_temp"} <= ix.keys():
        Y[:, ix["delta_t"]] = Y[:, ix["chw_return_temp"]] - Y[:, s]; mod.add("delta_t")
        if "delta_t_negative" in ix:
            Y[:, ix["delta_t_negative"]] = (Y[:, ix["delta_t"]] < 0).astype(float); mod.add("delta_t_negative")
        if {"capacity_check", "cooling_tons", "chw_flow"} <= ix.keys():
            Y[:, ix["capacity_check"]] = (Y[:, ix["cooling_tons"]]
                - Y[:, ix["chw_flow"]] * np.clip(Y[:, ix["delta_t"]], 0, None) / CAPACITY_SCALE)
            mod.add("capacity_check")
    if "supply_temp" in ix:
        Y[:, ix["supply_temp"]] = Y[:, s]; mod.add("supply_temp")
    return mod


def recompute_pump_violation(Y: np.ndarray, ix: dict) -> set:
    if {"pump_flow_violation", "pump_status", "chw_flow"} <= ix.keys():
        pump, flow = Y[:, ix["pump_status"]], Y[:, ix["chw_flow"]]
        Y[:, ix["pump_flow_violation"]] = (((pump < 0.5) & (flow > FLOW_EPS))
                                           | ((pump >= 0.5) & (flow <= FLOW_EPS))).astype(float)
        return {"pump_flow_violation"}
    return set()


def inject_falsifying(X: np.ndarray, cols: list[str], rng: np.random.Generator,
                      severity: float = 1.0) -> tuple[np.ndarray, set]:
    ix, Y = _ix(cols), X.copy()
    s = ix["chw_supply_temp"]
    # severity scales the documented offset; 1.0 reproduces the simulation exactly and
    # leaves the rng draw sequence unchanged, so published results are bit-identical.
    Y[:, s] = Y[:, s] + rng.uniform(4.0, 5.0, size=len(Y)) * severity   # exact sim: +U(4,5) degC
    mod = {"chw_supply_temp"} | recompute_falsifying_derived(Y, ix)
    return Y, mod


def inject_modifying(X: np.ndarray, cols: list[str], rng: np.random.Generator,
                     severity: float = 1.0) -> tuple[np.ndarray, set]:
    ix, Y = _ix(cols), X.copy()
    mod = set()
    for p in ["pump_status", "condenser_pump_status"]:
        if p in ix:
            Y[:, ix[p]] = Y[:, ix[p]] + severity * (1.0 - 2.0 * Y[:, ix[p]]); mod.add(p)
    mod |= recompute_pump_violation(Y, ix)
    return Y, mod


def inject_covert(X: np.ndarray, cols: list[str], rng: np.random.Generator,
                  covert_timing: np.ndarray, timing_cols: list[str],
                  severity: float = 1.0) -> tuple[np.ndarray, set]:
    """Interpolate timing features toward rows drawn from `covert_timing` (a pool of
    timing rows, covert or - for the benign-transplant control - benign)."""
    ix, Y = _ix(cols), X.copy()
    pool_idx = rng.integers(0, len(covert_timing), size=len(Y))
    mod = set()
    for j, tc in enumerate(timing_cols):
        if tc in ix:
            Y[:, ix[tc]] = Y[:, ix[tc]] + severity * (covert_timing[pool_idx, j] - Y[:, ix[tc]])
            mod.add(tc)
    return Y, mod


def substitute_features(X: np.ndarray, cols: list[str], donor_rows: np.ndarray,
                        feats: list[str], recompute: str | None = None) -> tuple[np.ndarray, set]:
    """Benign-to-benign control: replace `feats` of each window with the same features of
    a donor window (donor_rows[i] is the raw row given to window i), then recompute the
    derived features of the named attack family ("falsifying" or "modifying")."""
    ix, Y = _ix(cols), X.copy()
    mod = set()
    for f in feats:
        if f in ix:
            Y[:, ix[f]] = donor_rows[:, ix[f]]; mod.add(f)
    if recompute == "falsifying":
        mod |= recompute_falsifying_derived(Y, ix)
    elif recompute == "modifying":
        mod |= recompute_pump_violation(Y, ix)
    return Y, mod
