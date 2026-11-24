"""Controlled attack injection in feature space (for rigorous explanation evaluation).

Each function applies an attack's EXACT documented transformation to a matrix of real
NORMAL feature windows, so the injected windows differ from their own normal only by
the attack. This isolates each attack's known feature footprint and gives exact
explanation ground truth (the real captures are cross-day-confounded). Derived features
are recomputed consistently so the injection is physically coherent.

Matrices are (n_windows, n_features) raw (unstandardized) values aligned to `cols`.
"""
from __future__ import annotations

import numpy as np

CAPACITY_SCALE = 500.0
FLOW_EPS = 1.0


def _ix(cols: list[str]) -> dict:
    return {c: i for i, c in enumerate(cols)}


def inject_falsifying(X: np.ndarray, cols: list[str], rng: np.random.Generator,
                      severity: float = 1.0) -> tuple[np.ndarray, set]:
    ix, Y = _ix(cols), X.copy()
    s = ix["chw_supply_temp"]
    # severity scales the documented offset; 1.0 reproduces the simulation exactly and
    # leaves the rng draw sequence unchanged, so published results are bit-identical.
    Y[:, s] = Y[:, s] + rng.uniform(4.0, 5.0, size=len(Y)) * severity   # exact sim: +U(4,5) degC
    mod = {"chw_supply_temp"}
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
    return Y, mod


def inject_modifying(X: np.ndarray, cols: list[str], rng: np.random.Generator,
                     severity: float = 1.0) -> tuple[np.ndarray, set]:
    ix, Y = _ix(cols), X.copy()
    mod = set()
    for p in ["pump_status", "condenser_pump_status"]:
        if p in ix:
            # statuses are window means, so a partial flip is the natural graded form:
            # the attack held the pump inverted for `severity` of the window. At 1.0 this
            # is y + (1-2y) = 1-y, the exact simulation flip.
            Y[:, ix[p]] = Y[:, ix[p]] + severity * (1.0 - 2.0 * Y[:, ix[p]]); mod.add(p)
    if {"pump_flow_violation", "pump_status", "chw_flow"} <= ix.keys():
        pump, flow = Y[:, ix["pump_status"]], Y[:, ix["chw_flow"]]
        Y[:, ix["pump_flow_violation"]] = (((pump < 0.5) & (flow > FLOW_EPS))
                                           | ((pump >= 0.5) & (flow <= FLOW_EPS))).astype(float)
        mod.add("pump_flow_violation")
    return Y, mod


def inject_covert(X: np.ndarray, cols: list[str], rng: np.random.Generator,
                  covert_timing: np.ndarray, timing_cols: list[str],
                  severity: float = 1.0) -> tuple[np.ndarray, set]:
    """Replace timing features with draws from the real covert file's timing rows."""
    ix, Y = _ix(cols), X.copy()
    pool_idx = rng.integers(0, len(covert_timing), size=len(Y))
    mod = set()
    for j, tc in enumerate(timing_cols):
        if tc in ix:
            # interpolate benign -> covert timing; severity 1.0 is the full transplant
            Y[:, ix[tc]] = Y[:, ix[tc]] + severity * (covert_timing[pool_idx, j] - Y[:, ix[tc]])
            mod.add(tc)
    return Y, mod
