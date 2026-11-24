"""Shared held-out injection-evaluation utilities.

All detector training and reference fitting use the NORMAL train block; the negatives
and the injection targets come from the disjoint NORMAL test block. This keeps the
evaluation leakage-free. The covert timing pool is filtered to genuine covert windows.
"""
from __future__ import annotations

import numpy as np
import polars as pl

from src.models.dataset import load_labeled, to_matrix
from src.attacks.inject import inject_falsifying, inject_modifying, inject_covert

# Only PERIOD-RELATIVE timing features of the chiller's value-update instants are
# injected (absolute cadence stats iat_mean/std and packet_count are NOT replaced).
# NOTE: the transplanted rows come from another capture, so the covert *injection* mixes
# the channel with its capture of origin (phase13 transplants the same capture's BENIGN
# rows as the control). The within-capture test is phase6b_covert_within.py.
TIMING_COLS = ["timing_iat_err_abs", "timing_frac_ge_0p8",
               "timing_p_minus1", "timing_p_plus1", "timing_peak_score"]
ATTACKS = ["falsifying", "modifying", "covert"]


def normal_raw(cfg: dict, columns: list[str]) -> np.ndarray:
    return to_matrix(load_labeled("Normal-traffic", cfg["paths"]["processed_dir"]), columns)


COVERT_CAPTURES = ["CCA-plaintext", "CCA-hash", "CCA-encryption"]
# The only covert capture in which the documented channel (each 180 s update instant
# shifted by -1 s or +1 s) is observable as a modulation: in CCA-plaintext the chiller's
# values never change, so no update instant is visible at all, and in CCA-encryption
# updates (every 10 s) occur only during the covert segment (phase17_covert_observability).
COVERT_POOL_CAPTURE = "CCA-hash"
MIN_POOL_ROWS = 30
_SEGMENT_ALIASES = {"covert": "covert", "normal": "normal", "benign": "normal"}


def covert_timing_pool(cfg: dict, stem: str = COVERT_POOL_CAPTURE,
                       segment: str = "covert") -> np.ndarray:
    """Timing rows (TIMING_COLS, time order) of one segment of one capture.

    The default (COVERT_POOL_CAPTURE, covert segment) is the injection pool of every
    covert injection experiment: genuine covert windows only (the in-file benign segment
    is dropped), excluding windows whose timing look-back holds fewer than two update
    intervals (all-zero placeholder rows) or starts in a differently labelled window (rows
    that mix covert and benign update intervals). `segment="normal"` (alias "benign") returns the
    same capture's benign segment instead; phase13 transplants those rows as the
    capture-of-origin control for the cross-capture covert injection."""
    if segment not in _SEGMENT_ALIASES:
        raise ValueError(f"segment must be one of {sorted(_SEGMENT_ALIASES)}, got {segment!r}")
    full = load_labeled(stem, cfg["paths"]["processed_dir"])
    keep = full["attack_type"].to_numpy().astype(str) == _SEGMENT_ALIASES[segment]
    if "_timing_ctx_start" in full.columns:
        ctx = full["_timing_ctx_start"].cast(pl.Float64).fill_null(float("nan")).to_numpy()
        ws = full["_window_start"].cast(pl.Float64).to_numpy()
        at = full["attack_type"].to_numpy().astype(str)
        ok = ~np.isnan(ctx)
        k = np.clip(np.searchsorted(ws, np.where(ok, ctx, 0.0), side="right") - 1, 0, len(at) - 1)
        # drop placeholder rows and rows whose look-back starts in a differently labelled window
        keep &= ok & (at[k] == at)
    rows = full.filter(pl.Series(keep)).select(TIMING_COLS).to_numpy()
    # a handful of rows at a label boundary (updates that outlast the documented segment
    # end) is not a sample of the segment's timing: treat as empty
    return rows if len(rows) >= MIN_POOL_ROWS else rows[:0]


def inject(atype: str, Xraw: np.ndarray, columns: list[str], rng: np.random.Generator,
           cov_timing: np.ndarray, severity: float = 1.0) -> np.ndarray:
    """`severity` scales the attack toward its documented magnitude; 1.0 is the exact
    simulation transform (and reproduces published results bit-for-bit)."""
    if atype == "falsifying":
        return inject_falsifying(Xraw, columns, rng, severity)[0]
    if atype == "modifying":
        return inject_modifying(Xraw, columns, rng, severity)[0]
    return inject_covert(Xraw, columns, rng, cov_timing, TIMING_COLS, severity)[0]
