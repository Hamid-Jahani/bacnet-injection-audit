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

# Only PERIOD-RELATIVE timing features are injected (absolute cadence stats
# iat_mean/std, packet_count are NOT replaced). NOTE: even these period-relative
# columns still differ between the covert capture and the Normal capture as a
# CAPTURE-OF-ORIGIN artifact (the covert capture's own benign timing already sits
# near the covert values), so the covert *injection* AUC overstates detectability.
# The honest covert measure is the within-capture test in phase6b_covert_within.py
# (genuine covert vs the same capture's benign segment), which is hard and
# capture-dependent (near-chance to ~1.0 depending on the on-wire period).
TIMING_COLS = ["timing_iat_err_abs", "timing_frac_ge_0p8",
               "timing_p_minus1", "timing_p_plus1", "timing_peak_score"]
ATTACKS = ["falsifying", "modifying", "covert"]


def normal_raw(cfg: dict, columns: list[str]) -> np.ndarray:
    return to_matrix(load_labeled("Normal-traffic", cfg["paths"]["processed_dir"]), columns)


def covert_timing_pool(cfg: dict) -> np.ndarray:
    """Genuine covert-window timing rows only (M4: drop the in-file normal segment)."""
    cca = load_labeled("CCA-plaintext", cfg["paths"]["processed_dir"]).filter(
        pl.col("attack_type") == "covert")
    return cca.select(TIMING_COLS).to_numpy()


def inject(atype: str, Xraw: np.ndarray, columns: list[str], rng: np.random.Generator,
           cov_timing: np.ndarray, severity: float = 1.0) -> np.ndarray:
    """`severity` scales the attack toward its documented magnitude; 1.0 is the exact
    simulation transform (and reproduces published results bit-for-bit)."""
    if atype == "falsifying":
        return inject_falsifying(Xraw, columns, rng, severity)[0]
    if atype == "modifying":
        return inject_modifying(Xraw, columns, rng, severity)[0]
    return inject_covert(Xraw, columns, rng, cov_timing, TIMING_COLS, severity)[0]
