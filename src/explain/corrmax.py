"""Base-paper attribution: additive decomposition of the Mahalanobis (MCUSUM) statistic.

The squared statistic G^2 = (e-mu0)^T Sinv (e-mu0) decomposes exactly into per-feature
contributions c_j = (e-mu0)_j * [Sinv (e-mu0)]_j, with sum_j c_j = G^2 (the corr-max /
MYT diagnostic). Larger c_j => feature j contributed more to the detected deviation.
This is the corr-max counterpart we compare SHAP against.
"""
from __future__ import annotations

import numpy as np


def corrmax_contributions(E: np.ndarray, mu0: np.ndarray, Sinv: np.ndarray) -> np.ndarray:
    """(n, d) per-feature contributions to the Mahalanobis statistic for each row."""
    dev = E - mu0
    proj = dev @ Sinv          # (n, d)
    return dev * proj           # elementwise; rows sum to G^2
