"""Phase 4: multivariate CUSUM (MCUSUM) control chart on reconstruction-error vectors.

Crosier's (1988) MCUSUM with a Mahalanobis norm and a reset-after-signal rule so the
chart does not latch (without a reset it stays above the threshold forever once it
alarms, which makes run length and false-alarm rate meaningless).

The in-control reference (mean mu0, Ledoit-Wolf shrinkage inverse covariance Sinv) is
estimated from a TRAIN block of benign reconstruction errors; the threshold H is
calibrated on a DISJOINT, time-ordered CALIBRATION block so autocorrelation is
preserved (an IID bootstrap would understate run length and bias H low).

State recursion (allowance k), reset to 0 after a signal:
    Sx_n = S_{n-1} + (e_n - mu0)
    C_n  = sqrt(Sx_n^T Sinv Sx_n)
    S_n  = 0                     if C_n <= k
           Sx_n (1 - k / C_n)    otherwise
    Y_n  = sqrt(S_n^T Sinv S_n)  -> alarm when Y_n > H, then reset S_n = 0
"""
from __future__ import annotations

import numpy as np
from sklearn.covariance import LedoitWolf


class MCUSUM:
    def __init__(self, k: float = 0.5) -> None:
        self.k = k
        self.mu0: np.ndarray | None = None
        self.Sinv: np.ndarray | None = None
        self.H: float | None = None

    def fit(self, E_normal: np.ndarray) -> "MCUSUM":
        self.mu0 = E_normal.mean(axis=0)
        cov = LedoitWolf().fit(E_normal).covariance_   # well-conditioned (shrinkage)
        self.Sinv = np.linalg.inv(cov)
        return self

    def run(self, E: np.ndarray, H: float | None = None, reset: bool = True) -> dict:
        H = self.H if H is None else H
        d = E.shape[1]
        S = np.zeros(d)
        Y = np.empty(len(E))
        alarms = np.zeros(len(E), dtype=bool)
        for n, e in enumerate(E):
            Sx = S + (e - self.mu0)
            C = float(np.sqrt(max(Sx @ self.Sinv @ Sx, 0.0)))
            S = np.zeros(d) if C <= self.k else Sx * (1.0 - self.k / C)
            y = float(np.sqrt(max(S @ self.Sinv @ S, 0.0)))
            Y[n] = y
            if H is not None and y > H:
                alarms[n] = True
                if reset:
                    S = np.zeros(d)   # forget after a signal
        first = int(np.argmax(alarms)) if alarms.any() else -1
        return {"Y": Y, "alarm": alarms, "first_alarm": first, "H": H, "n_alarms": int(alarms.sum())}

    def calibrate_h(self, E_calib_ordered: np.ndarray, target_arl0: float,
                    n_iter: int = 30) -> float:
        """Binary-search H so the empirical in-control ARL (len / #alarms) on the
        time-ordered calibration stream ~ target_arl0. Preserves autocorrelation."""
        L = len(E_calib_ordered)

        def arl(H: float) -> float:
            a = self.run(E_calib_ordered, H, reset=True)["n_alarms"]
            return L / a if a > 0 else float("inf")

        lo, hi = 0.0, 1.0
        for _ in range(40):
            if arl(hi) >= target_arl0:
                break
            hi *= 1.5
        for _ in range(n_iter):
            mid = 0.5 * (lo + hi)
            if arl(mid) < target_arl0:
                lo = mid
            else:
                hi = mid
        self.H = 0.5 * (lo + hi)
        return self.H
