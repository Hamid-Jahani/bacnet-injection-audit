"""Long-format per-window score log, saved next to each phase's JSON so that every
statistic in the paper can be recomputed without retraining.

Columns: phase, protocol, feature_set, capture, attack, severity, seed, detector,
window_idx, y, score
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

from src.config import ensure_dir

SCHEMA = {"phase": pl.Utf8, "protocol": pl.Utf8, "feature_set": pl.Utf8, "capture": pl.Utf8,
          "attack": pl.Utf8, "severity": pl.Float64, "seed": pl.Int64, "detector": pl.Utf8,
          "window_idx": pl.Int64, "y": pl.Int8, "score": pl.Float64}


class ScoreLog:
    def __init__(self, phase: str) -> None:
        self.phase = phase
        self._parts: list[pl.DataFrame] = []

    def add(self, *, detector: str, y, score, window_idx=None, seed: int = -1,
            attack: str = "", severity: float = float("nan"), protocol: str = "",
            feature_set: str = "", capture: str = "") -> None:
        y = np.asarray(y).astype(np.int8); score = np.asarray(score, float)
        n = len(y)
        wi = np.arange(n) if window_idx is None else np.asarray(window_idx, np.int64)
        self._parts.append(pl.DataFrame({
            "phase": [self.phase] * n, "protocol": [protocol] * n,
            "feature_set": [feature_set] * n, "capture": [capture] * n,
            "attack": [attack] * n, "severity": np.full(n, severity, float),
            "seed": np.full(n, seed, np.int64), "detector": [detector] * n,
            "window_idx": wi, "y": y, "score": score}, schema=SCHEMA))

    def frame(self) -> pl.DataFrame:
        if not self._parts:
            return pl.DataFrame(schema=SCHEMA)
        return pl.concat(self._parts, how="vertical")

    def save(self, results_dir: str | Path) -> Path:
        out = ensure_dir(Path(results_dir) / "scores") / f"{self.phase}.parquet"
        self.frame().write_parquet(out, compression="zstd")
        return out


def load_scores(results_dir: str | Path, phase: str) -> pl.DataFrame:
    return pl.read_parquet(Path(results_dir) / "scores" / f"{phase}.parquet")
