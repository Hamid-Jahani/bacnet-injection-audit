"""Dataset assembly: union feature schema across files, standardize on normal,
and build fixed-length sequences for the TCN autoencoder.

A consistent master feature list is shared across all pcaps (covert files lack the
chiller physical columns; those become null and are imputed to the normal median).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

META_COLS = {"_window_start", "_window_end", "_timing_ctx_start", "attack_type",
             "attack_code", "is_attack"}


def feature_columns(df: pl.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in META_COLS]


def load_labeled(stem: str, processed_dir: str | Path) -> pl.DataFrame:
    return pl.read_parquet(Path(processed_dir) / f"{stem}.labeled.parquet").sort("_window_start")


def master_features(stems: list[str], processed_dir: str | Path) -> list[str]:
    cols: set[str] = set()
    for s in stems:
        cols |= set(feature_columns(load_labeled(s, processed_dir)))
    return sorted(cols)


def to_matrix(df: pl.DataFrame, columns: list[str]) -> np.ndarray:
    """Reindex to master columns (missing -> null) and return float matrix with NaNs."""
    out = df
    for c in columns:
        if c not in out.columns:
            out = out.with_columns(pl.lit(None, dtype=pl.Float64).alias(c))
    return out.select([pl.col(c).cast(pl.Float64) for c in columns]).to_numpy()


class Standardizer:
    """Median-impute + z-score, fit on the normal training matrix."""

    def __init__(self, clip: float = 10.0) -> None:
        self.median: np.ndarray | None = None
        self.mean: np.ndarray | None = None
        self.std: np.ndarray | None = None
        self.columns: list[str] | None = None
        self.clip = clip

    def fit(self, X: np.ndarray, columns: list[str]) -> "Standardizer":
        self.columns = columns
        self.median = np.nanmedian(X, axis=0)
        self.median = np.where(np.isnan(self.median), 0.0, self.median)
        Xi = self._impute(X)
        self.mean = Xi.mean(axis=0)
        self.std = Xi.std(axis=0)
        self.std = np.where(self.std < 1e-8, 1.0, self.std)
        return self

    def _impute(self, X: np.ndarray) -> np.ndarray:
        idx = np.where(np.isnan(X))
        Xi = X.copy()
        Xi[idx] = np.take(self.median, idx[1])
        return Xi

    def transform(self, X: np.ndarray) -> np.ndarray:
        z = (self._impute(X) - self.mean) / self.std
        return np.clip(z, -self.clip, self.clip)

    def save(self, path: str | Path) -> None:
        json.dump({"columns": self.columns, "median": self.median.tolist(),
                   "mean": self.mean.tolist(), "std": self.std.tolist(), "clip": self.clip},
                  open(path, "w"))

    @classmethod
    def load(cls, path: str | Path) -> "Standardizer":
        d = json.load(open(path))
        s = cls(clip=d.get("clip", 10.0))
        s.columns = d["columns"]
        s.median = np.array(d["median"]); s.mean = np.array(d["mean"]); s.std = np.array(d["std"])
        return s


def time_blocks(n: int, fracs: tuple[float, float, float] = (0.7, 0.15, 0.15),
                embargo: int = 0, n_blocks: int = 20) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Interleaved leakage-free split. The capture is cut into `n_blocks` contiguous
    chunks; the test and calibrate chunks are placed at EVENLY-SPREAD interior positions
    across the timeline (so each partition spans the full diurnal cycle, unlike a
    contiguous split that would put the night-time chiller-off period entirely in one
    partition), and the remaining chunks are train. Sequences are built within chunks,
    so chunk adjacency does not leak; `embargo` optionally drops the first windows of
    each chunk for extra margin."""
    bounds = np.linspace(0, n, n_blocks + 1).astype(int)
    n_test = max(1, round(n_blocks * fracs[2]))
    n_calib = max(1, round(n_blocks * fracs[1]))
    test_pos = set(np.unique(np.linspace(0, n_blocks - 1, n_test + 2)[1:-1].round().astype(int)).tolist())
    rest = [b for b in range(n_blocks) if b not in test_pos]
    cal_sel = np.unique(np.linspace(0, len(rest) - 1, n_calib + 2)[1:-1].round().astype(int))
    calib_pos = set(int(rest[i]) for i in cal_sel)
    idx: list[list[int]] = [[], [], []]
    for b in range(n_blocks):
        lab = 2 if b in test_pos else (1 if b in calib_pos else 0)
        lo = bounds[b] + (embargo if b > 0 else 0)
        idx[lab].extend(range(lo, bounds[b + 1]))
    return tuple(np.array(sorted(v)) for v in idx)  # type: ignore


def adapt_blocks(n: int, val_frac: float = 0.2, n_blocks: int = 10,
                 min_block: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Interleaved adapt-train / adapt-val split of a target capture's benign ADAPTATION
    windows, given as time-ordered positions 0..n-1.

    Used by the cross-capture adaptation study: whatever is fitted to the target capture
    (scaler, chart reference, autoencoder weights) is fitted on adapt-train only, and the
    alarm threshold is then set on the disjoint adapt-val chunks, so no threshold is chosen
    in-sample. The n positions are cut into `n_blocks` contiguous chunks (fewer when a chunk
    would be shorter than `min_block` positions); round(n_blocks * val_frac) of them (at
    least 1, at most n_blocks - 1), at evenly spread INTERIOR positions, are adapt-val and
    the rest adapt-train (the placement rule of time_blocks). Sequences are later built
    within chunks, so chunk adjacency does not leak.

    Returns (train_pos, val_pos): sorted int arrays of positions in [0, n). The caller maps
    them to window indices, e.g. adapt_idx[train_pos]."""
    if n < 2:
        raise ValueError(f"adapt_blocks needs at least 2 positions, got {n}")
    nb = int(n_blocks)
    if min_block > 0:
        nb = min(nb, n // int(min_block))
    nb = max(2, min(nb, n))
    n_val = int(min(nb - 1, max(1, round(nb * val_frac))))
    bounds = np.linspace(0, n, nb + 1).astype(int)
    val_chunks = set(np.unique(np.linspace(0, nb - 1, n_val + 2)[1:-1].round().astype(int)).tolist())
    tr: list[int] = []
    va: list[int] = []
    for b in range(nb):
        (va if b in val_chunks else tr).extend(range(bounds[b], bounds[b + 1]))
    return np.array(tr, dtype=int), np.array(va, dtype=int)


def contiguous_runs(idx: np.ndarray) -> list[np.ndarray]:
    """Split a sorted index array into maximal runs of consecutive integers."""
    idx = np.sort(idx)
    if len(idx) == 0:
        return []
    return np.split(idx, np.where(np.diff(idx) > 1)[0] + 1)


def build_sequences_in_blocks(X_full: np.ndarray, block_idx: np.ndarray, seq_len: int) -> np.ndarray:
    """Build stride-1 sequences WITHIN each contiguous run of block_idx, so no sequence
    crosses a gap between interleaved chunks (which would mix time-discontinuous windows)."""
    out = []
    for run in contiguous_runs(np.asarray(block_idx)):
        if len(run) >= seq_len:
            Xr = X_full[run]
            for i in range(len(run) - seq_len + 1):
                out.append(Xr[i:i + seq_len])
    if not out:
        return np.zeros((0, seq_len, X_full.shape[1]), dtype=np.float32)
    return np.stack(out).astype(np.float32)


def block_sequences_indexed(X_full: np.ndarray, block_idx: np.ndarray,
                            seq_len: int) -> tuple[np.ndarray, np.ndarray]:
    """Like build_sequences_in_blocks but also returns, for each sequence, the ORIGINAL
    window index of its last (responsible) window. Used to compute per-window error
    vectors whose causal context never crosses a chunk boundary (no cross-block leakage)."""
    seqs, last = [], []
    for run in contiguous_runs(np.asarray(block_idx)):
        if len(run) >= seq_len:
            Xr = X_full[run]
            for i in range(len(run) - seq_len + 1):
                seqs.append(Xr[i:i + seq_len]); last.append(int(run[i + seq_len - 1]))
    if not seqs:
        return (np.zeros((0, seq_len, X_full.shape[1]), dtype=np.float32), np.array([], dtype=int))
    return np.stack(seqs).astype(np.float32), np.array(last, dtype=int)


def build_sequences(X: np.ndarray, seq_len: int) -> tuple[np.ndarray, np.ndarray]:
    """Sliding sequences (stride 1). Returns (N, seq_len, d) and the index of the
    last window in each sequence (the window each sequence is responsible for)."""
    n0 = X.shape[0]
    if n0 < seq_len:
        # Left-pad to one sequence; it is responsible for the original last window.
        pad = np.repeat(X[:1], seq_len - n0, axis=0)
        seqs = np.concatenate([pad, X], axis=0)[None, :, :]
        return seqs.astype(np.float32), np.array([n0 - 1])
    seqs = np.stack([X[i:i + seq_len] for i in range(n0 - seq_len + 1)])
    last_idx = np.arange(seq_len - 1, n0)  # indices into the original (length-n0) arrays
    return seqs.astype(np.float32), last_idx
