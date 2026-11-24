"""Shared helpers: load the trained TCN-AE and compute per-window reconstruction
error vectors + aligned labels for any pcap. Reused by Phases 4-6.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from src.config import ensure_dir
from src.models.dataset import (Standardizer, block_sequences_indexed, build_sequences,
                                load_labeled, to_matrix)
from src.models.tcn_ae import TCNAutoencoder, reconstruction_error


def load_model(cfg: dict):
    md = Path(cfg["paths"]["results_dir"]) / "model"
    columns = json.load(open(md / "feature_columns.json"))
    scaler = Standardizer.load(md / "scaler.json")
    m = cfg["model"]
    model = TCNAutoencoder(len(columns), m["residual_filters"], m["latent_dim"],
                           m["kernel_size"], tuple(m["dilations"]), m["dropout"])
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model.load_state_dict(torch.load(md / "tcn_ae.pt", map_location=dev, weights_only=True))
    model.to(dev).eval()
    return model, scaler, columns


def load_split(cfg: dict) -> dict:
    md = Path(cfg["paths"]["results_dir"]) / "model"
    return json.load(open(md / "split.json"))


def error_vectors(stem: str, cfg: dict, model, scaler, columns, use_cache: bool = True) -> dict:
    cache_dir = ensure_dir(Path(cfg["paths"]["results_dir"]) / "cache")
    cache = cache_dir / f"{stem}.errors.npz"
    md = Path(cfg["paths"]["results_dir"]) / "model"
    src_parquet = Path(cfg["paths"]["processed_dir"]) / f"{stem}.labeled.parquet"
    # Invalidate if ANY input is newer than the cache (model, scaler, columns, features, seq_len).
    deps = [md / "tcn_ae.pt", md / "scaler.json", md / "feature_columns.json", src_parquet]
    newest = max(p.stat().st_mtime for p in deps if p.exists())
    if use_cache and cache.exists() and cache.stat().st_mtime >= newest:
        z = np.load(cache)  # our own cache; numeric + string arrays only (no pickle)
        if int(z["seq_len"]) == cfg["model"]["seq_len"]:
            return {k: z[k] for k in z.files} | {"feature_names": columns}

    df = load_labeled(stem, cfg["paths"]["processed_dir"])
    X = scaler.transform(to_matrix(df, columns))
    seqs, last = build_sequences(X, cfg["model"]["seq_len"])
    E = reconstruction_error(model, torch.tensor(seqs)).numpy()  # (n, d)
    out = {
        "E": E, "total": E.sum(axis=1),
        "is_attack": df["is_attack"].to_numpy()[last],
        "attack_type": df["attack_type"].to_numpy().astype("U16")[last],  # fixed-width, no pickle
        "window_start": df["_window_start"].to_numpy()[last],
        "last_idx": last,
        "seq_len": np.int64(cfg["model"]["seq_len"]),
    }
    np.savez_compressed(cache, **out)
    return out | {"feature_names": columns}


def partition_errors(X_std: np.ndarray, model, block_idx: np.ndarray, seq_len: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-window reconstruction-error vectors whose causal context stays WITHIN the
    partition's contiguous chunks (no cross-block leakage). Returns (E (n,d), last_idx)."""
    seqs, last = block_sequences_indexed(X_std, block_idx, seq_len)
    if len(seqs) == 0:
        return np.zeros((0, X_std.shape[1])), last
    E = reconstruction_error(model, torch.tensor(seqs)).numpy()
    return E, last
