"""Reusable in-memory TCN-autoencoder training with a leakage-free, time-contiguous
normal split. Returns the train/calibrate/test window blocks so every downstream
stage (MCUSUM calibration, baseline scoring, injection eval) uses held-out data.
"""
from __future__ import annotations

import os
import random

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.models.dataset import (Standardizer, build_sequences_in_blocks, load_labeled,
                                master_features, time_blocks, to_matrix)
from src.models.tcn_ae import TCNAutoencoder


def seed_everything(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass


def train_tcn(cfg: dict, seed: int, normal_stem: str, all_stems: list[str],
              columns: list[str] | None = None):
    """Fit the scaler on the TRAIN block only and train the TCN-AE on it with a
    contiguous (non-overlapping) validation tail. Returns
    (model, scaler, columns, (train_idx, calib_idx, test_idx)).

    `columns` overrides the master feature set (used by the ablation study, where the
    autoencoder's input width changes); None keeps the full set."""
    seed_everything(seed)
    m = cfg["model"]
    proc = cfg["paths"]["processed_dir"]
    seq_len = m["seq_len"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    if columns is None:
        columns = master_features(all_stems, proc)
    normal = load_labeled(normal_stem, proc)
    Xn = to_matrix(normal, columns)
    # embargo=0 is safe: sequences are built WITHIN chunks, so train/calib/test
    # sequences never share a target window even across an adjacent boundary.
    train_idx, calib_idx, test_idx = time_blocks(
        len(Xn), tuple(cfg["split"]["fractions"]), embargo=0)

    scaler = Standardizer().fit(Xn[train_idx], columns)     # fit on TRAIN only
    Xs_full = scaler.transform(Xn)
    # sequences built WITHIN contiguous chunks; validate on the held-out calib chunks
    tr = torch.tensor(build_sequences_in_blocks(Xs_full, train_idx, seq_len))
    va = torch.tensor(build_sequences_in_blocks(Xs_full, calib_idx, seq_len))
    g = torch.Generator().manual_seed(seed)
    tr_dl = DataLoader(TensorDataset(tr), batch_size=m["batch_size"], shuffle=True, generator=g)

    model = TCNAutoencoder(len(columns), m["residual_filters"], m["latent_dim"],
                           m["kernel_size"], tuple(m["dilations"]), m["dropout"]).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=m["lr"])
    lf = torch.nn.MSELoss()
    best, best_state, patience = float("inf"), None, 0
    for _ in range(m["max_epochs"]):
        model.train()
        for (xb,) in tr_dl:
            xb = xb.transpose(1, 2).to(dev)
            opt.zero_grad(); loss = lf(model(xb), xb); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            vl = lf(model(va.transpose(1, 2).to(dev)), va.transpose(1, 2).to(dev)).item()
        if vl < best - 1e-5:
            best, best_state, patience = vl, {k: v.cpu().clone() for k, v in model.state_dict().items()}, 0
        else:
            patience += 1
            if patience >= m["early_stop_patience"]:
                break
    if best_state:
        model.load_state_dict(best_state)
    return model.to(dev).eval(), scaler, columns, (train_idx, calib_idx, test_idx)
