"""Reusable in-memory TCN-autoencoder training with a leakage-free, time-blocked
normal split. Returns the train/calibrate/test window blocks so every downstream
stage (MCUSUM calibration, baseline scoring, injection eval) uses held-out data.

`fit_tcn` is the low-level trainer (any matrix, any index sets, optional warm start);
`train_tcn` keeps the original interface used by the published pipeline.
"""
from __future__ import annotations

import os
import random

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.config import get_device
from src.models.dataset import (Standardizer, build_sequences_in_blocks, load_labeled,
                                master_features, time_blocks, to_matrix)
from src.models.tcn_ae import TCNAutoencoder


def seed_everything(seed: int, threads: int | None = None) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    n = threads or int(os.environ.get("BACNET_TORCH_THREADS", "0") or 0)
    if n > 0:
        torch.set_num_threads(n)
    try:
        torch.use_deterministic_algorithms(True)
    except Exception:
        pass


def latent_for(n_features: int, default: int = 16) -> int:
    """Bottleneck rule: a latent layer must be narrower than the input. The published
    71/63/24-D models keep the configured width (16); low-dimensional inputs (the 5
    timing features) get max(2, d // 2)."""
    return default if n_features > default else max(2, n_features // 2)


def fit_tcn(Xs: np.ndarray, train_idx: np.ndarray, val_idx: np.ndarray, model_cfg: dict,
            seed: int, *, latent: int | None = None, init_state: dict | None = None,
            lr: float | None = None, max_epochs: int | None = None,
            device: str | None = None, return_history: bool = False):
    """Train a TCN-AE on stride-1 sequences built WITHIN the contiguous runs of
    `train_idx` of the standardized matrix `Xs`, early-stopping on sequences built
    within `val_idx`. Returns the best-validation model (eval mode), plus a per-epoch
    history dict when `return_history` is set."""
    seed_everything(seed)
    m = model_cfg
    dev = device or get_device()
    seq_len = m["seq_len"]
    d = Xs.shape[1]
    tr = torch.tensor(build_sequences_in_blocks(Xs, train_idx, seq_len))
    va = torch.tensor(build_sequences_in_blocks(Xs, val_idx, seq_len))
    if len(tr) == 0 or len(va) == 0:
        raise ValueError(f"not enough contiguous windows for seq_len={seq_len} "
                         f"(train seqs {len(tr)}, val seqs {len(va)})")
    g = torch.Generator().manual_seed(seed)
    tr_dl = DataLoader(TensorDataset(tr), batch_size=m["batch_size"], shuffle=True, generator=g)

    lat = latent if latent is not None else latent_for(d, m["latent_dim"])
    model = TCNAutoencoder(d, m["residual_filters"], lat, m["kernel_size"],
                           tuple(m["dilations"]), m["dropout"]).to(dev)
    if init_state is not None:
        model.load_state_dict(init_state)
    opt = torch.optim.Adam(model.parameters(), lr=lr if lr is not None else m["lr"])
    lf = torch.nn.MSELoss()
    vax = va.transpose(1, 2).to(dev)
    trx = tr.transpose(1, 2).to(dev)
    hist = {"train_loss": [], "train_mse_eval": [], "val_mse": [],
            "train_last_mse_eval": [], "val_last_mse": []}
    best, best_state, patience, best_epoch = float("inf"), None, 0, -1
    for epoch in range(max_epochs if max_epochs is not None else m["max_epochs"]):
        model.train()
        run, nb = 0.0, 0
        for (xb,) in tr_dl:
            xb = xb.transpose(1, 2).to(dev)
            opt.zero_grad(); loss = lf(model(xb), xb); loss.backward(); opt.step()
            run += float(loss.item()); nb += 1
        model.eval()
        with torch.no_grad():
            vrec = model(vax)
            vl = lf(vrec, vax).item()
            if return_history:
                trec = model(trx)
                hist["train_loss"].append(run / max(nb, 1))
                hist["train_mse_eval"].append(lf(trec, trx).item())
                hist["val_mse"].append(vl)
                hist["train_last_mse_eval"].append(lf(trec[..., -1], trx[..., -1]).item())
                hist["val_last_mse"].append(lf(vrec[..., -1], vax[..., -1]).item())
        if vl < best - 1e-5:
            best, patience, best_epoch = vl, 0, epoch
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience += 1
            if patience >= m["early_stop_patience"]:
                break
    if best_state:
        model.load_state_dict(best_state)
    model = model.to(dev).eval()
    if return_history:
        hist["best_epoch"] = best_epoch
        hist["epochs_run"] = len(hist["val_mse"])
        hist["n_train_seqs"] = int(len(tr)); hist["n_val_seqs"] = int(len(va))
        return model, hist
    return model


def train_tcn(cfg: dict, seed: int, normal_stem: str, all_stems: list[str],
              columns: list[str] | None = None, return_history: bool = False):
    """Fit the scaler on the TRAIN block only and train the TCN-AE on it, validating on
    the held-out calibration chunks. Returns
    (model, scaler, columns, (train_idx, calib_idx, test_idx)) [+ history].

    `columns` overrides the master feature set (used by the ablation studies, where the
    autoencoder's input width changes); None keeps the full set."""
    proc = cfg["paths"]["processed_dir"]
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
    out = fit_tcn(Xs_full, train_idx, calib_idx, cfg["model"], seed,
                  device=get_device(cfg), return_history=return_history)
    if return_history:
        model, hist = out
        return model, scaler, columns, (train_idx, calib_idx, test_idx), hist
    return out, scaler, columns, (train_idx, calib_idx, test_idx)
