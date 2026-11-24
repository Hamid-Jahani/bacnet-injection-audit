"""Phase 3: train the TCN autoencoder on NORMAL windows and sanity-check.

Saves model + standardizer + master feature columns, and writes the train/val loss
curve and the validation reconstruction-error distribution (base-paper Figs 6-7).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.config import load_config, ensure_dir
from src.models.dataset import (Standardizer, build_sequences_in_blocks, load_labeled,
                                master_features, time_blocks, to_matrix)
from src.models.train import seed_everything
from src.models.tcn_ae import TCNAutoencoder, reconstruction_error


def train(cfg: dict, normal_stem: str, all_stems: list[str]) -> None:
    seed_everything(cfg["seed"])
    m = cfg["model"]
    seq_len = m["seq_len"]
    proc = cfg["paths"]["processed_dir"]
    model_dir = ensure_dir(Path(cfg["paths"]["results_dir"]) / "model")
    fig_dir = ensure_dir(Path(cfg["paths"]["results_dir"]) / "figures")

    columns = master_features(all_stems, proc)
    json.dump(columns, open(model_dir / "feature_columns.json", "w"))

    normal = load_labeled(normal_stem, proc)
    Xn = to_matrix(normal, columns)
    train_idx, calib_idx, test_idx = time_blocks(len(Xn), tuple(cfg["split"]["fractions"]), embargo=0)
    json.dump({"train": train_idx.tolist(), "calib": calib_idx.tolist(), "test": test_idx.tolist()},
              open(model_dir / "split.json", "w"))

    scaler = Standardizer().fit(Xn[train_idx], columns)   # fit on TRAIN block only
    scaler.save(model_dir / "scaler.json")
    Xs_full = scaler.transform(Xn)
    # sequences within contiguous chunks; validate on held-out calib chunks
    seqs_t = torch.tensor(build_sequences_in_blocks(Xs_full, train_idx, seq_len))
    va_t = torch.tensor(build_sequences_in_blocks(Xs_full, calib_idx, seq_len))
    g = torch.Generator().manual_seed(cfg["seed"])
    tr_dl = DataLoader(TensorDataset(seqs_t), batch_size=m["batch_size"], shuffle=True, generator=g)
    va_dl = DataLoader(TensorDataset(va_t), batch_size=m["batch_size"])

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = TCNAutoencoder(len(columns), m["residual_filters"], m["latent_dim"],
                           m["kernel_size"], tuple(m["dilations"]), m["dropout"]).to(dev)
    print(f"training on {dev}")
    opt = torch.optim.Adam(model.parameters(), lr=m["lr"])
    loss_fn = torch.nn.MSELoss()

    best, patience, tr_hist, va_hist = float("inf"), 0, [], []
    for epoch in range(m["max_epochs"]):
        model.train(); tl = 0.0
        for (xb,) in tr_dl:
            xb = xb.transpose(1, 2).to(dev)  # (B, d, T)
            opt.zero_grad()
            loss = loss_fn(model(xb), xb)
            loss.backward(); opt.step()
            tl += loss.item() * xb.size(0)
        model.eval(); vl = 0.0
        with torch.no_grad():
            for (xb,) in va_dl:
                xb = xb.transpose(1, 2).to(dev)
                vl += loss_fn(model(xb), xb).item() * xb.size(0)
        tl /= len(seqs_t); vl /= max(1, len(va_t))
        tr_hist.append(tl); va_hist.append(vl)
        print(f"epoch {epoch+1:02d}  train_mse={tl:.4f}  val_mse={vl:.4f}")
        if vl < best - 1e-5:
            best, patience = vl, 0
            torch.save(model.state_dict(), model_dir / "tcn_ae.pt")
        else:
            patience += 1
            if patience >= m["early_stop_patience"]:
                print(f"early stop at epoch {epoch+1}"); break

    # sanity: validation reconstruction error distribution (held-out calib chunks)
    model.load_state_dict(torch.load(model_dir / "tcn_ae.pt", weights_only=True))
    err = reconstruction_error(model, va_t).sum(dim=1).numpy()

    plt.figure(figsize=(5, 3))
    plt.plot(tr_hist, label="train"); plt.plot(va_hist, label="val")
    plt.xlabel("epoch"); plt.ylabel("MSE"); plt.legend(); plt.tight_layout()
    plt.savefig(fig_dir / "phase3_loss.png", dpi=150); plt.close()

    plt.figure(figsize=(5, 3))
    plt.hist(err, bins=30); plt.xlabel("per-window reconstruction error (normal val)")
    plt.ylabel("count"); plt.tight_layout()
    plt.savefig(fig_dir / "phase3_val_error_hist.png", dpi=150); plt.close()

    print(f"saved model + scaler ({len(columns)} features). "
          f"val recon-error: mean={err.mean():.3f} p95={np.percentile(err,95):.3f} max={err.max():.3f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--normal", default="Normal-traffic")
    ap.add_argument("--all", nargs="*", default=["Normal-traffic", "Falsifying-in-chiller", "CCA-plaintext"])
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config) if args.config else load_config()
    train(cfg, args.normal, args.all)


if __name__ == "__main__":
    main()
