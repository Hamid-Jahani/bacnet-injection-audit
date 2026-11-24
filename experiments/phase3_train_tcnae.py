"""Phase 3: train the TCN autoencoder on NORMAL windows and record its training history.

Saves model + standardizer + master feature columns + split, the per-epoch history
(results/model/training_history.json) and the loss figure of THIS model
(results/figures/phase3_loss.png). Validation = the held-out calibration chunks of
the same benign capture (the block later used to set the MCUSUM threshold).

The figure shows, per epoch: the dropout-mode training loss, the eval-mode training
MSE, and the validation MSE, each over the full 16-step sequence, plus the last-step
MSE that the detector actually scores.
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

from src.config import ensure_dir, load_config
from src.models.dataset import build_sequences_in_blocks
from src.models.tcn_ae import reconstruction_error
from src.models.train import train_tcn
from src.provenance import provenance


def train(cfg: dict, normal_stem: str, all_stems: list[str]) -> dict:
    model_dir = ensure_dir(Path(cfg["paths"]["results_dir"]) / "model")
    fig_dir = ensure_dir(Path(cfg["paths"]["results_dir"]) / "figures")
    model, scaler, columns, (tr, ca, te), hist = train_tcn(
        cfg, cfg["seed"], normal_stem, all_stems, return_history=True)

    json.dump(columns, open(model_dir / "feature_columns.json", "w"))
    json.dump({"train": tr.tolist(), "calib": ca.tolist(), "test": te.tolist()},
              open(model_dir / "split.json", "w"))
    scaler.save(model_dir / "scaler.json")
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, model_dir / "tcn_ae.pt")

    from src.models.dataset import load_labeled, to_matrix
    Xs = scaler.transform(to_matrix(load_labeled(normal_stem, cfg["paths"]["processed_dir"]), columns))
    va = torch.tensor(build_sequences_in_blocks(Xs, ca, cfg["model"]["seq_len"]))
    err = reconstruction_error(model, va).sum(dim=1).numpy()

    hist_out = dict(hist)
    hist_out.update({"n_features": len(columns), "seq_len": cfg["model"]["seq_len"],
                     "max_epochs": cfg["model"]["max_epochs"],
                     "early_stop_patience": cfg["model"]["early_stop_patience"],
                     "final_train_mse_eval": hist["train_mse_eval"][hist["best_epoch"]],
                     "final_val_mse": hist["val_mse"][hist["best_epoch"]],
                     "final_train_last_mse_eval": hist["train_last_mse_eval"][hist["best_epoch"]],
                     "final_val_last_mse": hist["val_last_mse"][hist["best_epoch"]],
                     "val_window_error_mean": float(err.mean()),
                     "val_window_error_p95": float(np.percentile(err, 95)),
                     "provenance": provenance(cfg)})
    json.dump(hist_out, open(model_dir / "training_history.json", "w"), indent=1)

    ep = np.arange(1, hist["epochs_run"] + 1)
    fig, ax = plt.subplots(figsize=(4.2, 2.8))
    ax.plot(ep, hist["train_loss"], color="0.6", lw=1, label="train (dropout on)")
    ax.plot(ep, hist["train_mse_eval"], color="C0", label="train")
    ax.plot(ep, hist["val_mse"], color="C1", label="validation")
    ax.plot(ep, hist["val_last_mse"], color="C1", ls="--", lw=1, label="validation, last step")
    ax.axvline(hist["best_epoch"] + 1, color="k", ls=":", lw=0.8)
    ax.set_xlabel("epoch"); ax.set_ylabel("MSE (standardised units)")
    ax.legend(fontsize=7, frameon=False); fig.tight_layout()
    fig.savefig(fig_dir / "phase3_loss.png", dpi=200); plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.2, 2.8))
    ax.hist(err, bins=30, color="C0")
    ax.set_xlabel("per-window reconstruction error (benign validation)"); ax.set_ylabel("count")
    fig.tight_layout(); fig.savefig(fig_dir / "phase3_val_error_hist.png", dpi=200); plt.close(fig)
    print(f"saved model ({len(columns)} features); best epoch {hist['best_epoch'] + 1} of "
          f"{hist['epochs_run']}; train MSE {hist_out['final_train_mse_eval']:.4f}, "
          f"val MSE {hist_out['final_val_mse']:.4f}")
    return hist_out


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
