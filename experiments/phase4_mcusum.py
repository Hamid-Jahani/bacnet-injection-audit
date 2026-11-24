"""Phase 4: MCUSUM detection with a leakage-free split.

The chart reference (mu0, Sigma) is fit on the NORMAL train block; the threshold H is
calibrated on the time-ordered NORMAL calibration block; the benign false-alarm rate
is measured on the held-out NORMAL test block. Attack captures are then scored.
Reports per-file TPR / FPR / latency and a timeline figure.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.provenance import provenance
from src.config import load_config, ensure_dir
from src.eval.runner import error_vectors, load_model, load_split, partition_errors
from src.models.dataset import load_labeled, to_matrix
from src.monitor.mcusum import MCUSUM


def evaluate(stem: str, cfg: dict, model, scaler, columns, chart: MCUSUM, stride: float) -> dict:
    r = error_vectors(stem, cfg, model, scaler, columns)
    run = chart.run(r["E"])
    alarm, atk = run["alarm"], r["is_attack"].astype(bool)
    n_atk, n_nrm = int(atk.sum()), int((~atk).sum())
    tpr = float((alarm & atk).sum() / n_atk) if n_atk else None
    fpr = float((alarm & ~atk).sum() / n_nrm) if n_nrm else None     # None -> valid JSON null (no in-file negatives)
    onset = int(np.argmax(atk)) if atk.any() else -1
    post = np.where(alarm & (np.arange(len(alarm)) >= onset))[0] if onset >= 0 else np.array([])
    latency_win = int(post[0] - onset) if post.size else -1
    return {
        "stem": stem, "n_windows": len(alarm), "n_attack": n_atk, "n_normal": n_nrm,
        "tpr": round(tpr, 4) if tpr is not None else None,
        "fpr": round(fpr, 4) if fpr is not None else None,
        "detected": bool(post.size), "latency_windows": latency_win,
        "latency_s": latency_win * stride if latency_win >= 0 else -1,
        "alarms": int(alarm.sum()),
        "_Y": run["Y"], "_alarm": alarm, "_total": r["total"], "_atk": atk, "_onset": onset, "_H": run["H"],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--normal", default="Normal-traffic")
    ap.add_argument("--files", nargs="*",
                    default=["Falsifying-in-chiller", "Modifying-in-chiller", "CCA-plaintext"])
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config) if args.config else load_config()
    seq_len, stride = cfg["model"]["seq_len"], cfg["windowing"]["stride_s"]
    res_dir = ensure_dir(cfg["paths"]["results_dir"])
    fig_dir = ensure_dir(Path(res_dir) / "figures")

    model, scaler, columns = load_model(cfg)
    split = load_split(cfg)
    Xn = scaler.transform(to_matrix(load_labeled(args.normal, cfg["paths"]["processed_dir"]), columns))
    # within-block error vectors -> no causal context crosses a partition boundary
    E_tr, _ = partition_errors(Xn, model, np.array(split["train"]), seq_len)
    E_ca, _ = partition_errors(Xn, model, np.array(split["calib"]), seq_len)
    E_te, te = partition_errors(Xn, model, np.array(split["test"]), seq_len)

    chart = MCUSUM(k=cfg["mcusum"]["k"]).fit(E_tr)                   # fit on TRAIN
    H = chart.calibrate_h(E_ca, cfg["mcusum"]["arl0_target"])        # calibrate on ordered CALIB
    test_run = chart.run(E_te)                                      # FPR on held-out TEST
    fpr_benign = float(test_run["alarm"].mean())
    print(f"calibrated H={H:.3f} (ARL0 target {cfg['mcusum']['arl0_target']}); "
          f"held-out benign FPR={fpr_benign:.4f} on {len(te)} test windows")

    rows = []
    for stem in args.files:
        try:
            rows.append(evaluate(stem, cfg, model, scaler, columns, chart, stride))
        except FileNotFoundError:
            print(f"  skip {stem} (no labeled parquet)")
    print(f"\n{'file':24s} {'win':>6s} {'TPR':>6s} {'inFPR':>6s} {'lat(s)':>7s} {'alarms':>7s}")
    def _f(x):
        return f"{x:6.3f}" if x is not None else "    --"
    for r in rows:
        print(f"{r['stem']:24s} {r['n_windows']:6d} {_f(r['tpr'])} {_f(r['fpr'])} "
              f"{r['latency_s']:7.0f} {r['alarms']:7d}")

    out = {"H": round(H, 4), "arl0_target": cfg["mcusum"]["arl0_target"],
           "held_out_benign_fpr": round(fpr_benign, 4), "n_test_windows": len(te),
           "n_test_alarms": int(test_run["alarm"].sum()),
           "n_train_windows": len(split["train"]), "n_calib_windows": len(split["calib"]),
           "n_test_windows_split": len(split["test"]),
           "n_train_vectors": int(len(E_tr)), "n_calib_vectors": int(len(E_ca)),
           "calibration_info": {k: (v if isinstance(v, (int, float, str, bool)) or v is None
                                    else str(v)) for k, v in chart.calibration_info.items()},
           "captures": [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows]}
    out["provenance"] = provenance(cfg)
    with open(Path(res_dir) / "phase4_detection.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    tgt = next((r for r in rows if r["_onset"] >= 0), None)
    if tgt:
        fig, ax = plt.subplots(2, 1, figsize=(8, 4), sharex=True)
        ax[0].plot(tgt["_total"], lw=0.8); ax[0].set_ylabel("recon error")
        ax[0].axvline(tgt["_onset"], color="r", ls="--", lw=1, label="attack onset"); ax[0].legend(loc="upper right")
        ax[1].plot(tgt["_Y"], lw=0.8, color="purple"); ax[1].axhline(tgt["_H"], color="k", ls=":", label="H")
        ax[1].axvline(tgt["_onset"], color="r", ls="--", lw=1)
        ax[1].set_ylabel("MCUSUM Y"); ax[1].set_xlabel("window"); ax[1].legend(loc="upper right")
        fig.suptitle(f"Detection timeline: {tgt['stem']}")
        fig.tight_layout(); fig.savefig(Path(fig_dir) / "phase4_timeline.png", dpi=150); plt.close()
        print(f"saved timeline figure for {tgt['stem']}")


if __name__ == "__main__":
    main()
