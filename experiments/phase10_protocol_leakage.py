"""Phase 10: how much of a headline number is the protocol rather than the detector?

The audit argues that customary evaluation practice inflates BAS anomaly-detection
results. Sections 7-8 quantify three pitfalls; this script quantifies the fourth and most
basic one -- split leakage -- by running the SAME detectors on the SAME data under the
disciplined protocol and under the shortcuts that are standard in the literature:

  honest         time-blocked split; scaler fit on TRAIN only; sequences built within blocks
  global_scaler  as honest, but the scaler is fit on ALL windows
  cross_block_seq as honest, but sequence context may span partition boundaries
  random_split   windows shuffled into train/test (overlapping windows land on both sides)
  leaky_both     shuffled split AND global scaler -- what a naive pipeline produces

Note on interpretation: `global_scaler` and `cross_block_seq` keep the time-blocked split, so
they score the SAME test windows as `honest` and isolate one mechanism each. `random_split`
and `leaky_both` necessarily change which windows are testable, so any difference there mixes
leakage with a change of test population; they are reported, but the clean per-mechanism
readings are the first two.

Measuring this at full attack strength would show nothing: the honest protocol is already
saturated at 1.000, so leakage has no room to inflate it (that is itself a finding -- a
saturated benchmark HIDES leakage). The sweep therefore runs across attack severities, and
the inflation is read off where the honest protocol is still informative.

Run: python -m experiments.phase10_protocol_leakage
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

from src.config import load_config, ensure_dir
from src.eval.heldout import normal_raw, covert_timing_pool, inject, ATTACKS
from src.models.dataset import (Standardizer, build_sequences, build_sequences_in_blocks,
                                block_sequences_indexed, load_labeled, master_features,
                                time_blocks, to_matrix)
from src.models.tcn_ae import TCNAutoencoder, reconstruction_error
from src.models.train import seed_everything
from src.models.baselines import all_detectors

FILES = ["Normal-traffic", "Falsifying-in-chiller", "Modifying-in-chiller",
         "CCA-plaintext", "CCA-hash", "CCA-encryption"]
PROTOCOLS = ["honest", "global_scaler", "cross_block_seq", "random_split", "leaky_both"]


def make_split(n: int, fracs, protocol: str, seed: int):
    if protocol in ("random_split", "leaky_both"):
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n)
        a, b = int(fracs[0] * n), int((fracs[0] + fracs[1]) * n)
        return np.sort(perm[:a]), np.sort(perm[a:b]), np.sort(perm[b:])
    return time_blocks(n, tuple(fracs), embargo=0)


def sequences_for(X: np.ndarray, idx: np.ndarray, seq_len: int, protocol: str,
                  restrict_to: np.ndarray | None = None):
    """Honest protocols keep sequence context inside the partition; leaky ones do not.

    `restrict_to` pins the scored windows to a fixed set. Without it, allowing context to
    cross block boundaries also makes windows near a boundary newly scorable -- the honest
    protocol yields 69 test windows and the boundary-crossing one 114 -- so a naive
    comparison would confound leakage with a 65% larger, easier test population. Passing
    the honest protocol's window set isolates the leakage mechanism on identical windows.
    """
    if protocol in ("random_split", "leaky_both", "cross_block_seq"):
        seqs, last = build_sequences(X, seq_len)          # context spans the whole capture
        keep = np.isin(last, idx if restrict_to is None else restrict_to)
        return seqs[keep], last[keep]
    return block_sequences_indexed(X, idx, seq_len)


def train_ae(cfg, X_std, train_idx, calib_idx, seq_len, protocol, seed, d):
    seed_everything(seed)
    m = cfg["model"]
    dev = "cpu"
    tr = torch.tensor(sequences_for(X_std, train_idx, seq_len, protocol)[0])
    va = torch.tensor(sequences_for(X_std, calib_idx, seq_len, protocol)[0])
    if len(tr) == 0 or len(va) == 0:
        return None
    g = torch.Generator().manual_seed(seed)
    dl = DataLoader(TensorDataset(tr), batch_size=m["batch_size"], shuffle=True, generator=g)
    model = TCNAutoencoder(d, m["residual_filters"], m["latent_dim"], m["kernel_size"],
                           tuple(m["dilations"]), m["dropout"]).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=m["lr"])
    lf = torch.nn.MSELoss()
    best, best_state, patience = float("inf"), None, 0
    for _ in range(m["max_epochs"]):
        model.train()
        for (xb,) in dl:
            xb = xb.transpose(1, 2).to(dev)
            opt.zero_grad(); loss = lf(model(xb), xb); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            vl = lf(model(va.transpose(1, 2)), va.transpose(1, 2)).item()
        if vl < best - 1e-5:
            best, best_state, patience = vl, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            patience += 1
            if patience >= m["early_stop_patience"]:
                break
    if best_state:
        model.load_state_dict(best_state)
    return model.eval()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--severities", type=float, nargs="*", default=[0.1, 0.2, 0.5, 1.0])
    ap.add_argument("--seeds", type=int, nargs="*", default=[42, 1, 2])
    ap.add_argument("--protocols", nargs="*", default=PROTOCOLS)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config) if args.config else load_config()
    L = cfg["model"]["seq_len"]
    proc = cfg["paths"]["processed_dir"]
    stems = [s for s in FILES if (Path(proc) / f"{s}.labeled.parquet").exists()]
    cols = master_features(stems, proc)
    Xn_raw = normal_raw(cfg, cols)
    cov = covert_timing_pool(cfg)
    ix = {c: i for i, c in enumerate(cols)}
    fracs = cfg["split"]["fractions"]
    detn = ["PCA", "IsolationForest", "OCSVM", "DenseAE", "TCN-AE"]

    out = {"severities": args.severities, "seeds": args.seeds, "protocols": args.protocols,
           "results": {}}

    for protocol in args.protocols:
        out["results"][protocol] = {}
        print(f"\n=== protocol = {protocol} ===")
        for a in ATTACKS:
            per_sev = {d: [[] for _ in args.severities] for d in detn}
            for seed in args.seeds:
                tr_i, ca_i, te_i = make_split(len(Xn_raw), fracs, protocol, seed)
                # a global scaler is the classic silent leak: test statistics leak into fit
                fit_idx = np.arange(len(Xn_raw)) if protocol in ("global_scaler", "leaky_both") else tr_i
                scaler = Standardizer().fit(Xn_raw[fit_idx], cols)
                Xn = scaler.transform(Xn_raw)
                model = train_ae(cfg, Xn, tr_i, ca_i, L, protocol, seed, len(cols))
                if model is None:
                    continue
                dets = all_detectors(seed)
                for d in dets.values():
                    d.fit(Xn[tr_i])
                # cross_block_seq isolates ONE mechanism, so it must score the same windows
                # the honest protocol does; without this it also gains ~65% more windows.
                pin = None
                if protocol == "cross_block_seq":
                    pin = block_sequences_indexed(Xn, te_i, L)[1]
                for si, s in enumerate(args.severities):
                    rng = np.random.default_rng(seed)
                    Xi = scaler.transform(inject(a, Xn_raw.copy(), cols, rng, cov, severity=s))
                    seqs_n, widx = sequences_for(Xn, te_i, L, protocol, pin)
                    seqs_i, _ = sequences_for(Xi, te_i, L, protocol, pin)
                    if len(widx) < 5:
                        continue
                    E_neg = reconstruction_error(model, torch.tensor(seqs_n)).numpy()
                    E_pos = reconstruction_error(model, torch.tensor(seqs_i)).numpy()
                    w, en, ep = widx, E_neg, E_pos
                    if a in ("falsifying", "modifying"):
                        p = Xn_raw[w, ix["power"]]
                        keep = (~np.isnan(p)) & (p > 0)
                        w, en, ep = w[keep], en[keep], ep[keep]
                    if len(w) < 5:
                        continue
                    y = np.r_[np.zeros(len(w)), np.ones(len(w))]
                    for name, det in dets.items():
                        per_sev[name][si].append(
                            roc_auc_score(y, np.r_[det.score(Xn[w]), det.score(Xi[w])]))
                    per_sev["TCN-AE"][si].append(
                        roc_auc_score(y, np.r_[en.sum(1), ep.sum(1)]))
            curves = {d: [round(float(np.mean(v)), 4) if v else None for v in per_sev[d]]
                      for d in detn}
            out["results"][protocol][a] = curves
            print(f"  {a}")
            print(f"    {'detector':16s} " + " ".join(f"{s:>7g}" for s in args.severities))
            for d in detn:
                print(f"    {d:16s} " + " ".join(
                    f"{v:7.3f}" if v is not None else "      -" for v in curves[d]))

    print("\n=== leakage inflation vs the honest protocol (mean over detectors) ===")
    print(f"{'protocol':16s} {'attack':12s} " + " ".join(f"s={s:<6g}" for s in args.severities))
    for protocol in args.protocols:
        if protocol == "honest":
            continue
        for a in ATTACKS:
            h = out["results"]["honest"][a]
            p = out["results"][protocol][a]
            deltas = []
            for si in range(len(args.severities)):
                vals = [p[d][si] - h[d][si] for d in detn
                        if p[d][si] is not None and h[d][si] is not None]
                deltas.append(np.mean(vals) if vals else float("nan"))
            print(f"{protocol:16s} {a:12s} " + " ".join(f"{d:+7.3f} " for d in deltas))

    dst = Path(ensure_dir(cfg["paths"]["results_dir"])) / "phase10_protocol_leakage.json"
    json.dump(out, open(dst, "w"), indent=2)
    print(f"\nwrote {dst}")


if __name__ == "__main__":
    main()
