"""Phase 10: how much of a headline number is the protocol rather than the detector?

The audit argues that customary evaluation practice inflates BAS anomaly-detection
results. This script quantifies split leakage by running the SAME detectors on the SAME
data under the disciplined protocol and under the shortcuts that are standard in the
literature:

  honest               time-blocked split; scaler fit on TRAIN only; sequences built
                       within blocks
  global_scaler        as honest, but the scaler is fit on ALL windows
  cross_block_seq      as honest, but sequence context may span partition boundaries
                       (training and scoring); scored windows pinned to honest's set
  random_split         windows shuffled into train/calib/test (overlapping windows land
                       on both sides); context spans the whole capture
  leaky_both           random_split AND a global scaler -- what a naive pipeline produces
  random_split_pinned  scores EXACTLY the honest protocol's scorable test windows; trains
                       on a seeded random sample of the other windows (same size as the
                       honest train set), calibrates on a further random sample (honest
                       calib size), scaler fit on the training sample, sequence context
                       spans the whole capture

Reading the comparisons:
  honest -> global_scaler / cross_block_seq   one mechanism each, identical windows
  honest -> random_split_pinned               the random-split leak on identical windows
  random_split_pinned -> random_split         the change of test population
  honest -> random_split / leaky_both         both mixed (what a naive comparison shows)

At full attack strength the honest protocol is already at the ceiling, so leakage has
no room to show; the sweep runs over attack severities and reads the inflation off where
the honest protocol is still informative (statistics: experiments/phase10b_leakage_stats).

Every detector is trained ONCE per (protocol, seed); the three attacks and all severities
are scored inside that job (the detectors never see an attack). The seed controls the
training (TCN-AE init/shuffle/dropout, IF random_state, DenseAE init), the random-split
permutation and the injection draw (np.random.default_rng(seed) per attack x severity,
exactly as phase 8). PCA and OC-SVM are deterministic given the training windows.
By default the pre-revision per-attack loop (which retrained every detector inside the
attack loop) is re-run for (honest, falsifying, first seed) and (random_split, falsifying,
first seed) -- one cell per TCN-AE training path -- and the AUCs must be identical
(`--check-legacy P ...` to choose protocols, `--no-legacy-check` to skip).

Outputs
  results/phase10_protocol_leakage.json
      results[protocol][attack][detector]  seed-mean AUC per severity (legacy, 4 dp)
      per_seed[protocol][attack][detector] AUC per severity per seed (aligned to "seeds")
      n_windows, split, training diagnostics, provenance
  results/scores/phase10_protocol_leakage.parquet   every per-window score (ScoreLog)

Run: python -m experiments.phase10_protocol_leakage [--seeds ...] [--jobs N]
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

from src.config import ensure_dir, load_config
from src.eval.heldout import ATTACKS, covert_timing_pool, inject, normal_raw
from src.eval.scores import ScoreLog
from src.models.baselines import all_detectors
from src.models.dataset import (Standardizer, block_sequences_indexed, build_sequences,
                                master_features, time_blocks)
from src.models.tcn_ae import TCNAutoencoder, reconstruction_error
from src.models.train import fit_tcn, latent_for, seed_everything
from src.provenance import provenance

PHASE = "phase10_protocol_leakage"
FILES = ["Normal-traffic", "Falsifying-in-chiller", "Modifying-in-chiller",
         "CCA-plaintext", "CCA-hash", "CCA-encryption"]
PROTOCOLS = ["honest", "global_scaler", "cross_block_seq", "random_split", "leaky_both",
             "random_split_pinned"]
DETECTORS = ["PCA", "IsolationForest", "OCSVM", "DenseAE", "TCN-AE"]
DEFAULT_SEVERITIES = [0.05, 0.1, 0.2, 0.3, 0.5, 1.0]
# protocols whose scored windows are identical to the honest protocol's (paired analyses)
SAME_WINDOWS_AS_HONEST = ["global_scaler", "cross_block_seq", "random_split_pinned"]
GLOBAL_SCALER = {"global_scaler", "leaky_both"}
PHYSICAL = {"falsifying", "modifying"}       # need a running chiller (power > 0)

PROTOCOL_NOTES = {
    "honest": "time-blocked interleaved split; scaler fit on train; sequences within blocks",
    "global_scaler": "honest split; scaler fit on all windows",
    "cross_block_seq": "honest split and scaler; sequence context spans block boundaries "
                       "(training and scoring); scored windows pinned to honest's set",
    "random_split": "seeded permutation into train/calib/test by the configured fractions; "
                    "scaler fit on train; context spans the whole capture",
    "leaky_both": "random_split with a scaler fit on all windows",
    "random_split_pinned": "scores honest's scorable test windows; train = seeded random "
                           "sample of the remaining windows (honest train size), calib = "
                           "further random sample (honest calib size); scaler fit on train "
                           "sample; context spans the whole capture",
}


# ----------------------------------------------------------------------------- splits
def honest_scored(n: int, fracs, L: int) -> np.ndarray:
    """Windows the honest protocol can score: test-block windows with a full
    within-block context (independent of the feature values)."""
    te = time_blocks(n, tuple(fracs), embargo=0)[2]
    return block_sequences_indexed(np.zeros((n, 1), np.float32), te, L)[1]


def make_split(n: int, fracs, protocol: str, seed: int, L: int) -> dict:
    """Index sets, sequence mode and scored-window pin for one (protocol, seed)."""
    tr, ca, te = time_blocks(n, tuple(fracs), embargo=0)
    mode, pin = "block", None
    if protocol == "cross_block_seq":
        mode, pin = "capture", honest_scored(n, fracs, L)
    elif protocol in ("random_split", "leaky_both"):
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n)
        a, b = int(fracs[0] * n), int((fracs[0] + fracs[1]) * n)
        tr, ca, te = np.sort(perm[:a]), np.sort(perm[a:b]), np.sort(perm[b:])
        mode = "capture"
    elif protocol == "random_split_pinned":
        n_tr, n_ca = len(tr), len(ca)
        pin = honest_scored(n, fracs, L)
        others = np.setdiff1d(np.arange(n), pin)
        perm = np.random.default_rng(seed).permutation(others)
        if len(perm) < n_tr + 1:
            raise ValueError("random_split_pinned: not enough non-test windows")
        tr = np.sort(perm[:n_tr])
        ca = np.sort(perm[n_tr:n_tr + n_ca])
        te, mode = pin, "capture"
    elif protocol not in ("honest", "global_scaler"):
        raise ValueError(f"unknown protocol {protocol}")
    scaler_idx = np.arange(n) if protocol in GLOBAL_SCALER else tr
    return {"train": tr, "calib": ca, "test": te, "mode": mode, "pin": pin,
            "scaler_idx": scaler_idx}


def sequences_for(X: np.ndarray, idx: np.ndarray, L: int, mode: str,
                  restrict_to: np.ndarray | None = None):
    """`block`: context stays inside the partition's contiguous runs. `capture`: context
    spans the whole capture (the leaky construction); `restrict_to` pins the windows a
    sequence may end on (without it, boundary windows become newly scorable and the test
    population grows)."""
    if mode == "capture":
        seqs, last = build_sequences(X, L)
        keep = np.isin(last, idx if restrict_to is None else restrict_to)
        return seqs[keep], last[keep]
    return block_sequences_indexed(X, idx, L)


# ---------------------------------------------------------------------------- training
def fit_tcn_sequences(tr_seqs: np.ndarray, va_seqs: np.ndarray, m: dict, seed: int):
    """src.models.train.fit_tcn on PREBUILT sequences (needed when sequence context
    crosses partitions, which fit_tcn cannot express). Same RNG order, model, optimiser,
    early stopping; --check-legacy verifies the two paths give identical scores."""
    seed_everything(seed)
    d = tr_seqs.shape[2]
    tr = torch.tensor(tr_seqs); va = torch.tensor(va_seqs)
    if len(tr) == 0 or len(va) == 0:
        raise ValueError(f"no sequences (train {len(tr)}, val {len(va)})")
    g = torch.Generator().manual_seed(seed)
    dl = DataLoader(TensorDataset(tr), batch_size=m["batch_size"], shuffle=True, generator=g)
    model = TCNAutoencoder(d, m["residual_filters"], latent_for(d, m["latent_dim"]),
                           m["kernel_size"], tuple(m["dilations"]), m["dropout"])
    opt = torch.optim.Adam(model.parameters(), lr=m["lr"])
    lf = torch.nn.MSELoss()
    vax = va.transpose(1, 2)
    best, best_state, patience, best_epoch, epochs = float("inf"), None, 0, -1, 0
    for epoch in range(m["max_epochs"]):
        epochs += 1
        model.train()
        for (xb,) in dl:
            xb = xb.transpose(1, 2)
            opt.zero_grad(); loss = lf(model(xb), xb); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            vl = lf(model(vax), vax).item()
        if vl < best - 1e-5:
            best, patience, best_epoch = vl, 0, epoch
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience += 1
            if patience >= m["early_stop_patience"]:
                break
    if best_state:
        model.load_state_dict(best_state)
    return model.eval(), {"epochs_run": epochs, "best_epoch": best_epoch,
                          "n_train_seqs": int(len(tr)), "n_val_seqs": int(len(va))}


def train_tcn_for(Xs: np.ndarray, sp: dict, m: dict, seed: int, L: int):
    if sp["mode"] == "block":
        model, hist = fit_tcn(Xs, sp["train"], sp["calib"], m, seed, device="cpu",
                              return_history=True)
        return model, {k: int(hist[k]) for k in ("epochs_run", "best_epoch",
                                                  "n_train_seqs", "n_val_seqs")}
    tr = sequences_for(Xs, sp["train"], L, "capture")[0]
    va = sequences_for(Xs, sp["calib"], L, "capture")[0]
    return fit_tcn_sequences(tr, va, m, seed)


# --------------------------------------------------------------------------------- job
def _limit_threads(threads: int) -> None:
    os.environ["BACNET_TORCH_THREADS"] = str(threads)
    torch.set_num_threads(threads)


def run_job(protocol: str, seed: int, ctx: dict, severities: list[float],
            threads: int = 1) -> dict:
    """Train every detector once for (protocol, seed), then score all attacks and
    severities. Returns per-cell AUCs and per-window scores."""
    from threadpoolctl import threadpool_limits
    _limit_threads(threads)
    t0 = time.perf_counter()
    with threadpool_limits(limits=threads):
        Xn_raw, cols, cov, L = ctx["Xn_raw"], ctx["cols"], ctx["cov"], ctx["L"]
        n = len(Xn_raw)
        sp = make_split(n, ctx["fracs"], protocol, seed, L)
        scaler = Standardizer().fit(Xn_raw[sp["scaler_idx"]], cols)
        Xs = scaler.transform(Xn_raw)
        model, diag = train_tcn_for(Xs, sp, ctx["model_cfg"], seed, L)
        dets = all_detectors(seed)
        for d in dets.values():
            d.fit(Xs[sp["train"]])
        t_train = time.perf_counter() - t0

        seqs_n, widx = sequences_for(Xs, sp["test"], L, sp["mode"], sp["pin"])
        # TCN-AE errors on the full scored set, then filtered (as the legacy loop did)
        E_neg = reconstruction_error(model, torch.tensor(seqs_n)).numpy().sum(1)
        power = Xn_raw[widx, ctx["power_idx"]]
        running = (~np.isnan(power)) & (power > 0)

        auc: dict = {}
        cells: dict = {}
        n_win: dict = {}
        for a in ATTACKS:
            keep = running if a in PHYSICAL else np.ones(len(widx), bool)
            w = widx[keep]
            n_win[a] = int(len(w))
            if len(w) < 5:
                continue
            # clean scores once per attack (the detectors never see the attack)
            neg = {name: det.score(Xs[w]) for name, det in dets.items()}
            neg["TCN-AE"] = E_neg[keep]
            for si, s in enumerate(severities):
                rng = np.random.default_rng(seed)
                Xi = scaler.transform(inject(a, Xn_raw.copy(), cols, rng, cov, severity=s))
                seqs_i, widx_i = sequences_for(Xi, sp["test"], L, sp["mode"], sp["pin"])
                assert np.array_equal(widx_i, widx)
                pos = {name: det.score(Xi[w]) for name, det in dets.items()}
                pos["TCN-AE"] = reconstruction_error(model, torch.tensor(seqs_i)).numpy().sum(1)[keep]
                y = np.r_[np.zeros(len(w)), np.ones(len(w))]
                for name in DETECTORS:
                    sn, sq = neg[name], pos[name]
                    auc[(a, si, name)] = float(roc_auc_score(y, np.r_[sn, sq]))
                    cells[(a, si, name)] = (w, sn, sq)
    secs = time.perf_counter() - t0
    return {"protocol": protocol, "seed": seed, "auc": auc, "cells": cells,
            "n_windows": n_win,
            "split": {"n_train": int(len(sp["train"])), "n_calib": int(len(sp["calib"])),
                      "n_test": int(len(sp["test"])), "n_scored": int(len(widx)),
                      "scored_windows": widx.astype(int).tolist(), **diag},
            "seconds": secs, "seconds_train": t_train}


# ------------------------------------------------------------------- legacy equivalence
def _legacy_train_ae(cfg, X_std, train_idx, calib_idx, seq_len, protocol, seed, d):
    """Verbatim pre-revision trainer (kept only for --check-legacy)."""
    seed_everything(seed)
    m = cfg["model"]
    mode = "capture" if protocol in ("random_split", "leaky_both", "cross_block_seq") else "block"
    tr = torch.tensor(sequences_for(X_std, train_idx, seq_len, mode)[0])
    va = torch.tensor(sequences_for(X_std, calib_idx, seq_len, mode)[0])
    if len(tr) == 0 or len(va) == 0:
        return None
    g = torch.Generator().manual_seed(seed)
    dl = DataLoader(TensorDataset(tr), batch_size=m["batch_size"], shuffle=True, generator=g)
    model = TCNAutoencoder(d, m["residual_filters"], m["latent_dim"], m["kernel_size"],
                           tuple(m["dilations"]), m["dropout"])
    opt = torch.optim.Adam(model.parameters(), lr=m["lr"])
    lf = torch.nn.MSELoss()
    best, best_state, patience = float("inf"), None, 0
    for _ in range(m["max_epochs"]):
        model.train()
        for (xb,) in dl:
            xb = xb.transpose(1, 2)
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


def legacy_cell(cfg, ctx, protocol: str, attack: str, seed: int, severities) -> dict:
    """The pre-revision loop body for one (protocol, attack, seed): split, scaler, AE and
    baselines are rebuilt inside the attack loop. Returns {detector: [AUC per severity]}."""
    Xn_raw, cols, cov, L = ctx["Xn_raw"], ctx["cols"], ctx["cov"], ctx["L"]
    fracs = ctx["fracs"]
    n = len(Xn_raw)
    if protocol in ("random_split", "leaky_both"):
        perm = np.random.default_rng(seed).permutation(n)
        a_, b_ = int(fracs[0] * n), int((fracs[0] + fracs[1]) * n)
        tr_i, ca_i, te_i = np.sort(perm[:a_]), np.sort(perm[a_:b_]), np.sort(perm[b_:])
    else:
        tr_i, ca_i, te_i = time_blocks(n, tuple(fracs), embargo=0)
    fit_idx = np.arange(n) if protocol in GLOBAL_SCALER else tr_i
    scaler = Standardizer().fit(Xn_raw[fit_idx], cols)
    Xn = scaler.transform(Xn_raw)
    model = _legacy_train_ae(cfg, Xn, tr_i, ca_i, L, protocol, seed, len(cols))
    dets = all_detectors(seed)
    for d in dets.values():
        d.fit(Xn[tr_i])
    mode = "capture" if protocol in ("random_split", "leaky_both", "cross_block_seq") else "block"
    pin = block_sequences_indexed(Xn, te_i, L)[1] if protocol == "cross_block_seq" else None
    out = {d: [] for d in DETECTORS}
    for s in severities:
        rng = np.random.default_rng(seed)
        Xi = scaler.transform(inject(attack, Xn_raw.copy(), cols, rng, cov, severity=s))
        seqs_n, widx = sequences_for(Xn, te_i, L, mode, pin)
        seqs_i, _ = sequences_for(Xi, te_i, L, mode, pin)
        E_neg = reconstruction_error(model, torch.tensor(seqs_n)).numpy()
        E_pos = reconstruction_error(model, torch.tensor(seqs_i)).numpy()
        w, en, ep = widx, E_neg, E_pos
        if attack in PHYSICAL:
            p = Xn_raw[w, ctx["power_idx"]]
            keep = (~np.isnan(p)) & (p > 0)
            w, en, ep = w[keep], en[keep], ep[keep]
        y = np.r_[np.zeros(len(w)), np.ones(len(w))]
        for name, det in dets.items():
            out[name].append(float(roc_auc_score(y, np.r_[det.score(Xn[w]), det.score(Xi[w])])))
        out["TCN-AE"].append(float(roc_auc_score(y, np.r_[en.sum(1), ep.sum(1)])))
    return out


# -------------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default=None)
    ap.add_argument("--seeds", type=int, nargs="*", default=None,
                    help="default: cfg['seeds']")
    ap.add_argument("--severities", type=float, nargs="*", default=DEFAULT_SEVERITIES)
    ap.add_argument("--protocols", nargs="*", default=PROTOCOLS)
    ap.add_argument("--jobs", type=int, default=1,
                    help="parallel (protocol, seed) jobs (joblib/loky); results identical")
    ap.add_argument("--threads", type=int,
                    default=int(os.environ.get("BACNET_TORCH_THREADS", "1") or 1),
                    help="torch/BLAS threads per job (keep 1 for bit-identical results)")
    ap.add_argument("--check-legacy", nargs="*", default=["honest", "random_split"],
                    metavar="PROTOCOL",
                    help="assert the restructured loop equals the pre-revision per-attack "
                         "loop for (PROTOCOL, --check-attack, first seed); default honest "
                         "(shared fit_tcn path) and random_split (prebuilt-sequence path, "
                         "random permutation); costs one extra training per protocol listed")
    ap.add_argument("--no-legacy-check", action="store_true", help="skip the legacy check")
    ap.add_argument("--check-attack", default="falsifying", choices=ATTACKS,
                    help="attack of the legacy-check cell (falsifying exercises both the "
                         "injection draw and the chiller-on window filter)")
    args = ap.parse_args()

    cfg = load_config(args.config) if args.config else load_config()
    seeds = args.seeds if args.seeds else list(cfg["seeds"])
    sev = [float(s) for s in args.severities]
    protocols = list(args.protocols)
    if "honest" not in protocols:
        protocols = ["honest"] + protocols          # every comparison is against honest
    bad = [p for p in protocols if p not in PROTOCOLS]
    if bad:
        raise SystemExit(f"unknown protocol(s): {bad}")

    L = cfg["model"]["seq_len"]
    proc = cfg["paths"]["processed_dir"]
    stems = [s for s in FILES if (Path(proc) / f"{s}.labeled.parquet").exists()]
    cols = master_features(stems, proc)
    Xn_raw = normal_raw(cfg, cols)
    ctx = {"Xn_raw": Xn_raw, "cols": cols, "cov": covert_timing_pool(cfg), "L": L,
           "fracs": list(cfg["split"]["fractions"]), "model_cfg": cfg["model"],
           "power_idx": cols.index("power")}
    print(f"benign windows: {len(Xn_raw)}  features: {len(cols)}  seq_len: {L}")
    print(f"protocols: {protocols}\nseeds: {seeds}\nseverities: {sev}\n"
          f"jobs: {args.jobs}  threads/job: {args.threads}")

    tasks = [(p, s) for p in protocols for s in seeds]
    t0 = time.perf_counter()
    if args.jobs > 1:
        from joblib import Parallel, delayed
        import importlib
        job = importlib.import_module("experiments.phase10_protocol_leakage").run_job
        res = Parallel(n_jobs=args.jobs, backend="loky", verbose=5)(
            delayed(job)(p, s, ctx, sev, args.threads) for p, s in tasks)
    else:
        res = []
        for p, s in tasks:
            r = run_job(p, s, ctx, sev, args.threads)
            print(f"  {p:20s} seed {s:>3d}: {r['seconds']:6.1f} s "
                  f"(train {r['seconds_train']:5.1f} s, epochs {r['split']['epochs_run']})",
                  flush=True)
            res.append(r)
    wall = time.perf_counter() - t0
    R = {(r["protocol"], r["seed"]): r for r in res}

    # ------------------------------------------------------------------ assemble output
    log = ScoreLog(PHASE)
    per_seed: dict = {}
    means: dict = {}
    n_windows: dict = {}
    splits: dict = {}
    for p in protocols:
        per_seed[p], means[p], n_windows[p] = {}, {}, {}
        splits[p] = {k: [R[(p, s)]["split"][k] for s in seeds]
                     for k in ("n_train", "n_calib", "n_test", "n_scored", "n_train_seqs",
                               "n_val_seqs", "epochs_run", "best_epoch")}
        for a in ATTACKS:
            n_windows[p][a] = [R[(p, s)]["n_windows"][a] for s in seeds]
            per_seed[p][a], means[p][a] = {}, {}
            for d in DETECTORS:
                grid = [[R[(p, s)]["auc"].get((a, si, d)) for s in seeds]
                        for si in range(len(sev))]
                per_seed[p][a][d] = grid
                means[p][a][d] = [round(float(np.mean([v for v in row if v is not None])), 4)
                                  if any(v is not None for v in row) else None for row in grid]
            for s in seeds:
                cells = R[(p, s)]["cells"]
                for si, sv in enumerate(sev):
                    for d in DETECTORS:
                        if (a, si, d) not in cells:
                            continue
                        w, sn, sq = cells[(a, si, d)]
                        log.add(detector=d, y=np.r_[np.zeros(len(w)), np.ones(len(w))],
                                score=np.r_[sn, sq], window_idx=np.r_[w, w], seed=s,
                                attack=a, severity=sv, protocol=p, feature_set="all",
                                capture="Normal-traffic")

    honest_w = R[("honest", seeds[0])]["split"]["scored_windows"]
    for p in SAME_WINDOWS_AS_HONEST:
        if p in protocols:
            for s in seeds:
                assert R[(p, s)]["split"]["scored_windows"] == honest_w, \
                    f"{p} seed {s} does not score the honest window set"

    out = {
        "severities": sev, "seeds": seeds, "protocols": protocols, "detectors": DETECTORS,
        "attacks": ATTACKS,
        "results": means,                     # legacy: seed-mean AUC per severity (4 dp)
        "per_seed": per_seed,                 # [severity][seed] AUC (aligned to "seeds")
        "n_windows": n_windows,               # per class (negatives = positives), per seed
        "split": splits,
        "honest_scored_windows": honest_w,
        "same_windows_as_honest": [p for p in SAME_WINDOWS_AS_HONEST if p in protocols],
        "protocol_definitions": {p: PROTOCOL_NOTES[p] for p in protocols},
        "design": {
            "training": "each detector trained once per (protocol, seed); attacks and "
                        "severities scored inside the job",
            "seed_controls": "TCN-AE init/shuffle/dropout, IsolationForest random_state, "
                             "DenseAE init, random-split permutation, injection draw "
                             "(default_rng(seed) per attack x severity)",
            "physical_attack_windows": "falsifying/modifying scored on windows with power > 0",
            "auc": "sklearn roc_auc_score; negatives = clean scored windows, positives = "
                   "the same windows after injection",
        },
    }

    # ------------------------------------------------------------- legacy equivalence
    legacy_failed = []
    if not args.no_legacy_check:
        check_protocols = args.check_legacy or ["honest", "random_split"]
        out["legacy_check"] = {}
        for p in check_protocols:
            if p == "random_split_pinned" or p not in protocols:
                print(f"legacy check: skipping {p} (no pre-revision equivalent or not run)")
                continue
            s0 = seeds[0]
            with __import__("threadpoolctl").threadpool_limits(limits=args.threads):
                _limit_threads(args.threads)
                old = legacy_cell(cfg, ctx, p, args.check_attack, s0, sev)
            new = {d: per_seed[p][args.check_attack][d] for d in DETECTORS}
            new = {d: [row[0] for row in new[d]] for d in DETECTORS}
            same = all(old[d] == new[d] for d in DETECTORS)
            out["legacy_check"][p] = {"attack": args.check_attack, "seed": s0,
                                      "identical": bool(same)}
            print(f"legacy check ({p}, {args.check_attack}, seed {s0}): "
                  f"{'IDENTICAL' if same else 'DIFFERENT'}")
            if not same:
                for d in DETECTORS:
                    print(f"   {d:16s} old {old[d]}\n   {'':16s} new {new[d]}")
                legacy_failed.append(p)

    out["provenance"] = provenance(cfg)

    # ----------------------------------------------------------------------- reporting
    for p in protocols:
        print(f"\n=== protocol = {p}  (seed means) ===")
        for a in ATTACKS:
            print(f"  {a}  (n per class: {sorted(set(n_windows[p][a]))})")
            print(f"    {'detector':16s} " + " ".join(f"{s:>7g}" for s in sev))
            for d in DETECTORS:
                print(f"    {d:16s} " + " ".join(f"{v:7.3f}" if v is not None else "      -"
                                                 for v in means[p][a][d]))
    print("\n=== leaky - honest, mean over detectors of the seed-mean AUC ===")
    print(f"{'protocol':20s} {'attack':11s} " + " ".join(f"s={s:<6g}" for s in sev))
    for p in protocols:
        if p == "honest":
            continue
        for a in ATTACKS:
            h, q = means["honest"][a], means[p][a]
            row = []
            for si in range(len(sev)):
                v = [q[d][si] - h[d][si] for d in DETECTORS
                     if q[d][si] is not None and h[d][si] is not None]
                row.append(np.mean(v) if v else float("nan"))
            print(f"{p:20s} {a:11s} " + " ".join(f"{x:+7.3f} " for x in row))

    res_dir = ensure_dir(cfg["paths"]["results_dir"])
    dst = Path(res_dir) / f"{PHASE}.json"
    with open(dst, "w") as f:
        json.dump(out, f, indent=2)
    sp = log.save(res_dir)
    job_secs = [r["seconds"] for r in res]
    print(f"\nwrote {dst}\nwrote {sp}  ({log.frame().height} rows)")
    print(f"wall {wall:.1f} s; per (protocol, seed) job: mean {np.mean(job_secs):.1f} s, "
          f"max {np.max(job_secs):.1f} s; per seed (all {len(protocols)} protocols): "
          f"{np.sum(job_secs) / len(seeds):.1f} s CPU")
    if legacy_failed:          # outputs are written first so the run is not lost
        raise AssertionError(f"restructured loop differs from the legacy loop for "
                             f"{legacy_failed} (see legacy_check in the JSON)")


if __name__ == "__main__":
    main()
