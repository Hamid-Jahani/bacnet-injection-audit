"""Phase 5b: rigorous explanation evaluation via controlled attack injection.

Inject each attack's exact feature transformation onto real normal windows (same
conditions), then attribute the resulting anomaly with SHAP / corr-max / error-topK and
score the top-K against the direct/indirect ground truth. This isolates each attack's
known footprint, avoiding the cross-day confound of the raw captures.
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

from src.config import load_config, ensure_dir
from src.eval.runner import load_model, load_split, partition_errors
from src.eval.heldout import normal_raw, covert_timing_pool, inject as inject_attack, ATTACKS
from src.models.tcn_ae import reconstruction_error
from src.monitor.mcusum import MCUSUM
from src.explain.corrmax import corrmax_contributions
from src.explain.shap_ae import explain_indices, seed_shap_vectors, rank_from_seed_vectors
from src.explain.attribution_eval import top_k_names, evaluate


def _seq(Xctx: np.ndarray, Xlast: np.ndarray, idx: int, seq_len: int) -> np.ndarray:
    start = idx - seq_len + 1
    if start < 0:
        ctx = np.vstack([np.repeat(Xctx[:1], -start, axis=0), Xctx[:idx]])
    else:
        ctx = Xctx[start:idx]
    return np.vstack([ctx, Xlast[idx:idx + 1]])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-windows", type=int, default=0,
                    help="explained windows per attack; 0 = every eligible test window")
    # kernel SHAP's own default budget is 2*d+2048 (=2190 at d=71); 400 is 18% of that and
    # yields noisy attributions, which matters because we report a NEGATIVE result about SHAP.
    ap.add_argument("--nsamples", type=int, default=2190)
    ap.add_argument("--top-m-sweep", type=int, nargs="*", default=None,
                    help="seed depths M for the integrated ranking; its top-K metric is a "
                         "function of M (M>=K reduces it to error-topK), so sweep instead of "
                         "reporting one arbitrary value. Default: 1..K")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config) if args.config else load_config()
    seq_len, k = cfg["model"]["seq_len"], cfg["shap"]["top_k_explain"]
    rng = np.random.default_rng(cfg["seed"])

    model, scaler, columns = load_model(cfg)
    ix = {c: i for i, c in enumerate(columns)}
    split = load_split(cfg)
    train_idx, test_idx = np.array(split["train"]), np.array(split["test"])

    Xn_raw = normal_raw(cfg, columns)
    Xn_std = scaler.transform(Xn_raw)
    cov_timing = covert_timing_pool(cfg)

    # MCUSUM reference (mu0, Sinv) from TRAIN-block within-block AE errors; SHAP
    # background from the TRAIN block too (disjoint from explained TEST windows).
    E_tr, _ = partition_errors(Xn_std, model, train_idx, seq_len)
    chart = MCUSUM(k=cfg["mcusum"]["k"]).fit(E_tr)
    bg_idx = train_idx[train_idx >= seq_len - 1]
    bg = Xn_std[rng.choice(bg_idx, size=min(cfg["shap"]["background_size"], len(bg_idx)), replace=False)]
    # explained windows come from the WITHIN-BLOCK test set (same set phase4/6/7 use), so a
    # window's causal context never crosses a partition boundary (these last-window indices
    # are >= seq_len-1 deep into their contiguous test chunk).
    _, test_widx = partition_errors(Xn_std, model, test_idx, seq_len)

    results, hits, shap_fig = {}, {}, None
    for atype in ATTACKS:
        gt = cfg["attack_ground_truth"][atype]
        if atype in ("falsifying", "modifying"):           # physical attacks need a running chiller
            p = Xn_raw[test_widx, ix["power"]]
            pool = test_widx[(~np.isnan(p)) & (p > 0)]
        else:
            pool = test_widx
        if len(pool) < 2:
            continue
        n_sel = len(pool) if args.n_windows <= 0 else min(args.n_windows, len(pool))
        sel = rng.choice(pool, size=n_sel, replace=False)
        Xinj_std = scaler.transform(inject_attack(atype, Xn_raw.copy(), columns, rng, cov_timing))

        seqs = np.stack([_seq(Xn_std, Xinj_std, int(i), seq_len) for i in sel]).astype(np.float32)
        E_sel = reconstruction_error(model, torch.tensor(seqs)).numpy()

        m_sweep = args.top_m_sweep if args.top_m_sweep else list(range(1, k + 1))
        shap_scores, integ_by_m = [], {m: [] for m in m_sweep}
        for w, i in enumerate(sel):
            np.random.seed((cfg["seed"] + int(i)) % (2 ** 32))   # kernel-SHAP samples via global RNG: pin per window for reproducibility
            Xmix = Xn_std.copy(); Xmix[int(i)] = Xinj_std[int(i)]
            shap_scores.append(explain_indices(model, Xmix, [int(i)], seq_len, bg, args.nsamples)[0])
            # cache the deepest seed's per-feature SHAP vectors once; every shallower M reuses
            # them (its contributor score is the sum over the first M), so the sweep adds no
            # kernel-SHAP calls beyond the deepest depth.
            sv_by_j = seed_shap_vectors(E_sel[w], model, Xmix, int(i), seq_len, bg,
                                        max(m_sweep), args.nsamples)
            for m in m_sweep:
                integ_by_m[m].append(
                    rank_from_seed_vectors(E_sel[w], sv_by_j, columns, m)[:k])
        shap_scores = np.vstack(shap_scores)

        methods = {
            "error_topK": top_k_names(E_sel, columns, k, use_abs=False),
            "corrmax": top_k_names(corrmax_contributions(E_sel, chart.mu0, chart.Sinv), columns, k, use_abs=False),
            "shap_total": top_k_names(shap_scores, columns, k, use_abs=True),
        } | {f"shap_integrated_M{m}": integ_by_m[m] for m in m_sweep}
        results[atype] = {m: evaluate(tk, gt["direct"], gt["indirect"], k) for m, tk in methods.items()}
        # per-window hit indicators -> exact McNemar contrasts downstream (phase5c)
        direct_s = set(gt["direct"]); rel_s = direct_s | set(gt["indirect"])
        hits[atype] = {"windows": [int(i) for i in sel]} | {
            f"{m}|{lbl}": [int(any(f in s for f in row)) for row in tk]
            for m, tk in methods.items() for lbl, s in (("direct", direct_s), ("indirect", rel_s))}
        if atype == "falsifying":
            shap_fig = (np.abs(shap_scores).mean(0), columns)

    print(f"\n{'attack':12s} {'method':10s} {'dir@K':>6s} {'ind@K':>6s} {'mrr':>5s} {'prec':>5s}")
    for atype, mr in results.items():
        for m, sc in mr.items():
            print(f"{atype:12s} {m:10s} {sc['direct_hit@K']:6.2f} {sc['indirect_hit@K']:6.2f} "
                  f"{sc['direct_mrr']:5.2f} {sc['precision@K']:5.2f}")

    res_dir = ensure_dir(cfg["paths"]["results_dir"])
    json.dump(results, open(Path(res_dir) / "phase5_injected_explanation.json", "w"), indent=2)
    json.dump({"nsamples": args.nsamples, "top_k": k, "hits": hits},
              open(Path(res_dir) / "phase5_hits.json", "w"), indent=2)
    if shap_fig:
        vals, names = shap_fig
        order = np.argsort(-vals)[:15]
        fig_dir = ensure_dir(Path(res_dir) / "figures")
        plt.figure(figsize=(6, 4))
        plt.barh([names[i] for i in order][::-1], vals[order][::-1])
        plt.xlabel("mean |SHAP|"); plt.title("SHAP feature contribution (injected Falsifying)")
        plt.tight_layout(); plt.savefig(Path(fig_dir) / "phase5_shap_injected_falsifying.png", dpi=150); plt.close()
        print("saved injected-SHAP figure")


if __name__ == "__main__":
    main()
