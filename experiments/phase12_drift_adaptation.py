"""Phase 12: can the cross-day drift failure be repaired, and at what cost?

The chart calibrated on the benign capture alarms on essentially every window of every
attack capture -- including those captures' own benign segments -- so whole-capture
detection is dominated by day-to-day drift rather than by the attack. Reported alone that
is a dead end. This script asks the constructive follow-up: which, if any, of the standard
domain-adaptation moves recovers discrimination, and what does each one give up?

Strategies, in increasing order of what they assume:

  source          reference (mu0, Sigma) and threshold H from the benign capture. The
                  configuration in the paper; the baseline to beat.
  recalibrate_h   keep the source reference, re-fit only H on benign traffic from the
                  target capture. Cheapest possible fix; assumes a benign sample exists.
  refit_reference re-estimate mu0 and Sigma AND H from the target's benign traffic. Full
                  per-capture recalibration.
  rolling         fully unsupervised streaming: mu0/Sigma from a trailing window of recent
                  traffic, whatever its label. The only strategy deployable without a
                  labelled benign sample -- and the one that can adapt to the attack and
                  mask it, which is measured here rather than assumed away.

Evaluation is strictly within a capture: the benign segment is split in temporal order
into an adaptation half and a held-out evaluation half; FPR is measured on the held-out
benign half and TPR on the covert segment, so no window is used both to adapt and to
score. Only the three covert captures carry in-capture benign traffic; the falsifying and
modifying captures are entirely attack, so no unsupervised adaptation is possible from
them at all -- itself a deployment-relevant finding.

IMPORTANT CONFOUND, stated because this study is about exactly this class of mistake: in
these captures the covert segment PRECEDES the benign one, so covert and benign windows
differ in time-in-capture as well as in content. Any ranking metric computed across the
two (AUC below) is therefore partly a test of segment order, the same capture-of-origin
trap the paper documents elsewhere. The AUC column is retained for completeness but is NOT
the basis of any claim; the defensible readings are the operating-point columns, where
each strategy's threshold is calibrated on benign traffic and FPR/TPR are then read off.
The honest estimate of covert detectability remains the timing-subspace, within-capture
measurement reported in the results section.

Run: python -m experiments.phase12_drift_adaptation
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from src.config import load_config, ensure_dir
from src.eval.runner import load_model, load_split, error_vectors, partition_errors
from src.eval.heldout import normal_raw
from src.monitor.mcusum import MCUSUM

COVERT_CAPTURES = ["CCA-plaintext", "CCA-hash", "CCA-encryption"]
STRATEGIES = ["source", "recalibrate_h", "refit_reference", "rolling"]


def rolling_statistic(E: np.ndarray, k: float, window: int, min_hist: int,
                      H: float | None = None) -> np.ndarray:
    """Chart statistic with a reference re-estimated from a trailing window of history.

    Unsupervised: the trailing window is whatever recently arrived, so a slow attack can be
    absorbed into the reference. That masking is the cost of needing no labelled benign
    sample, and is exactly what the TPR column measures.

    `H` enables the same non-latching reset the fixed-reference chart uses. Without it the
    statistic accumulates without bound, so late windows outscore early ones on position
    alone -- the failure mode this study exists to avoid. It is therefore applied in two
    passes: once without a threshold to choose H, then again with it.
    """
    n, d = E.shape
    Y = np.zeros(n)
    S = np.zeros(d)
    for i in range(n):
        lo = max(0, i - window)
        hist = E[lo:i]
        if len(hist) < min_hist:
            continue
        mu = hist.mean(axis=0)
        var = hist.var(axis=0) + 1e-6
        Sx = S + (E[i] - mu) / np.sqrt(var)          # diagonal scaling keeps this O(d)
        C = float(np.sqrt(max(Sx @ Sx, 0.0)))
        S = np.zeros(d) if C <= k else Sx * (1.0 - k / C)
        y = float(np.sqrt(max(S @ S, 0.0)))
        Y[i] = y
        if H is not None and y > H:
            S = np.zeros(d)                          # reset after a signal, as in MCUSUM.run
    return Y


def alarm_rate(chart: MCUSUM, E: np.ndarray, H: float) -> float:
    """Fraction of windows raising a signal, with the non-latching reset enabled.

    The reset matters: without it the statistic accumulates monotonically, so any segment
    late in a capture out-scores any segment early in it and the comparison degenerates
    into a test of segment order rather than of content.
    """
    return chart.run(E, H=H, reset=True)["n_alarms"] / max(len(E), 1)


def calibrate_for_fpr(chart: MCUSUM, E_benign: np.ndarray, target_fpr: float,
                      n_iter: int = 40) -> float:
    """Binary-search H so the resetting chart alarms on ~target_fpr of a benign segment."""
    lo, hi = 0.0, 1.0
    for _ in range(60):
        if alarm_rate(chart, E_benign, hi) <= target_fpr:
            break
        hi *= 1.5
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        if alarm_rate(chart, E_benign, mid) > target_fpr:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-fpr", type=float, default=0.05,
                    help="operating point set on the ADAPTATION benign half")
    ap.add_argument("--rolling-window", type=int, default=200)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config) if args.config else load_config()
    L, k = cfg["model"]["seq_len"], cfg["mcusum"]["k"]
    model, scaler, cols = load_model(cfg)
    split = load_split(cfg)

    # source reference: benign capture's train block, exactly as in the paper
    Xn = scaler.transform(normal_raw(cfg, cols))
    E_tr, _ = partition_errors(Xn, model, np.array(split["train"]), L)
    src = MCUSUM(k=k).fit(E_tr)
    E_ca, _ = partition_errors(Xn, model, np.array(split["calib"]), L)
    src.calibrate_h(E_ca, cfg["mcusum"]["arl0_target"])
    print(f"source chart: H={src.H:.2f} (ARL0 target {cfg['mcusum']['arl0_target']})\n")

    out = {"target_fpr": args.target_fpr, "rolling_window": args.rolling_window, "captures": {}}
    for stem in COVERT_CAPTURES:
        d = error_vectors(stem, cfg, model, scaler, cols)
        E, is_att = d["E"], d["is_attack"].astype(bool)
        ben_idx = np.flatnonzero(~is_att)
        att_idx = np.flatnonzero(is_att)
        if len(ben_idx) < 40 or len(att_idx) < 10:
            continue
        half = len(ben_idx) // 2
        adapt_idx, eval_idx = ben_idx[:half], ben_idx[half:]   # temporal order preserved
        res = {}

        # Each segment is charted from a zero state so the measurement reflects that
        # segment's own behaviour rather than its position in the capture.
        E_adapt, E_eval, E_att = E[adapt_idx], E[eval_idx], E[att_idx]

        for strat in STRATEGIES:
            if strat == "rolling":
                # Two passes: pick H on the adaptation half without a threshold, then re-run
                # every segment WITH the reset so the statistic cannot accumulate on position.
                Y_ad0 = rolling_statistic(E[adapt_idx], k, args.rolling_window, 50)
                H = (float(np.quantile(Y_ad0[Y_ad0 > 0], 1 - args.target_fpr))
                     if (Y_ad0 > 0).any() else 0.0)
                # each scored segment is prefixed with the adaptation half purely to warm the
                # trailing window, then that prefix is discarded
                Y_ev = rolling_statistic(E[np.r_[adapt_idx, eval_idx]], k,
                                         args.rolling_window, 50, H)[len(adapt_idx):]
                Y_at = rolling_statistic(E[np.r_[adapt_idx, att_idx]], k,
                                         args.rolling_window, 50, H)[len(adapt_idx):]
                fpr, tpr = float((Y_ev > H).mean()), float((Y_at > H).mean())
                y_ben, y_att = Y_ev, Y_at
            else:
                chart = MCUSUM(k=k)
                if strat == "refit_reference":
                    chart.fit(E_adapt)
                else:
                    chart.mu0, chart.Sinv = src.mu0, src.Sinv
                H = src.H if strat == "source" else calibrate_for_fpr(
                    chart, E_adapt, args.target_fpr)
                fpr = alarm_rate(chart, E_eval, H)
                tpr = alarm_rate(chart, E_att, H)
                y_ben = chart.run(E_eval, H=H, reset=True)["Y"]
                y_att = chart.run(E_att, H=H, reset=True)["Y"]

            y = np.r_[np.zeros(len(y_ben)), np.ones(len(y_att))]
            auc = float(roc_auc_score(y, np.r_[y_ben, y_att]))
            res[strat] = {"H": float(H), "fpr_heldout_benign": round(fpr, 4),
                          "tpr_covert": round(tpr, 4), "auc": round(auc, 4),
                          "youden": round(tpr - fpr, 4)}

        out["captures"][stem] = {"n_benign_adapt": int(len(adapt_idx)),
                                 "n_benign_eval": int(len(eval_idx)),
                                 "n_covert": int(len(att_idx)), "strategies": res}
        print(f"--- {stem}  (adapt {len(adapt_idx)} benign / eval {len(eval_idx)} benign "
              f"/ {len(att_idx)} covert)")
        print(f"    {'strategy':16s} {'FPR':>8s} {'TPR':>8s} {'TPR-FPR':>9s} {'AUC':>8s}")
        for s in STRATEGIES:
            r = res[s]
            print(f"    {s:16s} {r['fpr_heldout_benign']:8.3f} {r['tpr_covert']:8.3f} "
                  f"{r['youden']:9.3f} {r['auc']:8.3f}")
        print()

    print("=== summary: mean over covert captures ===")
    print(f"{'strategy':16s} {'FPR':>8s} {'TPR':>8s} {'TPR-FPR':>9s} {'AUC':>8s}")
    for s in STRATEGIES:
        vals = [c["strategies"][s] for c in out["captures"].values()]
        print(f"{s:16s} {np.mean([v['fpr_heldout_benign'] for v in vals]):8.3f} "
              f"{np.mean([v['tpr_covert'] for v in vals]):8.3f} "
              f"{np.mean([v['youden'] for v in vals]):9.3f} "
              f"{np.mean([v['auc'] for v in vals]):8.3f}")

    dst = Path(ensure_dir(cfg["paths"]["results_dir"])) / "phase12_drift_adaptation.json"
    json.dump(out, open(dst, "w"), indent=2)
    print(f"\nwrote {dst}")
    print("\nNote: falsifying and modifying captures contain NO benign windows, so none of")
    print("these strategies can be applied to them from the capture alone.")


if __name__ == "__main__":
    main()
