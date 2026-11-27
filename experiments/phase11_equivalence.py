"""Phase 11: turn "no significant difference" into a formal equivalence claim (TOST).

Failing to reject a null is not evidence of equivalence -- it is compatible with a real
difference the design was too small to see. The paper's saturation argument needs the
stronger statement, so we invert the burden of proof with two one-sided tests: fix an
equivalence margin delta on the paired AUC difference and ask whether the 90% confidence
interval of that difference lies entirely inside [-delta, +delta]. If it does, the
detectors are statistically equivalent at that margin; if it does not, we say so.

Two degenerate cases matter here and are handled explicitly rather than papered over:

  * All paired differences identically zero. Several detectors sit at exactly 1.000 on
    every seed, so the difference has zero mean AND zero variance. A t-based TOST is
    undefined (0/0), but the conclusion is stronger than any test: the two detectors made
    identical rankings on every seed, so equivalence holds for any margin delta > 0. This
    is reported as "exact" rather than as a p-value.
  * Zero variance with a non-zero mean difference. The interval collapses to a point, and
    equivalence is decided by whether that point falls inside the margin.

Read alongside the dose-response sweep: equivalence at full attack strength is precisely
the symptom of saturation, not a claim that the detectors are interchangeable in general.

Run: python -m experiments.phase11_equivalence
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats

DEFAULT_MARGINS = [0.01, 0.02, 0.05]


def tost_paired(diff: np.ndarray, delta: float, alpha: float = 0.05) -> dict:
    """Two one-sided tests on paired differences against +/- delta."""
    n = len(diff)
    mean = float(np.mean(diff))
    sd = float(np.std(diff, ddof=1)) if n > 1 else 0.0

    if np.allclose(diff, 0.0):
        return {"n": n, "mean_diff": 0.0, "sd": 0.0, "mode": "exact_zero",
                "ci90": [0.0, 0.0], "equivalent": bool(delta > 0), "p_tost": 0.0,
                "note": "all paired differences identically zero on every seed; "
                        "equivalence holds for any positive margin"}
    if sd == 0.0:
        inside = abs(mean) < delta
        return {"n": n, "mean_diff": mean, "sd": 0.0, "mode": "degenerate_zero_variance",
                "ci90": [mean, mean], "equivalent": bool(inside), "p_tost": 0.0 if inside else 1.0,
                "note": "zero variance across seeds; interval is a point"}

    se = sd / np.sqrt(n)
    df = n - 1
    t_lo = (mean + delta) / se          # H0: diff <= -delta
    t_hi = (mean - delta) / se          # H0: diff >= +delta
    p_lo = 1 - stats.t.cdf(t_lo, df)
    p_hi = stats.t.cdf(t_hi, df)
    p = float(max(p_lo, p_hi))
    crit = stats.t.ppf(1 - alpha, df)   # 90% CI == the TOST interval at alpha=0.05
    lo, hi = mean - crit * se, mean + crit * se
    return {"n": n, "mean_diff": mean, "sd": sd, "mode": "tost",
            "ci90": [float(lo), float(hi)],
            "equivalent": bool(lo > -delta and hi < delta), "p_tost": p}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=None, help="default <results_dir>/phase7_multiseed.json")
    ap.add_argument("--margins", type=float, nargs="*", default=DEFAULT_MARGINS)
    ap.add_argument("--reference", default="TCN-AE")
    ap.add_argument("--out", default=None, help="default <results_dir>/phase11_equivalence.json")
    ap.add_argument("--config", default=None, help="config whose results_dir sets the default paths")
    args = ap.parse_args()
    from src.config import results_path
    args.results = args.results or results_path("phase7_multiseed.json", args.config)
    args.out = args.out or results_path("phase11_equivalence.json", args.config)

    blob = json.load(open(args.results))
    raw = blob["raw_auc"]
    out = {"reference": args.reference, "margins": args.margins, "attacks": {}}

    print(f"Paired TOST equivalence of {args.reference} against each baseline "
          f"(per attack, over seeds)\n")
    for attack, dets in raw.items():
        ref = np.asarray(dets[args.reference], float)
        out["attacks"][attack] = {}
        print(f"--- {attack}  (n={len(ref)} seeds)")
        print(f"{'baseline':18s} {'mean d':>8s} {'sd':>7s} {'90% CI':>18s}  "
              + "  ".join(f"d={m:<5g}" for m in args.margins))
        for name, vals in dets.items():
            if name == args.reference:
                continue
            diff = ref - np.asarray(vals, float)
            per_margin = {str(m): tost_paired(diff, m) for m in args.margins}
            first = per_margin[str(args.margins[0])]
            verdicts = "  ".join(
                ("EQUIV" if per_margin[str(m)]["equivalent"] else " no  ").ljust(7)
                for m in args.margins)
            ci = f"[{first['ci90'][0]:+.4f},{first['ci90'][1]:+.4f}]"
            print(f"{name:18s} {first['mean_diff']:+8.4f} {first['sd']:7.4f} {ci:>18s}  {verdicts}")
            out["attacks"][attack][name] = per_margin
        print()

    print("Interpretation")
    print("-" * 78)
    tightest = min(args.margins)
    for attack, res in out["attacks"].items():
        eq = [b for b, m in res.items() if m[str(tightest)]["equivalent"]]
        neq = [b for b, m in res.items() if not m[str(tightest)]["equivalent"]]
        print(f"  {attack:12s} equivalent at delta={tightest}: "
              f"{', '.join(eq) if eq else 'none'}")
        if neq:
            print(f"  {'':12s} NOT equivalent: {', '.join(neq)}")
    print("\n  Equivalence here is a property of the operating point, not of the detectors:")
    print("  it is the statistical signature of a saturated benchmark. The dose-response")
    print("  sweep shows the same detectors separate once attack strength is reduced.")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=2)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
