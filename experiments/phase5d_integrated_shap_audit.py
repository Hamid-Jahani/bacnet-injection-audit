"""Phase 5d: audit of the integrated-SHAP direct-hit metric.

WHY THIS EXISTS
---------------
The explanation table reports shap_integrated direct-hit = 0.00 on falsifying but 1.00 on
modifying. A referee will read that as a property of Shapley attribution. It is not: it is
a property of the seed depth M (`shap.top_m_error_features`, currently 2) relative to the
evaluation depth K (`shap.top_k_explain`, currently 5).

integrated_ranking() returns
    [err_top_1 .. err_top_M]  ++  [SHAP contributors, de-duplicated]
truncated to K. Therefore the tampered ("direct") feature is scored a hit iff
    rank_err(direct) <= M      OR      direct is among the top (K - M) contributors.
When M >= K the method's top-K is IDENTICAL to the reconstruction-error top-K, so its
direct-hit rate is that of error_topK by construction and measures nothing new.

This script recovers rank_err(direct) from the published metrics without rerunning the
model: direct_hit@K pins the support of the rank distribution to 1..K, and direct_mrr =
mean(1/rank) pins its shape. Enumerating every rank-count vector consistent with both
shows which side of the M cutoff the tampered feature falls on.

Run: python -m experiments.phase5d_integrated_shap_audit
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

TOL = 5e-4  # metrics are stored rounded to 3 dp


def feasible_rank_distributions(mrr: float, direct_hit: float, n: int, k: int) -> list[tuple]:
    """All count vectors over ranks 1..k (plus 'missed') consistent with mrr and hit rate."""
    n_hit = round(direct_hit * n)
    if abs(n_hit / n - direct_hit) > 1e-6:
        return []
    sols = []
    for counts in itertools.product(range(n_hit + 1), repeat=k):
        if sum(counts) != n_hit:
            continue
        # missed windows contribute 0 to the MRR sum
        m = sum(c / (r + 1) for r, c in enumerate(counts)) / n
        if abs(m - mrr) <= TOL:
            sols.append(counts)
    return sols


def rank_support(sols: list[tuple]) -> tuple[int, int]:
    """Min and max rank that carries any mass in ANY feasible solution."""
    lo = min((r + 1 for s in sols for r, c in enumerate(s) if c > 0), default=0)
    hi = max((r + 1 for s in sols for r, c in enumerate(s) if c > 0), default=0)
    return lo, hi


def seed_hit_bounds(sols: list[tuple], n: int, top_m: int) -> tuple[float, float]:
    """Range of the fraction of windows whose tampered feature falls inside the M-deep seed.

    This is the part of integrated-SHAP's direct-hit that is forced by construction: any
    window with rank_err(direct) <= M is a hit no matter what the SHAP contributors say.
    The complement must be earned via the contributor path.
    """
    masses = [sum(s[:top_m]) for s in sols]
    return min(masses) / n, max(masses) / n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=None, help="default <results_dir>/phase5_injected_explanation.json")
    ap.add_argument("--config", default=None, help="default configs/default.yaml")
    ap.add_argument("--out", default=None, help="default <results_dir>/phase5d_integrated_shap_audit.json")
    args = ap.parse_args()
    from src.config import DEFAULT_CONFIG, results_path
    args.results = args.results or results_path("phase5_injected_explanation.json", args.config)
    args.out = args.out or results_path("phase5d_integrated_shap_audit.json", args.config)

    res = json.load(open(args.results))
    cfg_txt = Path(args.config or DEFAULT_CONFIG).read_text(encoding="utf-8")
    top_m = int(next(l for l in cfg_txt.splitlines()
                     if l.strip().startswith("top_m_error_features")).split(":")[1].split("#")[0])
    k = int(next(l for l in cfg_txt.splitlines()
                 if l.strip().startswith("top_k_explain")).split(":")[1].split("#")[0])

    print(f"seed depth M = {top_m} (shap.top_m_error_features), "
          f"evaluation depth K = {k} (shap.top_k_explain)\n")
    print("Recovering the reconstruction-error rank of the tampered feature from "
          "error_topK's (direct_hit, MRR):\n")
    print(f"{'attack':12s} {'x/n':>7s} {'MRR':>6s} {'rank support':>14s} "
          f"{'seed-path hit frac':>20s} {'observed integ.':>16s}  contributor path must supply")
    print("-" * 116)

    out = {"top_m": top_m, "top_k": k, "attacks": {}}
    for attack, methods in res.items():
        e = methods["error_topK"]
        n = e["n"]
        sols = feasible_rank_distributions(e["direct_mrr"], e["direct_hit@K"], n, k)
        if not sols:
            print(f"{attack:12s} (no feasible rank distribution found)")
            continue
        lo, hi = rank_support(sols)
        s_lo, s_hi = seed_hit_bounds(sols, n, top_m)
        # phase5b emits `shap_integrated_M{m}` once it sweeps the seed depth, and plain
        # `shap_integrated` when run at a single depth. Accept either so this audit works
        # against both old and new result files.
        key = (f"shap_integrated_M{top_m}" if f"shap_integrated_M{top_m}" in methods
               else "shap_integrated")
        if key not in methods:
            print(f"{attack:12s} (no integrated-SHAP row; re-run phase5b)")
            continue
        integ = methods[key]["direct_hit@K"]
        x = round(e["direct_hit@K"] * n)
        # what the contributor path must account for, at best and at worst
        need_lo, need_hi = max(0.0, integ - s_hi), max(0.0, integ - s_lo)
        print(f"{attack:12s} {x:3d}/{n:<3d} {e['direct_mrr']:6.3f} "
              f"{f'{lo}-{hi}':>14s} {f'{s_lo:.2f}-{s_hi:.2f}':>20s} {integ:>16.2f}  "
              f"{need_lo:.2f}-{need_hi:.2f}")

        out["attacks"][attack] = {
            "n": n,
            "error_topK_direct_hit": e["direct_hit@K"],
            "error_topK_direct_mrr": e["direct_mrr"],
            "n_feasible_rank_distributions": len(sols),
            "rank_support": [lo, hi],
            "seed_path_hit_fraction_bounds": [round(s_lo, 4), round(s_hi, 4)],
            "shap_integrated_direct_hit": integ,
            "contributor_path_required_bounds": [round(need_lo, 4), round(need_hi, 4)],
            "seed_forced_majority": bool(s_lo >= 0.5),
            "seed_cannot_explain": bool(s_hi < 0.5),
        }

    print("\nDIAGNOSIS")
    print("-" * 116)
    for attack, a in out["attacks"].items():
        s_lo, s_hi = a["seed_path_hit_fraction_bounds"]
        integ = a["shap_integrated_direct_hit"]
        if a["seed_cannot_explain"]:
            verdict = (f"at most {s_hi:.0%} of windows can be hit by the M={top_m} seed, so "
                       f">={1 - s_hi:.0%} depend on the contributor path; the reported "
                       f"{integ:.2f} is dominated by the M<K truncation")
        elif a["seed_forced_majority"]:
            verdict = (f"at least {s_lo:.0%} of windows are hit by the M={top_m} seed alone, so "
                       f"the reported {integ:.2f} is largely forced by construction rather than "
                       f"earned by Shapley attribution")
        else:
            verdict = f"seed path accounts for {s_lo:.0%}-{s_hi:.0%}; neither forced nor excluded"
        print(f"  {attack:12s} integrated direct_hit={integ:.2f}: {verdict}")

    fals, modi = out["attacks"].get("falsifying"), out["attacks"].get("modifying")
    if fals and modi:
        print(f"\n  KEY ASYMMETRY: falsifying seed-path <= {fals['seed_path_hit_fraction_bounds'][1]:.0%}"
              f" vs modifying seed-path >= {modi['seed_path_hit_fraction_bounds'][0]:.0%}.")
        print("  The tampered feature sits DEEPER in the error ranking for falsifying than for")
        print("  modifying, so the same M excludes it in one case and includes it in the other.")
    print("\n  => The integrated direct-hit column is confounded with the seed depth M.")
    print("     Fix: report direct-hit as a sensitivity curve over M in {1..K}; note that at")
    print("     M=K the method's top-K is identical to error_topK by construction.")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=2)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
