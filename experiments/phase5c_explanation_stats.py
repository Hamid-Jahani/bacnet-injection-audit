"""Phase 5c: exact inference for the explanation study (no model rerun required).

The explanation table reports hit RATES over n windows per attack. Rates alone are
hedged in the manuscript as "indicative"; this script replaces that hedge with exact
inference wherever the data permit:

  * Jeffreys and Clopper-Pearson intervals for every reported rate, including the
    degenerate 0.00 and 1.00 cells where a normal-approximation interval is undefined.
  * Exact McNemar contrasts between attribution methods, by two routes:
      - From the summary table alone, when per-window indicators are unavailable. The 2x2
        discordance table is then unobserved but CONSTRAINED by the margins (b - c is
        fixed), so we enumerate every table consistent with them and report the p-value
        RANGE. If even the conservative end is significant, the contrast is proven without
        the missing detail; if not, the script says so instead of guessing.
      - Directly, when phase5b has dumped per-window indicators (--hits). These give the
        observed b and c, so the p-values are exact rather than bounded, cover contrasts
        the margins leave indeterminate, and are Holm-corrected within each attack.

Run: python -m experiments.phase5c_explanation_stats [--hits results/phase5_hits.json]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats

METRICS = ["direct_hit@K", "indirect_hit@K"]
ALPHA = 0.05


def counts_from_rate(rate: float, n: int) -> int:
    """Recover the integer hit count from a rate stored rounded to 3 decimals.

    The stored rate is x/n rounded, so for most n it is NOT an exact multiple of 1/n --
    e.g. 31/46 stores as 0.674 and 0.674*46 = 31.004. Requiring exactness made this raise
    for every window count that does not divide a power of ten, which is most of them.
    We recover x by rounding and verify it round-trips to the same 3-dp string.
    """
    x = int(round(rate * n))
    x = max(0, min(n, x))
    if f"{x / n:.3f}" != f"{rate:.3f}":
        raise ValueError(f"rate {rate} is not consistent with any count out of {n}")
    return x


def jeffreys_ci(x: int, n: int, alpha: float = ALPHA) -> tuple[float, float]:
    """Jeffreys (Beta(1/2,1/2) posterior) interval; degenerate ends are one-sided."""
    lo = 0.0 if x == 0 else float(stats.beta.ppf(alpha / 2, x + 0.5, n - x + 0.5))
    hi = 1.0 if x == n else float(stats.beta.ppf(1 - alpha / 2, x + 0.5, n - x + 0.5))
    return lo, hi


def clopper_pearson_ci(x: int, n: int, alpha: float = ALPHA) -> tuple[float, float]:
    lo = 0.0 if x == 0 else float(stats.beta.ppf(alpha / 2, x, n - x + 1))
    hi = 1.0 if x == n else float(stats.beta.ppf(1 - alpha / 2, x + 1, n - x))
    return lo, hi


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar (binomial sign test on the discordant pairs)."""
    if b + c == 0:
        return 1.0
    return float(stats.binomtest(b, b + c, 0.5).pvalue)


def mcnemar_pvalue_range(x_a: int, x_b: int, n: int) -> dict:
    """Enumerate every discordance table (b, c) consistent with the observed margins.

    Constraints: b - c = x_a - x_b (each concordant-hit pair cancels), b <= x_a,
    c <= x_b, b <= n - x_b, c <= n - x_a, b + c <= n.
    """
    d = x_a - x_b
    tables = []
    for c in range(0, n + 1):
        b = c + d
        if b < 0 or b + c > n:
            continue
        if b > min(x_a, n - x_b) or c > min(x_b, n - x_a):
            continue
        tables.append((b, c))
    if not tables:
        return {"determined": False, "tables": 0}
    ps = {(b, c): mcnemar_exact(b, c) for b, c in tables}
    p_min, p_max = min(ps.values()), max(ps.values())
    return {
        "determined": len(tables) == 1,
        "n_tables": len(tables),
        "p_min": p_min,
        "p_max": p_max,
        "worst_case_table": max(ps, key=ps.get),
        "significant_regardless": bool(p_max < ALPHA),
    }


def holm(pvals: dict) -> dict:
    """Holm-Bonferroni step-down adjustment over a family of contrasts."""
    order = sorted(pvals, key=pvals.get)
    m, adj, prev = len(order), {}, 0.0
    for i, k in enumerate(order):
        v = min(1.0, (m - i) * pvals[k])
        prev = adj[k] = max(prev, v)     # enforce monotonicity
    return adj


def exact_contrasts_from_hits(hits_path: str, alpha: float = ALPHA) -> dict:
    """Exact McNemar from the observed per-window indicators (no margin bounding needed)."""
    blob = json.load(open(hits_path))
    out = {"nsamples": blob.get("nsamples"), "top_k": blob.get("top_k"), "attacks": {}}
    for attack, d in blob["hits"].items():
        keys = [k for k in d if k != "windows"]
        raw, detail = {}, {}
        for i, a in enumerate(keys):
            for b in keys[i + 1:]:
                if a.split("|")[1] != b.split("|")[1]:
                    continue                      # compare like metric with like
                va, vb = np.array(d[a]), np.array(d[b])
                nb = int(((va == 1) & (vb == 0)).sum())
                nc = int(((va == 0) & (vb == 1)).sum())
                key = f"{a} vs {b}"
                raw[key] = mcnemar_exact(nb, nc)
                detail[key] = {"b": nb, "c": nc, "n": len(va),
                               "rate_a": float(va.mean()), "rate_b": float(vb.mean())}
        adj = holm(raw) if raw else {}
        out["attacks"][attack] = {k: detail[k] | {"p_exact": raw[k], "p_holm": adj[k],
                                                  "significant": bool(adj[k] < alpha)}
                                  for k in raw}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=None, help="default <results_dir>/phase5_injected_explanation.json")
    ap.add_argument("--hits", default=None,
                    help="per-window indicators from phase5b (default <results_dir>/phase5_hits.json); "
                         "enables exact (not bounded) McNemar")
    ap.add_argument("--out", default=None, help="default <results_dir>/phase5c_explanation_stats.json")
    ap.add_argument("--config", default=None, help="config whose results_dir sets the default paths")
    args = ap.parse_args()
    from src.config import results_path
    args.results = args.results or results_path("phase5_injected_explanation.json", args.config)
    args.hits = args.hits or results_path("phase5_hits.json", args.config)
    args.out = args.out or results_path("phase5c_explanation_stats.json", args.config)

    res = json.load(open(args.results))
    out: dict = {"alpha": ALPHA, "intervals": {}, "contrasts": {}}

    print(f"{'attack':11s} {'method':16s} {'metric':15s} {'x/n':>7s} "
          f"{'Jeffreys 95%':>18s} {'Clopper-Pearson':>18s}")
    print("-" * 92)
    for attack, methods in res.items():
        out["intervals"][attack] = {}
        for method, sc in methods.items():
            n = sc["n"]
            out["intervals"][attack][method] = {}
            for metric in METRICS:
                x = counts_from_rate(sc[metric], n)
                jl, jh = jeffreys_ci(x, n)
                cl, ch = clopper_pearson_ci(x, n)
                out["intervals"][attack][method][metric] = {
                    "x": x, "n": n, "rate": x / n,
                    "jeffreys": [round(jl, 4), round(jh, 4)],
                    "clopper_pearson": [round(cl, 4), round(ch, 4)],
                }
                print(f"{attack:11s} {method:16s} {metric:15s} {x:3d}/{n:<3d} "
                      f"[{jl:.3f}, {jh:.3f}]".rjust(0) + f"   [{cl:.3f}, {ch:.3f}]")

    print("\nExact McNemar contrasts (p-value range over all discordance tables "
          "consistent with the margins)\n" + "-" * 92)
    print(f"{'attack':11s} {'contrast':36s} {'metric':15s} {'p range':>22s}  verdict")
    for attack, methods in res.items():
        out["contrasts"][attack] = {}
        names = list(methods)
        for i, a in enumerate(names):
            for b_name in names[i + 1:]:
                n = methods[a]["n"]
                for metric in METRICS:
                    xa = counts_from_rate(methods[a][metric], n)
                    xb = counts_from_rate(methods[b_name][metric], n)
                    if xa == xb:
                        continue
                    r = mcnemar_pvalue_range(xa, xb, n)
                    key = f"{a}_vs_{b_name}|{metric}"
                    out["contrasts"][attack][key] = r | {"x_a": xa, "x_b": xb, "n": n}
                    if r.get("n_tables", 0) == 0:
                        continue
                    verdict = ("PROVEN significant" if r["significant_regardless"]
                               else "indeterminate without per-window data")
                    rng = (f"{r['p_min']:.2e}" if r["determined"]
                           else f"{r['p_min']:.2e}-{r['p_max']:.2e}")
                    print(f"{attack:11s} {a + ' vs ' + b_name:36s} {metric:15s} {rng:>22s}  {verdict}")

    if Path(args.hits).exists():
        ex = exact_contrasts_from_hits(args.hits)
        out["exact_contrasts"] = ex
        print(f"\nExact McNemar from observed per-window indicators "
              f"(nsamples={ex['nsamples']}, Holm-corrected within attack)\n" + "-" * 92)
        print(f"{'attack':11s} {'contrast':52s} {'b/c':>7s} {'p_exact':>10s} {'p_holm':>10s}")
        for attack, cs in ex["attacks"].items():
            for k, v in sorted(cs.items(), key=lambda kv: kv[1]["p_exact"]):
                if not v["significant"]:
                    continue
                short = k.replace("|direct", " (dir)").replace("|indirect", " (ind)")
                print(f"{attack:11s} {short:52s} {v['b']:3d}/{v['c']:<3d} "
                      f"{v['p_exact']:10.2e} {v['p_holm']:10.2e}")
        n_sig = sum(v["significant"] for cs in ex["attacks"].values() for v in cs.values())
        n_tot = sum(len(cs) for cs in ex["attacks"].values())
        print(f"\n{n_sig}/{n_tot} contrasts significant after Holm correction.")
    else:
        print(f"\n(no per-window indicators at {args.hits}; "
              f"re-run phase5b to enable exact contrasts)")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=2)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
