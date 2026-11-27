"""Phase 5e: report the integrated-SHAP top-K metric as a function of its seed depth M.

phase5d infers the confound from published summary metrics alone (no model rerun). This
script consumes the DIRECT measurement produced by the phase5b sweep and renders the
sensitivity curve that should replace the single-M row in the explanation table.

Reading the output: the integrated ranking places the M highest reconstruction-error
features first, so at M=K its top-K is by construction the reconstruction-error top-K and
its hit rate must equal that method's exactly. Any M below K is a blend of the error
ranking and the SHAP contributor ranking. A metric that moves sharply with M is measuring
M, not the attribution.

Run (after phase5b has been re-run with a sweep):
    python -m experiments.phase5e_msweep_report
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=None, help="default <results_dir>/phase5_injected_explanation.json")
    ap.add_argument("--out", default=None, help="default <results_dir>/phase5e_msweep.json")
    ap.add_argument("--tex", default=None, help="also emit a LaTeX tabular to this path")
    ap.add_argument("--config", default=None, help="config whose results_dir sets the default paths")
    args = ap.parse_args()
    from src.config import results_path
    args.results = args.results or results_path("phase5_injected_explanation.json", args.config)
    args.out = args.out or results_path("phase5e_msweep.json", args.config)

    res = json.load(open(args.results))
    attacks = list(res)
    depths: list[int] = sorted({int(m.group(1)) for a in attacks for k in res[a]
                                if (m := re.fullmatch(r"shap_integrated_M(\d+)", k))})
    if not depths:
        raise SystemExit("no shap_integrated_M* rows found -- re-run phase5b with --top-m-sweep")

    baseline = {a: res[a]["error_topK"]["direct_hit@K"] for a in attacks}
    out = {"depths": depths, "attacks": {}}

    print("Integrated-SHAP direct hit@K as a function of seed depth M")
    print("(error_topK shown for reference: at M=K the two are identical by construction)\n")
    hdr = "  ".join(f"M={m}" for m in depths)
    print(f"{'attack':12s} {hdr}   error_topK   spread over M")
    print("-" * 76)
    for a in attacks:
        vals = [res[a][f"shap_integrated_M{m}"]["direct_hit@K"] for m in depths]
        spread = max(vals) - min(vals)
        cells = "  ".join(f"{v:4.2f}" for v in vals)
        print(f"{a:12s} {cells}   {baseline[a]:10.2f}   {spread:13.2f}")
        out["attacks"][a] = {
            "direct_hit_by_M": dict(zip(map(str, depths), vals)),
            "indirect_hit_by_M": {str(m): res[a][f"shap_integrated_M{m}"]["indirect_hit@K"]
                                  for m in depths},
            "error_topK_direct_hit": baseline[a],
            "spread_over_M": round(spread, 4),
            "identical_to_error_topK_at_M_eq_K": bool(
                abs(vals[-1] - baseline[a]) < 1e-9),
        }

    worst = max(out["attacks"].values(), key=lambda v: v["spread_over_M"])
    print(f"\nLargest swing attributable purely to the seed depth: {worst['spread_over_M']:.2f} "
          f"direct-hit.")
    print("Any single-M number in the explanation table inherits that sensitivity, which is "
          "why\nthe curve, not one cell, is the honest summary.")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=2)
    print(f"\nwrote {args.out}")

    if args.tex:
        rows = ["\\begin{tabular}{@{}l" + "c" * len(depths) + "c@{}}", "\\toprule",
                "Attack & " + " & ".join(f"$M{{=}}{m}$" for m in depths)
                + " & Recon-error top-$K$ \\\\", "\\midrule"]
        for a in attacks:
            v = out["attacks"][a]["direct_hit_by_M"]
            rows.append(a.capitalize() + " & " + " & ".join(f"{v[str(m)]:.2f}" for m in depths)
                        + f" & {baseline[a]:.2f} \\\\")
        rows += ["\\bottomrule", "\\end{tabular}"]
        Path(args.tex).write_text("\n".join(rows), encoding="utf-8")
        print(f"wrote {args.tex}")


if __name__ == "__main__":
    main()
