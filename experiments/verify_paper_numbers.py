"""Cross-check the numbers asserted in the manuscript against the results JSON.

Transcription drift between an experiment and the text describing it is the easiest way
for an otherwise-correct paper to become wrong, and it is invisible to LaTeX. This script
re-reads the results files and asserts that each value quoted in the body actually appears
there, so the check runs as fast as recompiling.

Run: python -m experiments.verify_paper_numbers
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

BODY = Path("paper/cose_body.tex")
R = Path("results")


MISSING: list[str] = []


def load(name):
    """Load a results file, recording (not silently ignoring) its absence.

    Returning None for a missing file made every downstream check skip, so a fresh
    checkout with no results/ would report ALL NUMBERS MATCH while verifying nothing.
    """
    p = R / name
    if not p.exists():
        MISSING.append(name)
        return None
    return json.load(open(p))


def same(cell: str, want: float, dp: int = 3) -> bool:
    """Compare at the precision the table is printed to, not by absolute epsilon.

    A value like 0.4745 typeset as 0.474 differs from the stored number by exactly one
    half-ulp of the printed precision, which an absolute tolerance flags as a mismatch
    even though the table is correct.
    """
    return f"{float(want):.{dp}f}" == f"{float(cell):.{dp}f}"


def check(label: str, ok: bool, detail: str = "") -> bool:
    print(f"  [{'OK ' if ok else 'BAD'}] {label}" + (f"  -- {detail}" if detail and not ok else ""))
    return ok


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None,
                    help="accepted for uniformity; paths here are repo-relative")
    ap.parse_args()
    body = BODY.read_text(encoding="utf-8")
    fails = 0

    print("dose-response detection thresholds (Table: tab:dose)")
    dr = load("phase8_doseresponse.json")
    if dr:
        name_map = {"PCA": "PCA", "Isolation Forest": "IsolationForest",
                    "One-class SVM": "OCSVM", "Dense AE": "DenseAE", "TCN-AE": "TCN-AE"}
        m = re.search(r"\\label\{tab:dose\}.*?\\bottomrule", body, re.S)
        if not m:
            fails += not check("tab:dose present", False)
        else:
            tbl = m.group(0)
            for row_name, key in name_map.items():
                rm = re.search(re.escape(row_name) + r"\s*&(.*?)\\\\", tbl)
                if not rm:
                    fails += not check(f"row {row_name}", False, "row not found")
                    continue
                cells = [c.strip().replace("\\textbf{", "").replace("}", "")
                         for c in rm.group(1).split("&")]
                for att, cell in zip(["falsifying", "modifying", "covert"], cells):
                    want = dr["attacks"][att]["detection_threshold"][key]
                    ok = same(cell, want)
                    fails += not check(f"{row_name}/{att} = {cell}", ok, f"results say {want}")

    print("\nfeature ablation (Table: tab:ablation)")
    ab = load("phase9_feature_ablation.json")
    if ab:
        mode_rows = {"All (71)": "all", "No derived (63)": "no_derived",
                     "No physical (24)": "no_physical"}
        m = re.search(r"\\label\{tab:ablation\}.*?\\bottomrule", body, re.S)
        tbl = m.group(0) if m else ""
        dets = ["PCA", "IsolationForest", "OCSVM", "DenseAE", "TCN-AE"]
        for disp, mode in mode_rows.items():
            for att in ["Falsifying", "Modifying", "Covert"]:
                rm = re.search(re.escape(att) + r"\s*&(.*?)\\\\",
                               tbl.split(disp)[1] if disp in tbl else "")
                if not rm:
                    continue
                cells = [c.strip() for c in rm.group(1).split("&")]
                for d, cell in zip(dets, cells):
                    want = ab["modes"][mode]["auc"][att.lower()][d]
                    ok = same(cell, want)
                    fails += not check(f"{mode}/{att.lower()}/{d} = {cell}", ok,
                                       f"results say {want}")

    print("\nM-sweep (Table: tab:msweep)")
    ms = load("phase5e_msweep_ns400.json")
    if ms:
        m = re.search(r"\\label\{tab:msweep\}.*?\\bottomrule", body, re.S)
        tbl = m.group(0) if m else ""
        for att in ["Falsifying", "Modifying", "Covert"]:
            rm = re.search(re.escape(att) + r"\s*&(.*?)\\\\", tbl)
            if not rm:
                fails += not check(f"msweep row {att}", False, "row not found")
                continue
            cells = [c.strip() for c in rm.group(1).split("&")]
            a = ms["attacks"][att.lower()]
            wants = [a["direct_hit_by_M"][str(k)] for k in ms["depths"]] + \
                    [a["error_topK_direct_hit"]]
            for cell, want in zip(cells, wants):
                ok = same(cell, want)
                fails += not check(f"msweep {att} cell {cell}", ok, f"results say {want}")

    print("\nTOST equivalence figures quoted in prose")
    tost = load("phase11_equivalence.json")
    if tost:
        oc = tost["attacks"]["falsifying"]["OCSVM"]["0.01"]
        ok = abs(oc["mean_diff"] - 0.0125) < 5e-4
        fails += not check("OC-SVM falsifying mean diff 0.0125", ok, f"{oc['mean_diff']:.4f}")
        lo, hi = oc["ci90"]
        ok = abs(lo - 0.0097) < 5e-4 and abs(hi - 0.0153) < 5e-4
        fails += not check("OC-SVM falsifying CI [0.0097,0.0153]", ok, f"[{lo:.4f},{hi:.4f}]")
        ifd = [tost["attacks"][a]["IsolationForest"]["0.01"]["mean_diff"]
               for a in tost["attacks"]]
        ok = abs(min(ifd) - 0.040) < 2e-3 and abs(max(ifd) - 0.062) < 2e-3
        fails += not check("Isolation Forest range +0.040..+0.062", ok,
                           f"{min(ifd):.4f}..{max(ifd):.4f}")

    print("\nleakage bounds quoted in prose (Sec. leakage)")
    lk = load("phase10_protocol_leakage.json")
    if lk:
        dets = ["PCA", "IsolationForest", "OCSVM", "DenseAE", "TCN-AE"]
        for proto, claim in [("global_scaler", (-0.013, 0.028)),
                             ("cross_block_seq", (-0.011, 0.000))]:
            ds = []
            for att in lk["results"]["honest"]:
                h, p = lk["results"]["honest"][att], lk["results"][proto][att]
                for si in range(len(lk["severities"])):
                    vals = [p[d][si] - h[d][si] for d in dets
                            if p[d][si] is not None and h[d][si] is not None]
                    if vals:
                        ds.append(sum(vals) / len(vals))
            ok = abs(min(ds) - claim[0]) < 2e-3 and abs(max(ds) - claim[1]) < 2e-3
            fails += not check(f"{proto} range {claim}", ok, f"{min(ds):+.3f}..{max(ds):+.3f}")

    if MISSING:
        print("\nMISSING results files (nothing was verified against these):")
        for m in MISSING:
            print(f"  - {m}")
        print("Run the pipeline before trusting this check.")
    ok = not fails and not MISSING
    print(f"\n{'ALL NUMBERS MATCH' if ok else f'{fails} MISMATCH(ES), {len(MISSING)} MISSING -- fix before submitting'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
