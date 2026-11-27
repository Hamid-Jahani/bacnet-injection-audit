"""Check that the manuscript cannot disagree with the results.

Every number the manuscript prints comes from paper/generated/ (written by
experiments/make_tables.py from results/*.json). This script fails when:

  1. a generated file is missing or differs from what the current results produce
     (results changed, tables not regenerated);
  2. the manuscript uses a generated-style macro that numbers.tex does not define;
  3. a table body is typed by hand: a tabular row in the manuscript sources contains a
     decimal number instead of an \\inputrows{generated/...} line;
  4. a phrase withdrawn in the revision reappears (e.g. "stable ordering").

Run: python -m experiments.verify_paper_numbers [--tex DIR]
     (DIR = the folder with the manuscript sources; default paper/)
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

BANNED = [r"stable (detector )?order", r"consistently the least", r"routinely",
          r"operational drift", r"drown", r"cheap fix", r"independent confirmation",
          r"tracks training", r"reasonable request", r"\b0\.065\b", r"1\.9\s*\$?\\times",
          r"Wilson", r"fifteen"]
SKIP_FILES = {"body_v1.tex", "calibrate_dc.tex", "ijcip_dc_diff.tex", "_test.tex"}
GENERATED_LIKE = re.compile(
    r"\\((?:sat|thr|Dthr|eff|benign|leak|obs|cw|trHash|ctl|abl|sh(?=[A-Z])|sl(?=[A-Z])|sig(?=[A-Z])|attr|survey|"
    r"p(?:One|Two|Three|Four|Five)|n[A-Z]|cap[A-Z]|train[A-Z]|val[A-Z]|kendall|mostSens|"
    r"ocsvmFal|dose)[A-Za-z]*)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tex", default="paper")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    tex = Path(args.tex)
    gen = tex / "generated"
    fails: list[str] = []

    # 1. generated files current
    cmd = [sys.executable, "-m", "experiments.make_tables", "--out", str(gen), "--check"]
    if args.config:
        cmd += ["--config", args.config]
    if subprocess.run(cmd).returncode != 0:
        fails.append("generated files are stale: run experiments.make_tables")

    # 2. every generated-style macro used is defined
    nums_p = gen / "numbers.tex"
    nums = nums_p.read_text(encoding="utf-8") if nums_p.exists() else ""
    defined = set(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", nums))
    sources = [p for p in tex.glob("*.tex") if p.name not in SKIP_FILES]
    sources += sorted((tex / "letters").glob("response_*.tex"))
    helpers = sorted((tex / "letters").glob("*.tex"))      # length_stats.tex, comments_*.tex
    texdefs: set[str] = set()
    for p in sources + helpers:
        texdefs |= set(re.findall(r"\\(?:new|renew|provide)command\{?\\([A-Za-z]+)",
                                  p.read_text(encoding="utf-8")))
    known = defined | texdefs
    for p in sources:
        for m in GENERATED_LIKE.finditer(p.read_text(encoding="utf-8")):
            if m.group(1) not in known:
                fails.append(f"{p.name}: undefined macro \\{m.group(1)}")

    # 3. no hand-typed numbers in table rows of the manuscript
    for p in sources:
        if p.parent.name == "letters":
            continue
        inside = False
        for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if re.search(r"\\begin\{(tabular|longtable)", line):
                inside = True
            elif re.search(r"\\end\{(tabular|longtable)", line):
                inside = False
            elif inside and line.rstrip().endswith("\\\\") and re.search(r"(?<![\\\w{.$])\d+\.\d+", line):
                fails.append(f"{p.name}:{i}: hand-typed number in a table row")

    # 4. withdrawn phrases (the reply letters quote them, so they are not checked)
    for p in sources:
        if p.parent.name == "letters":
            continue
        text = re.sub(r"(?m)(?<!\\)%.*$", "", p.read_text(encoding="utf-8"))
        for pat in BANNED:
            for m in re.finditer(pat, text, flags=re.I):
                fails.append(f"{p.name}: withdrawn phrase {m.group(0)!r}")

    if fails:
        print("\n".join(sorted(set(fails))))
        print(f"\nFAILED ({len(set(fails))} problems)")
        raise SystemExit(1)
    if not sources:
        print(f"OK: {len(defined)} generated macros in {gen} are current. No manuscript sources "
              f"under {tex}: checks 2-4 need them (pass --tex <manuscript dir>)")
        return
    print(f"OK: {len(defined)} generated macros, {len(sources)} source files, all checks pass")


if __name__ == "__main__":
    main()
