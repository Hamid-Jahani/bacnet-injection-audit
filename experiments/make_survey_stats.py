"""Survey statistics for the pitfall-prevalence section (R2.1, R2.3).

Inputs (results/):
  survey_verified.json     52 scored papers of a 57-paper purposive frame, each with the
                           ten checklist items C1-C10 coded pass / fail / unclear / n/a and a
                           verbatim supporting quote (quotes audited against the full texts).
  survey_gt_coding.json    second coding pass (independently verified): domain, how attack
                           ground truth was obtained, whether attack strength was varied, the
                           headline metric and whether it is near the ceiling (>= 0.99).

Output: results/survey_stats.json with counts and Jeffreys 95% intervals, for all scored
papers, the BAS subset and the peer-reviewed subset. A paper counts as peer-reviewed when a
peer-reviewed version (journal, proceedings, or accepted) exists, whichever copy was read.

Run: python -m experiments.make_survey_stats
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from src.config import load_config
from src.eval.stats import jeffreys_ci

CHECKS = [f"C{i}" for i in range(1, 11)]


def is_preprint(venue: str) -> bool:
    """Preprint = no peer-reviewed version located (the coder's venue record says so). A
    paper read as an arXiv copy of a journal/proceedings/accepted paper is peer-reviewed."""
    v = venue.lower()
    return "not peer" in v or "no peer-reviewed venue" in v


def rate(k: int, n: int) -> dict:
    if n == 0:
        return {"k": 0, "n": 0, "rate": None, "jeffreys95": None}
    lo, hi = jeffreys_ci(k, n)
    return {"k": int(k), "n": int(n), "rate": round(k / n, 4), "jeffreys95": [round(lo, 4), round(hi, 4)]}


def check_stats(papers: list[dict]) -> dict:
    out = {}
    for c in CHECKS:
        v = Counter((p["items"].get(c) or {}).get("verdict") for p in papers)
        applicable = v["pass"] + v["fail"]
        out[c] = {"pass": v["pass"], "fail": v["fail"], "unclear": v["unclear"], "na": v["n/a"],
                  "fail_among_decided": rate(v["fail"], applicable),
                  "pass_among_coded": rate(v["pass"], v["pass"] + v["fail"] + v["unclear"]),
                  "fail_papers": sorted(p["i"] for p in papers
                                        if (p["items"].get(c) or {}).get("verdict") == "fail")}
    return out


def gt_stats(codes: list[dict]) -> dict:
    n = len(codes)
    src = Counter(c.get("ground_truth_source") for c in codes)
    inj = sum(1 for c in codes if c.get("ground_truth_source") in ("injected_or_synthetic", "mixed"))
    pure = src.get("injected_or_synthetic", 0)
    varied = sum(1 for c in codes if c.get("attack_strength_varied") == "yes")
    strength_applicable = sum(1 for c in codes if c.get("attack_strength_varied") in ("yes", "no"))
    near = sum(1 for c in codes if c.get("near_ceiling") is True)
    with_metric = sum(1 for c in codes if c.get("headline_value") is not None)
    return {"n": n, "ground_truth_source": dict(src),
            "injection_any": rate(inj, n), "injection_only": rate(pure, n),
            "recorded_captures": rate(src.get("recorded_attack_captures", 0), n),
            "simulated_testbed": rate(src.get("simulated_testbed_attacks", 0), n),
            "attack_strength_varied": rate(varied, strength_applicable),
            "near_ceiling_headline": rate(near, with_metric),
            "near_ceiling_and_single_strength": rate(
                sum(1 for c in codes if c.get("near_ceiling") is True
                    and c.get("attack_strength_varied") == "no"), with_metric)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config) if args.config else load_config()
    res = Path(cfg["paths"]["results_dir"])
    sv = json.loads((res / "survey_verified.json").read_text(encoding="utf-8"))
    gt = json.loads((res / "survey_gt_coding.json").read_text(encoding="utf-8"))
    codes = {int(r["i"]): r for r in gt["records"]}

    scored = [p for p in sv["papers"] if p["access_status"] in ("full_text", "partial")]
    for p in scored:
        p["preprint"] = is_preprint(p["venue"])
        p["domain"] = (codes.get(p["i"]) or {}).get("domain")
    bas = [p for p in scored if p["domain"] == "BAS"]
    peer = [p for p in scored if not p["preprint"]]
    coded = [codes[p["i"]] for p in scored if p["i"] in codes]
    out = {
        "frame_n": len(sv["papers"]), "scored_n": len(scored), "bas_n": len(bas),
        "peer_reviewed_n": len(peer), "preprint_n": len(scored) - len(peer),
        "gt_coded_n": len(coded), "gt_missing": sorted(p["i"] for p in scored if p["i"] not in codes),
        "frame": ("purposive: papers on unsupervised or ML-based intrusion/anomaly detection for BAS, "
                  "ICS and CPS time series that report a detection metric, plus evaluation-methodology "
                  "papers they cite; not a systematic review"),
        "checks": {"all": check_stats(scored), "bas": check_stats(bas), "peer_reviewed": check_stats(peer)},
        "ground_truth": {"all": gt_stats(coded),
                         "bas": gt_stats([codes[p["i"]] for p in bas if p["i"] in codes]),
                         "peer_reviewed": gt_stats([codes[p["i"]] for p in peer if p["i"] in codes])},
        "moosavi_dataset_users": sorted(i for i, c in codes.items()
                                        if "oosavi" in json.dumps(c.get("datasets", ""))),
    }
    dst = res / "survey_stats.json"
    dst.write_text(json.dumps(out, indent=2), encoding="utf-8")
    g = out["ground_truth"]["all"]
    print(f"scored {out['scored_n']} (BAS {out['bas_n']}, peer-reviewed {out['peer_reviewed_n']}); "
          f"GT coded {out['gt_coded_n']}, missing {out['gt_missing']}")
    print(f"GT sources {g['ground_truth_source']}; strength varied {g['attack_strength_varied']}; "
          f"near ceiling {g['near_ceiling_headline']}")
    for c in CHECKS:
        a = out["checks"]["all"][c]
        print(f"  {c}: pass {a['pass']:2d} fail {a['fail']:2d} unclear {a['unclear']:2d} n/a {a['na']:2d}")
    print(f"wrote {dst}")


if __name__ == "__main__":
    main()
