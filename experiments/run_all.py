"""End-to-end reproducible pipeline driver.

Runs every stage in order using the project's venv. Each stage is idempotent
(extraction skips cached parquet; training/eval overwrite their small artifacts),
so re-running is cheap and nothing needs manual orchestration.

    python -m experiments.run_all                # subset/dev (uses cached extracts)
    python -m experiments.run_all --full         # full-capture extraction first
    python -m experiments.run_all --retrain      # force-retrain the autoencoder
"""
from __future__ import annotations

import argparse
import subprocess
import sys

from src.config import load_config

FILES = ["Normal-traffic", "Falsifying-in-chiller", "Modifying-in-chiller",
         "CCA-plaintext", "CCA-hash", "CCA-encryption"]

# The published configuration. These are stated here rather than relying on each script's
# argparse default, so that a later default change cannot silently stop this driver from
# reproducing the manuscript's tables.
SEEDS = ["42", "1", "2", "3", "4", "5"]
EXPLAIN_NSAMPLES = "400"          # the budget behind Table tab:explain
EXPLAIN_WINDOWS = "20"            # windows per attack behind Table tab:explain
HITS_PUBLISHED = "results/phase5_hits_ns400.json"
MSWEEP_PUBLISHED = "results/phase5_msweep_ns400.json"


def run(mod: str, *cargs: str, config: str | None = None) -> None:
    # every stage accepts --config; forwarding it is what makes an alternate
    # config actually take effect rather than being silently ignored
    cmd = [sys.executable, "-m", mod, *cargs]
    if config:
        cmd += ["--config", config]
    print(f"\n$ {' '.join(cmd)}")
    subprocess.run(cmd, check=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="extract full captures (else subset)")
    ap.add_argument("--retrain", action="store_true", help="force retrain the TCN-AE")
    ap.add_argument("--skip-audit", action="store_true",
                    help="skip the audit phases (5c-5e, 8-12) and run only the core pipeline")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config) if args.config else load_config()
    max_pkts = [] if args.full else ["--max-packets", str(cfg["subset"]["max_packets"])]

    for f in FILES:
        run("src.pcap.extract", "--file", f"{f}.pcap", *max_pkts, config=args.config)
        run("src.features.windowize", "--file", f"{f}.pcap", config=args.config)
        run("src.labels.label", "--file", f"{f}.pcap", config=args.config)

    if args.retrain:
        run("experiments.phase3_train_tcnae", config=args.config)
    run("experiments.phase4_mcusum", config=args.config)
    run("experiments.phase5b_inject_explain",
        "--n-windows", EXPLAIN_WINDOWS, "--nsamples", EXPLAIN_NSAMPLES, config=args.config)
    run("experiments.phase6_baselines", config=args.config)
    run("experiments.phase6b_covert_within", config=args.config)
    run("experiments.phase7_multiseed", config=args.config)

    if not args.skip_audit:
        # The audit phases behind the paper's methodological sections. phase5c/5d/5e are
        # post-hoc analyses of phase5b's output and cost nothing; 8-12 re-score detectors.
        # Parameters are stated EXPLICITLY rather than left to each script's default: the
        # published tables were produced at these settings, and a default that drifts away
        # from them would make this driver silently fail to reproduce the paper.
        run("experiments.phase5c_explanation_stats", "--hits", HITS_PUBLISHED, config=args.config)
        run("experiments.phase5d_integrated_shap_audit", config=args.config)
        run("experiments.phase5e_msweep_report", "--results", MSWEEP_PUBLISHED, config=args.config)
        run("experiments.phase8_doseresponse", "--seeds", *SEEDS, config=args.config)
        run("experiments.phase9_feature_ablation", "--seeds", *SEEDS, config=args.config)
        run("experiments.phase10_protocol_leakage", "--seeds", *SEEDS, config=args.config)
        run("experiments.phase11_equivalence", config=args.config)
        run("experiments.phase12_drift_adaptation", config=args.config)

    run("experiments.make_figures", config=args.config)
    run("experiments.make_audit_figures", config=args.config)
    run("experiments.verify_paper_numbers", config=args.config)   # fails loudly if the paper and results disagree
    print("\n=== pipeline complete; artifacts under data/ and results/ ===")


if __name__ == "__main__":
    main()
