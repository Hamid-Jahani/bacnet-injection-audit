"""End-to-end reproducible pipeline driver.

Runs every stage in order using the project's venv. Each stage is idempotent
(extraction skips cached parquet; training/eval overwrite their small artifacts),
so re-running is cheap and nothing needs manual orchestration.

    python -m experiments.run_all                # subset/dev (uses cached extracts)
    python -m experiments.run_all --full         # full-capture extraction first
    python -m experiments.run_all --retrain      # force-retrain the autoencoder
    python -m experiments.run_all --full --retrain --jobs 4   # the published run
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from src.config import load_config

FILES = ["Normal-traffic", "Falsifying-in-chiller", "Modifying-in-chiller",
         "CCA-plaintext", "CCA-hash", "CCA-encryption"]

# The published configuration. Stated here rather than left to each script's argparse
# default, so that a later default change cannot silently stop this driver from reproducing
# the manuscript. Seeds come from cfg["seeds"] (ten seeds).
EXPLAIN_NSAMPLES = "400"          # kernel-SHAP budget behind the attribution table
EXPLAIN_WINDOWS = "20"            # explained windows per attack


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
                    help="run only the core pipeline (no audit phases 5c-5e, 6d, 8-16)")
    ap.add_argument("--jobs", type=int, default=1, help="worker processes for phases 10/12/12b/15")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config) if args.config else load_config()
    max_pkts = [] if args.full else ["--max-packets", str(cfg["subset"]["max_packets"])]
    jobs = str(args.jobs)

    for f in FILES:
        run("src.pcap.extract", "--file", f"{f}.pcap", *max_pkts, config=args.config)
        run("src.features.windowize", "--file", f"{f}.pcap", config=args.config)
        run("src.labels.label", "--file", f"{f}.pcap", config=args.config)

    seeds = [str(x) for x in cfg["seeds"]]
    if args.retrain or not (Path(cfg["paths"]["results_dir"]) / "model" / "tcn_ae.pt").exists():
        run("experiments.phase3_train_tcnae", config=args.config)
    run("experiments.phase4_mcusum", config=args.config)
    run("experiments.phase5b_inject_explain",
        "--n-windows", EXPLAIN_WINDOWS, "--nsamples", EXPLAIN_NSAMPLES, config=args.config)
    run("experiments.phase6_baselines", config=args.config)
    run("experiments.phase6b_covert_within", config=args.config)
    run("experiments.phase7_multiseed", "--seeds", *seeds, config=args.config)
    run("experiments.phase17_covert_observability", config=args.config)

    if not args.skip_audit:
        # Audit phases behind the methodological results (each defaults to cfg["seeds"]).
        run("experiments.phase5c_explanation_stats", config=args.config)
        run("experiments.phase5d_integrated_shap_audit", config=args.config)
        run("experiments.phase5e_msweep_report", config=args.config)
        run("experiments.phase6d_covert_within_sweep", config=args.config)
        run("experiments.phase8_doseresponse", config=args.config)                   # retrain per seed
        run("experiments.phase8_doseresponse", "--no-retrain", config=args.config)   # fixed model
        run("experiments.phase9_feature_ablation", config=args.config)
        run("experiments.phase10_protocol_leakage", "--jobs", jobs, config=args.config)
        run("experiments.phase10b_leakage_stats", config=args.config)                # after phase 8
        run("experiments.phase11_equivalence", config=args.config)
        run("experiments.phase12_drift_adaptation", "--jobs", jobs, config=args.config)
        run("experiments.phase12b_feature_factorial", "--jobs", jobs, config=args.config)
        run("experiments.phase13_benign_controls", config=args.config)
        run("experiments.phase14_effect_size", config=args.config)                   # after phase 8
        run("experiments.phase15_shape_location", "--jobs", jobs, config=args.config)
        run("experiments.phase16_signature_fidelity", config=args.config)

    run("experiments.make_survey_stats", config=args.config)     # survey prevalence (coded data in results/)
    run("experiments.make_figures", config=args.config)
    run("experiments.make_audit_figures", config=args.config)
    run("experiments.make_revision_figures", config=args.config)  # fig_leakage, fig_covert_observability
    run("experiments.make_schematics")                            # fig_network (and the other schematics)
    run("experiments.make_tables", config=args.config)           # paper/generated/*.tex from JSON
    run("experiments.verify_paper_numbers", config=args.config)  # generated files current (+ manuscript with --tex)
    print("\n=== pipeline complete; artifacts under data/ and results/ ===")


if __name__ == "__main__":
    main()
