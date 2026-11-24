# Explainable Real-Time Anomaly Detection for BACnet Building-Automation Networks

Unsupervised anomaly detection on BACnet/IP HVAC traffic using a **TCN autoencoder**
+ **MCUSUM** control chart for detection, and **SHAP** for explaining which features
drive each detected anomaly. Adapts the audio-domain method of Behrooz, Ilbeigi &
Rashidi (*Computer-Aided Civil & Infrastructure Eng.* 2025) to the BACnet domain and
replaces its corr-max diagnosis with kernel SHAP (Antwarg et al. 2020).

Dataset: Moosavi et al., *Data in Brief* 2024 — BACnet attack dataset (6 pcap, 3.9 GB):
normal + Falsifying / Modifying / Covert-channel (plaintext, SHA3-256, AES-256) attacks.
Published at [kaggle.com/datasets/78eb45aeaac481853135d90738672111e46fe2a4ce653573e8856fc920f3da68](https://www.kaggle.com/datasets/78eb45aeaac481853135d90738672111e46fe2a4ce653573e8856fc920f3da68);
unzip so the six `.pcap` files sit flat in `paths.raw_dir`. The archive's simulation
notebooks are reference material only — nothing in this pipeline reads them.

**What this repository actually argues.** The detector is the vehicle; the contribution is
an audit of how such detectors are evaluated. The short version:

- At full attack strength the injection benchmark is **saturated** — PCA, the dense AE and
  the TCN-AE are formally equivalent (TOST, δ=0.01), so it cannot rank detectors.
- Sweeping attack **severity** repairs that and reverses the conclusion: the TCN-AE is the
  most sensitive detector on the covert channel by 1.9×, which is invisible at s=1.
- Part of the remaining saturation is supplied by **hand-built, attack-aligned features**;
  removing them spreads falsifying from {1.000} to 0.289–0.979.
- **Split leakage does not inflate this benchmark** (<0.05 AUC either way). A paired
  injection design is largely invariant to it; controlling the negatives' provenance is
  what matters.
- **Cross-day drift does not repair.** Recalibration trades a 100% false-alarm rate for a
  5% detection rate.
- A reported **SHAP localisation score moves from 0.00 to 1.00** by changing one
  undocumented seed-depth hyperparameter, with no SHAP value changing.

## Pipeline

```
pcap --tshark--> per-packet + per-value parquet --window--> features + labels
   --> TCN-AE (train on normal) --> reconstruction error
       --> MCUSUM (ARL0-calibrated) --> detect onset      [detection metrics]
       --> SHAP on reconstruction error --> top-K features [explanation metrics]
```

## Layout

| Path | Purpose |
|---|---|
| `configs/default.yaml` | paths, BACnet ports, controller IPs, object->feature maps, Table-3 label ranges, model/MCUSUM/SHAP params |
| `src/pcap/extract.py` | tshark extraction -> packets & values parquet |
| `src/features/` | windowed feature builder (README schema) |
| `src/labels/` | per-window attack labels from Table-3 time ranges |
| `src/models/` | TCN-AE + baselines |
| `src/monitor/mcusum.py` | Mahalanobis MCUSUM + ARL0 threshold |
| `src/explain/` | SHAP + corr-max + attribution evaluation |
| `src/eval/` | detection & explanation metrics, significance tests |
| `experiments/` | phase orchestration scripts |
| `paper/` | LaTeX manuscript (not included in this repository) |

### Audit experiments (the paper's methodological core)

| Script | Question it answers |
|---|---|
| `phase5c_explanation_stats.py` | Exact uncertainty for the explanation table: Jeffreys/Clopper-Pearson intervals, and exact McNemar contrasts (Holm-corrected) from per-window hit indicators — or bounded from the margins alone when those are unavailable |
| `phase5d_integrated_shap_audit.py` | Infers, from published summary metrics only, whether the integrated-SHAP top-K score is confounded with its seed depth `M` |
| `phase5e_msweep_report.py` | Renders the measured integrated-SHAP sensitivity curve over `M` (run `phase5b` with `--top-m-sweep` first) |
| `phase8_doseresponse.py` | De-saturates the benchmark by sweeping attack severity; yields per-detector detection thresholds and a zero-severity negative control |
| `phase9_feature_ablation.py` | Whether saturation depends on hand-built, attack-aligned derived features; retrains the full stack per ablation |
| `phase10_protocol_leakage.py` | How much of a headline number is split leakage vs the detector, isolating scaler scope and sequence containment on identical test windows |
| `phase11_equivalence.py` | TOST equivalence tests, turning "no significant difference" into a positive claim (handles the zero-variance case explicitly) |
| `phase12_drift_adaptation.py` | Whether the cross-day failure can be repaired by threshold recalibration, reference refitting, or an unsupervised rolling baseline |
| `verify_paper_numbers.py` | Re-reads `results/*.json` and asserts every number quoted in the manuscript matches. Run before any submission |
| `make_audit_figures.py` | Figures for the audit results (dose-response curves, seed-depth sweep, ablation, drift operating points) |

## Setup

```powershell
# Wireshark (tshark) must be on PATH for BACnet dissection.
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
```

## Usage (subset-first)

```powershell
$py = ".venv\Scripts\python.exe"
& $py -m src.pcap.extract --file Normal-traffic.pcap --max-packets 300000
& $py -m experiments.phase1_characterize --file Normal-traffic.pcap
```

## Reproduce everything

**`--full` is required, not optional.** The published numbers come from full extraction: the
`subset.max_packets: 1500000` path yields 395 benign windows, whereas the paper's 769-window
benign capture (split 539/116/114, 69 within-block test windows) needs the whole capture.
Extraction is cheap — the benign capture is ~96 s, all six ~40 min.

Omit `--retrain` to reuse the committed `results/model/tcn_ae.pt` behind the published tables;
`--retrain` refits the autoencoder and will not reproduce them bit-for-bit on different hardware.

```powershell
$py = ".venv\Scripts\python.exe"
& $py -m experiments.run_all --full             # extract -> features -> labels -> detect -> explain -> baselines
& $py -m experiments.phase7_multiseed           # 6-seed AUC CIs + significance
& $py -m experiments.make_figures               # all paper figures
# paper: cd paper; latexmk -pdf main.tex
```
Extraction is idempotent (cached parquet) and per-window error vectors are cached, so re-runs are cheap. All computed artifacts (`data/`, `results/`) are committed; only the 3.9 GB raw pcaps are not.

## Results (leakage-free, held-out evaluation)

These are the honest numbers after the leakage-free refactor (an earlier leaky setup reported ~1.0 everywhere — see the paper's discussion).

These are the numbers in the manuscript (`results/*.json`); keep the two in sync when re-running.

- **Detection (held-out injection ROC-AUC, 6 seeds):** the benchmark is **saturated** — PCA, DenseAE and TCN-AE all sit at **1.000 ± 0.000** on both physical attacks, OC-SVM within 0.012, Isolation Forest trailing at 0.94–0.96. Differences fall inside their confidence intervals, so **this benchmark cannot rank detectors** and the deep model earns no measurable advantage.
- **Covert channel** is the one non-saturated case. Measured *within* its own capture (not by cross-capture injection): best-detector mean **0.84** (OC-SVM), ranging 0.23 (PCA, plaintext capture — below chance) to 1.00 (hash capture).
- **Held-out benign false-alarm rate: 0** (0 of 69 test windows). **Cross-day raw-capture detection fails**: the same calibrated chart alarms on 100% of windows, including the covert capture's own 1575 benign windows.
- **Explanation (top-K, held-out injection, n=20/attack):** corr-max and reconstruction-error top-K localize the tampered feature (direct hit 0.95–1.00); total-error SHAP does not (0.00–0.05 on the physical attacks), an exact-McNemar difference at p≈2–4×10⁻⁶. Complementary, not "SHAP > corr-max." Note the *integrated* SHAP row is reported at seed depth M=2 and its top-K score is partly a function of M — see `experiments/phase5d_integrated_shap_audit.py`.
- **Key caveat:** the test block is small (69 windows) and the dataset is a single simulated capture; the headline contribution is the *leakage-free benchmark, the named pitfalls + evaluation checklist, and an honest negative result* (simple baselines match the deep model), not a new state-of-the-art detector.

## Notes

- Object instance numbers are taken from the **capture** (the simulation notebooks contain
  instance-number collisions); maps are verified in `configs/default.yaml`.
- Timing features are **period-relative** (deviation from each stream's own nominal poll
  period) so covert detection keys on the ±1 s modulation, not the 2 s-vs-180 s simulation
  base-period artifact.
