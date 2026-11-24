# When injection benchmarks saturate — code and results

Code, configuration and results for the article *When Injection Benchmarks Saturate:
Diagnosing and Repairing the Evaluation of Explainable BACnet Intrusion Detection*
(International Journal of Critical Infrastructure Protection, under review).

The repository audits how an unsupervised BACnet intrusion detector is evaluated. The
detector itself — windowed features, a TCN autoencoder, a multivariate CUSUM chart on its
reconstruction errors, and SHAP / corr-max attribution — is the instrument; the subject is
the evaluation protocol. Every number, table and figure in the article is regenerated from
the raw captures by one command, and `experiments/make_tables.py` writes the numbers the
manuscript prints.

## Main findings

- **Saturation at the documented attack strength.** PCA and both autoencoders reach ROC-AUC
  1.000 on the falsifying and modifying attacks and are formally equivalent (TOST). The
  falsifying offset displaces a window by a Mahalanobis distance of about 17, against about
  5 for benign variation.
- **Strength sweep.** Varying attack strength separates the detectors, but the ordering
  depends on the attack and the seed. PCA is the most sensitive in most seeds; one-class SVM
  ranks falsified windows *below* their originals over most of the range.
- **The public captures do not match their documentation.** The falsifying capture carries
  the *modifying* attack's pump–flow signature, and the modifying capture carries neither.
  The covert timing channel (each 180 s value update moved by ±1 s) is unobservable in
  CCA-plaintext (the chiller's values never change) and confounded with the mere presence of
  updates in CCA-encryption; only CCA-hash contains it.
- **Leakage below the ceiling.** Split leakage changes nothing at full strength but shifts
  detection scores below it (up to about +0.14 AUC for the TCN autoencoder with the scored
  windows held fixed).
- **Out-of-day false alarms.** A threshold with no held-in false alarm flags all benign
  windows recorded on other days; threshold, reference and model adaptation (including
  fine-tuning and retraining the autoencoder) reach the target rate only when adaptation and
  evaluation data are interleaved in time.

## Data

Moosavi et al., *Data in Brief* 57 (2024) — BACnet attack dataset, six pcap files
(3.9 GB), published on Kaggle
(<https://www.kaggle.com/datasets/78eb45aeaac481853135d90738672111e46fe2a4ce653573e8856fc920f3da68>).
The data are not redistributed here. Unzip so that the six `.pcap` files sit flat in
`data/raw/` and check them against `data_SHA256SUMS.txt`. The archive's simulation notebooks
are not used.

## Setup

Python 3.12, CPU only (the published run is CPU and deterministic). Wireshark's `tshark`
and `editcap` must be on `PATH` (or in `C:/Program Files/Wireshark` on Windows).

```
uv venv --python 3.12 .venv
uv pip install -r requirements.lock       # exact versions of the published run
pytest tests
```

Paths are relative to the repository by default. Override with environment variables:
`BACNET_DATA_DIR` (contains `raw/`, `interim/`, `processed/`), `BACNET_RESULTS_DIR`,
`BACNET_DEVICE` (`cpu`), `BACNET_TORCH_THREADS` (the published run used 1).

## Reproduce

```
python -m experiments.run_all --full --retrain --jobs 4
```

This extracts the captures, builds features and labels, trains the TCN autoencoder, runs
every phase below, renders the figures and writes `paper/generated/` (all numbers and
tables of the article). On a 12-core CPU the run takes a few hours; phases 6b and 12b are the
longest. Every result file carries a `provenance` block (versions, git commit, config hash,
data checksums), and per-window scores are saved under `results/scores/`. The run is
deterministic on CPU: a second complete run of phases 5c, 5e, 6, 7, 8, 9, 10, 10b, 11 and
14 reproduced every result file bit for bit (phase 10 with a different number of worker
processes).

| Phase | Script | What it measures | Article |
|---|---|---|---|
| 3 | `phase3_train_tcnae` | train the TCN autoencoder; loss curves | Supp. S1 |
| 4 | `phase4_mcusum` | MCUSUM calibration; held-in and raw-capture alarms | Sec. 4, 6.6 |
| 5b–5e | `phase5b_inject_explain`, `phase5c_…`, `phase5d_…`, `phase5e_…` | attribution vs injected ground truth; seed-depth sweep | Sec. 6.7 |
| 6, 7, 11 | `phase6_baselines`, `phase7_multiseed`, `phase11_equivalence` | detection at s = 1, 10 seeds, TOST | Sec. 6.1 |
| 6b, 6d | `phase6b_covert_within`, `phase6d_covert_within_sweep` | covert detection within each capture | Sec. 6.3 |
| 8 | `phase8_doseresponse` | detection vs attack severity | Sec. 6.2 |
| 9 | `phase9_feature_ablation` | feature-provenance ablation | Sec. 6.2, Supp. S7 |
| 10, 10b | `phase10_protocol_leakage`, `phase10b_leakage_stats` | leakage protocols below the ceiling | Sec. 6.5, Supp. S5 |
| 12, 12b | `phase12_drift_adaptation`, `phase12b_feature_factorial` | out-of-day false alarms and adaptation | Sec. 6.6, Supp. S6 |
| 13, 14 | `phase13_benign_controls`, `phase14_effect_size` | benign controls; attack size in σ and Mahalanobis units | Sec. 6.1–6.2 |
| 15 | `phase15_shape_location` | shape vs location of the cross-capture shift | Sec. 6.6, Supp. S6 |
| 16 | `phase16_signature_fidelity` | injected vs real attack signatures | Sec. 6.3, Supp. S4 |
| 17 | `phase17_covert_observability` | is the covert channel observable in each capture? | Sec. 6.3, Supp. S3 |
| — | `make_survey_stats` | survey prevalence of the checklist items | Sec. 7, Supp. S8 |
| — | `make_tables`, `make_figures`, `make_audit_figures`, `make_revision_figures` | numbers, tables and figures | all |

## Layout

| Path | Contents |
|---|---|
| `configs/default.yaml` | network identities, object maps, attack time ranges, model and chart settings, seeds |
| `src/pcap/` | `tshark` extraction to per-packet and per-value parquet |
| `src/features/` | windowed features (`windowize.py`), feature groups (`groups.py`) |
| `src/labels/` | window labels from the dataset's documented time ranges |
| `src/attacks/inject.py` | documented attack transformations with a severity parameter |
| `src/models/` | TCN autoencoder, training, baselines, dataset assembly |
| `src/monitor/mcusum.py` | Crosier MCUSUM and threshold calibration |
| `src/explain/` | SHAP, corr-max and attribution scoring |
| `src/eval/` | held-out evaluation, statistics, effect sizes, two-sample tests, score logs |
| `experiments/` | one script per phase (table above) |
| `results/` | result JSON, per-window scores, model, figures, survey coding |
| `tests/` | unit tests |

## Survey data

`results/survey_verified.json` (checklist verdicts with verbatim quotes) and
`results/survey_gt_coding.json` (ground-truth source, attack-strength variation and headline
score, independently verified) hold the coding of the surveyed papers; no third-party text
beyond short quotes is included.

## Licence and citation

MIT licence (`LICENSE`). Please cite the article (`CITATION.cff`).
