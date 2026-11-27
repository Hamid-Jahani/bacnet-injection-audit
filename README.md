# When injection benchmarks saturate — code and results

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24583631.svg)](https://doi.org/10.5281/zenodo.24583631)

Code, configuration and results for the article *When Injection Benchmarks Saturate:
Diagnosing and Repairing the Evaluation of Explainable BACnet Intrusion Detection*
(International Journal of Critical Infrastructure Protection, under review).

Release v1.0.0, the version the article cites, is archived on Zenodo as
[doi:10.5281/zenodo.24583631](https://doi.org/10.5281/zenodo.24583631); all versions:
[doi:10.5281/zenodo.24583630](https://doi.org/10.5281/zenodo.24583630).

The repository audits how an unsupervised BACnet intrusion detector is evaluated. The
detector itself — windowed features, a TCN autoencoder, a multivariate CUSUM chart on its
reconstruction errors, and SHAP / corr-max attribution — is the instrument; the subject is
the evaluation protocol. `experiments/make_tables.py` writes every number and table the
manuscript prints (`paper/generated/`) from the result files in `results/`.

## Main findings

- **Saturation at the documented attack strength.** PCA and the TCN autoencoder reach
  ROC-AUC 1.000 on both physical attacks (the dense autoencoder 0.998 on falsifying), and
  the detectors at the ceiling are formally equivalent (TOST). The falsifying offset
  displaces a window by a median Mahalanobis distance of about 17, whereas a benign test
  window lies a median of about 5 from the training mean.
- **Strength sweep.** Varying attack strength separates the detectors, but the ordering
  depends on the attack and the seed. PCA is the most sensitive in most seeds; one-class SVM
  ranks falsified windows *below* their originals over most of the range.
- **The public captures do not match their documentation.** The falsifying capture carries
  the *modifying* attack's pump–flow signature, and the modifying capture carries neither.
  The covert timing channel (each 180 s value update moved by ±1 s) is unobservable in
  CCA-plaintext (the chiller's values never change) and confounded with the mere presence of
  updates in CCA-encryption; only CCA-hash shows it cleanly.
- **Leakage below the ceiling.** Split leakage cannot change detectors already at AUC 1.000,
  so a full-strength leakage test shows nothing for them. Below the ceiling (s = 0.1–0.5),
  with the scored windows held fixed, leakage shifts AUCs by between +0.16 and −0.09 (+0.14
  for the TCN autoencoder on modifying at s = 0.2). A seed-level paired t-test with Holm
  correction finds 12 of 45 detector–attack–strength cells significantly inflated and 6
  deflated; one remains significant when the test windows are resampled.
- **Out-of-day false alarms.** A threshold with no held-in false alarm flags every benign
  window recorded on another day. Recalibrating the threshold meets the target rate only by
  suppressing detection; refitting the reference, fine-tuning or retraining the autoencoder
  reach it only when adaptation and evaluation data are interleaved in time.

## Data

S. A. Moosavi, M. Asgari, S. R. Kamel, *Developing a comprehensive BACnet attack dataset:
A step towards improved cybersecurity in building automation systems*, Data in Brief 57
(2024) 111192, <https://doi.org/10.1016/j.dib.2024.111192>. The captures (six pcap files,
4.2 GB) are published on Kaggle as "BACnet network dataset", at the link given in the article
(<https://www.kaggle.com/datasets/78eb45aeaac481853135d90738672111e46fe2a4ce653573e8856fc920f3da68>);
`data_SHA256SUMS.txt` identifies the exact files used here. The Kaggle record
states no licence, so the captures are **not redistributed here**; obtain them from Kaggle
under Kaggle's terms. The values replayed in the captures come from C. Miller's *Large
Building Management System Time-Series Data* (Kaggle, CC BY-SA 3.0).

Unzip so that the six `.pcap` files sit flat in `data/raw/` and check them:

```
cd data/raw && sha256sum -c ../../data_SHA256SUMS.txt      # Linux / macOS / Git Bash
Get-FileHash data/raw/*.pcap -Algorithm SHA256              # PowerShell: compare by eye
```

The archive's simulation notebooks are not used. `data/` is git-ignored.

## Setup

Python 3.12, CPU only (the published run is CPU and deterministic). Wireshark's `tshark`
must be on `PATH` (or in `C:/Program Files/Wireshark` on Windows).

```
uv venv --python 3.12 .venv
uv pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
uv pip install -r requirements.lock --no-deps     # exact versions of the published run
source .venv/bin/activate                          # Windows: .venv\Scripts\activate
python -m pytest tests
```

`requirements.lock` was produced on Windows x86-64 with Python 3.12 (the published run used
the CPU build `torch 2.15.0+cpu`); on macOS install `torch==2.15.0` from PyPI instead.
`requirements.txt` lists the direct dependencies.

Paths are relative to the repository by default. Override with environment variables:
`BACNET_DATA_DIR` (contains `raw/`, `interim/`, `processed/`), `BACNET_RESULTS_DIR`,
`BACNET_DEVICE` (`cpu`), `BACNET_TORCH_THREADS`.

## Reproduce

```
BACNET_TORCH_THREADS=1 python -m experiments.run_all --full --retrain --jobs 4
# PowerShell: $env:BACNET_TORCH_THREADS = "1"; python -m experiments.run_all --full --retrain --jobs 4
```

This extracts the captures, builds features and labels, trains the TCN autoencoder, runs
every phase below, recomputes the survey statistics, renders the figures and writes
`paper/generated/` (all numbers and tables of the article). On a 12-core CPU the run takes a
few hours; phases 6b and 12b are the longest.

Without the dataset you can still regenerate the article's numbers from the committed
results: `python -m experiments.make_tables --check` confirms that `paper/generated/` is
current (the few numbers that need the raw captures are cached in
`results/data_summary.json`). With the manuscript sources,
`python -m experiments.verify_paper_numbers --tex <manuscript dir>` also checks that the
manuscript uses only generated numbers.

**Determinism.** The run is deterministic on CPU: a second run of phases 5c, 5e, 6, 7, 8, 9,
10, 10b, 11 and 14 reproduced every result file identically apart from the `provenance`
block (time stamp, commit), phase 10 with a different number of worker processes. The
published results were produced phase by phase rather than by one `run_all` call: the model
training and phases 6b, 6d, 8, 9 and 12–15 ran with one torch thread
(`BACNET_TORCH_THREADS=1`); phases 4, 16, 17 and the parent process of phases 10 and 10b
ran with the default thread count (6 on the author's machine).

**Provenance.** Result files from phases 4, 6b, 6d, 8–10, 10b and 12–17 and
`results/model/training_history.json` carry a `provenance` block (versions, commit, config
hash, data checksums); per-window scores are saved under `results/scores/`. The commit ids
recorded there are pre-publication ids: `8dc498c` is commit `8518ef7` ("Revision
foundation") and `5161d85` is commit `61d83ff` ("Revision experiments") of this repository.
All results were produced with the phase code and configuration of `61d83ff`; results marked
`8dc498c+dirty` ran from a working copy that already contained it. Before publication the
history was rewritten to remove working notes and two survey-assembly scripts, to strip
process notes from the survey files, and to make two paths in
`results/phase14_effect_size.json` repository-relative; `src/`, the phase computations and
the configuration are unchanged (the release commit changes path handling, the driver and
the table generator's data-summary cache, not the computations).

| Phase | Script | What it measures | Article |
|---|---|---|---|
| 3 | `phase3_train_tcnae` | train the TCN autoencoder; loss curves | Supp. S1 |
| 4 | `phase4_mcusum` | MCUSUM calibration; held-in alarms | Sec. 4–5, 6.5, Supp. S1 |
| 5b–5e | `phase5b_inject_explain`, `phase5c_…`, `phase5d_…`, `phase5e_…` | attribution vs injected ground truth; seed-depth sweep | Sec. 6.6 |
| 6, 7, 11 | `phase6_baselines`, `phase7_multiseed`, `phase11_equivalence` | detection at s = 1, 10 seeds, TOST | Sec. 6.1 |
| 6b, 6d | `phase6b_covert_within`, `phase6d_covert_within_sweep` | covert detection within each capture | Sec. 6.3, Supp. S3 |
| 8 | `phase8_doseresponse` | detection vs attack severity | Sec. 6.2 |
| 9 | `phase9_feature_ablation` | feature-provenance ablation | Sec. 6.2, Supp. S7 |
| 10, 10b | `phase10_protocol_leakage`, `phase10b_leakage_stats` | leakage protocols below the ceiling | Sec. 6.4, Supp. S5 |
| 12, 12b | `phase12_drift_adaptation`, `phase12b_feature_factorial` | out-of-day false alarms and adaptation | Sec. 6.5, Supp. S6 |
| 13, 14 | `phase13_benign_controls`, `phase14_effect_size` | benign controls; attack size in σ and Mahalanobis units | Sec. 6.1–6.2, Supp. S7 |
| 15 | `phase15_shape_location` | shape vs location of the cross-capture shift | Sec. 6.5, Supp. S6 |
| 16 | `phase16_signature_fidelity` | injected vs real attack signatures | Sec. 6.3, Supp. S4 |
| 17 | `phase17_covert_observability` | is the covert channel observable in each capture? | Sec. 6.3, Supp. S3 |
| — | `make_survey_stats` | survey prevalence of the checklist items | Sec. 7, Supp. S8 |
| — | `make_tables`, `make_figures`, `make_audit_figures`, `make_revision_figures`, `make_schematics` | numbers, tables and figures | all |

### Figures of the article

| Figure | File | Made by |
|---|---|---|
| Network and threat model (Sec. 3) | `paper/figures/fig_network.png` | `make_schematics` |
| Instrument under audit (Sec. 4) | `paper/figures/fig_pipeline.png` | static drawing |
| Detection vs attack strength (Sec. 6.2) | `paper/figures/fig_dose_response.png` | `make_audit_figures` |
| Covert-channel observability (Sec. 6.3) | `results/figures/fig_covert_observability.png` | `make_revision_figures` |
| Leakage below the ceiling (Sec. 6.4) | `results/figures/fig_leakage.png` | `make_revision_figures` |
| Training and validation loss (Supp. S1) | `results/figures/phase3_loss.png` | `phase3_train_tcnae` |

The other figures in `paper/figures/` and `results/figures/` are produced by
`make_figures`, `make_audit_figures` and phases 3, 4, 5b and 6, and are not used in the
article.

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
| `paper/` | generated numbers and tables (`generated/`) and figures of the article |
| `tests/` | unit tests |

The first commit (`8eabf8a`, "Baseline") is the code as submitted in August 2026, kept for
comparison: its README and results are superseded by the revision, its configuration uses
the author's local paths, and its README mentions survey tooling that is not released.

## Survey data

`results/survey_verified.json` (checklist verdicts, each with a verbatim quote and locator)
and `results/survey_gt_coding.json` (ground-truth source, attack-strength variation and
headline score, with a second coding pass in `verification`) are the coded record of the
surveyed papers; `results/survey_quote_audit.json` records the check of every quote against
the paper's text, and `make_survey_stats` turns them into `results/survey_stats.json`. The
records are distributed as frozen data; the intermediate screening files are not included.
Quoted passages remain the copyright of their authors and are reproduced for criticism and
review; the MIT licence does not apply to them.

## Licence and citation

The code and the author's own results are under the MIT licence (`LICENSE`). Values copied
from the captures (the `value:*` rows of `results/scores/phase16_signature_fidelity.parquet`
and the measured supply-temperature and pump values in
`results/phase13_benign_controls.json`) come from the Moosavi et al. dataset and, through
it, from C. Miller's BMS data (CC BY-SA 3.0); they are included for verification, with
attribution, and their reuse is subject to those terms. Please cite the article
(`CITATION.cff`).
