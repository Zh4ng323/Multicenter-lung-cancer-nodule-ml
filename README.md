# Digital Tongue, Facial, and Radial Pulse Phenotypes for Lung Cancer vs Benign Pulmonary Nodules

This repository provides the locked **M4 XGBoost** model artifact, out-of-fold Platt recalibration parameters, synthetic verification datasets, reproducibility test suite, and interactive Gradio web application associated with the manuscript:

> **Digital tongue, facial, and radial pulse phenotypes to distinguish lung cancer from benign pulmonary nodules: a retrospective multicentre machine learning study**

## Study Overview (Locked v2.0 Release)

Across four Shanghai hospitals (Sept 1, 2018 to June 30, 2026), we analysed **2423 adults** with complete multimodal profiles (1580 development [1264 training, 316 internal test]; 843 independent external validation). Five nested strategies—from demographics alone (`M0`) and single-modality additions (`M1` tongue, `M2` face, `M3` radial pulse) to full three-modality fusion (`M4`: **123 inputs** = Age, Sex_male, 28 tongue, 83 face, 10 radial pulse)—were benchmarked using a locked **XGBoost** pipeline with **10-fold out-of-fold logistic (Platt) probability recalibration** (`recalibrated log-odds = −0.3836 + 0.7083 × raw log-odds`) and training-derived dual risk boundaries.

| Cohort | M4 ROC AUC (95% CI) | M0 (Age + Sex) AUC | ΔAUC (M4 − M0) | Calibration Slope |
|---|---|---|---|---|
| Training 10-fold CV (`n=1264`) | 0.965 | 0.877 | — | — |
| Internal test (`n=316`) | 0.950 (0.929–0.972) | 0.832 (0.786–0.877) | +0.119 (*p*<0.0001) | 0.878 |
| External validation (`n=843`) | **0.965 (0.954–0.976)** | 0.907 (0.887–0.928) | **+0.058 (*p*<0.0001)** | **1.039** |

- **Locked dual risk boundaries** (training OOF 95% sensitivity / 95% specificity targets on Platt-calibrated probabilities):
  - **Low Risk**: `≤ 0.217` (external cancer prevalence `5.8%`)
  - **Intermediate Risk**: `> 0.217 to ≤ 0.725` (external cancer prevalence `70.2%`)
  - **High Risk**: `> 0.725` (external cancer prevalence `93.4%`; **16.20-fold** high-to-low ratio)
- **Demographic-control verification**: Exact 1:1 age-and-sex matching (`n=182` external, AUC `0.786`), full-overlap Janes–Pepe covariate-adjusted AUC (`n=390` external, AAUC `0.877`), and a 121-input phenotype-only sensitivity model excluding age and sex (external AUC `0.943`, Tree SHAP Spearman ρ = `0.761`).

## Quick Start & Automated Verification

```bash
conda env create -f environment.yml && conda activate lungcancer-ml
python analysis/verify_performance.py
python -m pytest -v tests/
```

The verification script loads the locked **M4 XGBoost** artifact (`models/locked_m4_xgboost/`) and scores the released 123-feature synthetic subsets (`data/internal_test_subset.csv` and `data/external_subset.csv`), confirming executable model loading, Platt recalibration, dual-threshold stratification, and exact Tree SHAP additivity (including exact reproduction of the Figure 8 56-year-old synthetic example: raw probability `0.292`, calibrated probability `0.267`, `Intermediate Risk`).

## Interactive Web Application (`web_app/`)

`web_app/` contains the Gradio research prototype supporting CSV upload, structured manual entry (Demographics, Tongue, Face, Radial Pulse), Platt-calibrated risk-tier display (`Low` / `Intermediate` / `High Risk`), and real-time Tree SHAP waterfall and feature-importance visualisations.

`test_samples/` provides three 123-feature single-row synthetic CSVs (`sample_low_risk.csv`, `sample_intermediate_risk.csv`, `sample_high_risk.csv`) for direct upload testing.

To launch locally with Docker:

```bash
cd web_app && docker compose up -d --build
```

> **Research Prototype Disclaimer**: The web application is a research prototype for methodological demonstration and has not been clinically evaluated or cleared as a medical device. A low predicted score must never be used alone to exclude malignancy or replace guideline-concordant chest CT surveillance.

## Repository Structure

```text
analysis/      verification and configuration scripts
data/          123-feature synthetic verification subsets (CC BY 4.0; ZERO real participant rows)
models/        locked_m4_xgboost/ artifact (XGBoost pipeline + Platt JSON + metadata)
web_app/       Gradio v2.0 multimodal risk-stratification prototype + Docker deployment
test_samples/  3 synthetic single-row CSVs (Low / Intermediate [Fig 8] / High Risk)
tests/         pytest verification suite (model, Platt calibration, risk tiers, Tree SHAP)
docs/          provenance and reproducibility documentation
```

## Data Privacy & Licensing

- **Code and locked model artifacts**: MIT License (`LICENSE`).
- **Synthetic verification datasets (`data/`)**: CC BY 4.0 (`data/LICENSE-data.txt`). No real participant rows or raw images are included in this repository.
- **De-identified real participant-level tabular datasets**: Available to qualified academic researchers for 5 years following publication upon reasonable request to the corresponding author (Prof Jiatuo Xu, `xjt@fudan.edu.cn`), subject to institutional ethics approval and a signed data-use agreement. Raw facial and intraoral images are not publicly shared due to participant privacy and biometric identifiability restrictions.
