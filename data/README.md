# Synthetic Verification Datasets (`data/`)

- `internal_test_subset.csv`: 300 synthetic rows (154 benign, 146 cancer), 123 locked M4 features + `target`.
- `external_subset.csv`: 150 synthetic rows (85 benign, 65 cancer), 123 locked M4 features + `target`.

Rows were generated from per-class multivariate Gaussian statistics in standardised feature space using Ledoit–Wolf shrinkage covariance (`seed=42`), with `Age` rounded to integer (`18–90`) and `Sex_male` sampled from class-specific proportions (`0/1`). **No real participant rows are included.** These datasets enable executable verification of the locked M4 XGBoost + Platt pipeline (`python analysis/verify_performance.py`).
