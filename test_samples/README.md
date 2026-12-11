# Single-Row Synthetic Test Samples (`test_samples/`)

Three 123-feature single-row synthetic CSVs (no `target` column; exact locked M4 feature order) for testing CSV upload in `web_app/`:

- `sample_low_risk.csv`: Synthetic low-risk profile (Platt-calibrated probability `≈ 0.055`, `≤ 0.217` → **Low Risk**).
- `sample_intermediate_risk.csv`: Exact 56-year-old synthetic participant shown in **Figure 8** (raw probability `0.292`, Platt-calibrated probability `0.267`, `0.217–0.725` → **Intermediate Risk**).
- `sample_high_risk.csv`: Synthetic high-risk profile (Platt-calibrated probability `≈ 0.906`, `> 0.725` → **High Risk**).
