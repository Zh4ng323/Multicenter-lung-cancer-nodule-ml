# -*- coding: utf-8 -*-
"""
Automated smoke and reproducibility tests for the v2.0 locked M4 XGBoost release.
Run with: python -m pytest -v tests/
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "analysis"))
sys.path.insert(0, str(REPO / "web_app"))

from config import (  # noqa: E402
    FEATURE_NAMES,
    LOCKED_M4_DIR,
    SUBSET_INTERNAL,
    SUBSET_EXTERNAL,
    LOW_THRESHOLD,
    HIGH_THRESHOLD,
    PLATT_INTERCEPT,
    PLATT_SLOPE,
)
from feature_config import FEATURE_NAMES as WEB_FEATURE_NAMES  # noqa: E402


def test_feature_lists_match():
    assert FEATURE_NAMES == WEB_FEATURE_NAMES
    assert len(FEATURE_NAMES) == 123
    assert FEATURE_NAMES[:2] == ["Age", "Sex_male"]


def test_metadata_and_thresholds_match():
    with open(LOCKED_M4_DIR / "model_metadata.json", encoding="utf-8") as f:
        meta = json.load(f)
    assert meta["feature_names"] == FEATURE_NAMES
    assert meta["n_features"] == 123
    assert meta["risk_thresholds"] == {"low": 0.217, "high": 0.725}
    assert meta["calibration_method"] == "platt_oof"
    assert abs(meta["platt_intercept"] - PLATT_INTERCEPT) < 1e-9
    assert abs(meta["platt_slope"] - PLATT_SLOPE) < 1e-9


@pytest.mark.parametrize("path,n_min", [
    (SUBSET_INTERNAL, 290),
    (SUBSET_EXTERNAL, 140),
])
def test_synthetic_subsets_present_and_shaped(path, n_min):
    assert path.exists(), f"missing {path}"
    df = pd.read_csv(path)
    assert len(df) >= n_min
    assert list(df.columns[:-1]) == FEATURE_NAMES
    assert df.columns[-1] == "target"
    assert set(df["target"].unique()) <= {0, 1}


def test_verify_performance_passes():
    from verify_performance import load_locked_model, score
    from sklearn.metrics import roc_auc_score

    pipeline, meta = load_locked_model()
    df_int = pd.read_csv(SUBSET_INTERNAL)
    assert roc_auc_score(df_int["target"], score(pipeline, df_int, meta)) >= 0.88

    df_ext = pd.read_csv(SUBSET_EXTERNAL)
    assert roc_auc_score(df_ext["target"], score(pipeline, df_ext, meta)) >= 0.90


@pytest.mark.parametrize("fname,level,label", [
    ("sample_low_risk.csv", "low-risk", "Low Risk"),
    ("sample_intermediate_risk.csv", "intermediate-risk", "Intermediate Risk"),
    ("sample_high_risk.csv", "high-risk", "High Risk"),
])
def test_samples_stratify_correctly(fname, level, label):
    from predictor import DiagnosisPredictor

    df = pd.read_csv(REPO / "test_samples" / fname)
    assert list(df.columns) == FEATURE_NAMES
    assert len(df) == 1

    model_dir = str(REPO / "web_app" / "saved_models" / "M4_XGBoost")
    pred = DiagnosisPredictor(model_dir).load()
    preds, risks = pred.predict_batch(df)
    assert preds["Risk_Level"].iloc[0] == level
    assert preds["Risk_Level_Label"].iloc[0] == label
    assert risks[0]["label"] == label


def test_figure8_intermediate_sample_reproduces_manuscript():
    """Verify exact reproduction of the Figure 8 56-year-old synthetic participant (cal prob 0.267)."""
    from predictor import DiagnosisPredictor
    from shap_explainer import explain_single_patient, generate_waterfall_plot

    df = pd.read_csv(REPO / "test_samples" / "sample_intermediate_risk.csv")
    model_dir = str(REPO / "web_app" / "saved_models" / "M4_XGBoost")
    pred = DiagnosisPredictor(model_dir).load()
    out = pred.predict_single(df.iloc[0].to_dict())
    assert abs(out["raw_probability"] - 0.2923) < 1e-3
    assert abs(out["calibrated_probability"] - 0.2670) < 1e-3
    assert out["risk_level"] == "intermediate-risk"

    exp = explain_single_patient(pred.pipeline, df.iloc[0].to_dict(), pred.shap_background)
    assert len(exp["shap_values"]) == 123
    # Verify Tree SHAP log-odds additivity
    from scipy.special import expit
    reconstructed_raw = float(expit(exp["expected_value"] + float(np.sum(exp["shap_values"]))))
    assert abs(reconstructed_raw - out["raw_probability"]) < 1e-5
    fig = generate_waterfall_plot(exp, "Synthetic 56yo")
    assert fig is not None
