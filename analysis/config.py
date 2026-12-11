# -*- coding: utf-8 -*-
"""
Central configuration for M4 XGBoost reproducibility verification.
Feature names, Platt recalibration parameters, and dual risk thresholds are
imported from web_app/feature_config.py (single source of truth).
"""

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
MODELS_DIR = REPO_ROOT / "models"
WEBAPP_DIR = REPO_ROOT / "web_app"
RESULTS_DIR = REPO_ROOT / "results"

# Locked M4 XGBoost model artifact (shipped with the repo)
LOCKED_M4_DIR = MODELS_DIR / "locked_m4_xgboost"

# Released 123-feature synthetic verification subsets (ZERO real participant rows)
SUBSET_INTERNAL = DATA_DIR / "internal_test_subset.csv"
SUBSET_EXTERNAL = DATA_DIR / "external_subset.csv"

if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))

from feature_config import (  # noqa: E402
    FEATURE_NAMES,
    TARGET_COLUMN,
    RANDOM_SEED,
    RISK_THRESHOLDS,
    PLATT_PARAMS,
    N_FEATURES,
)

N_FOLDS = 10
TEST_SIZE = 0.2
N_BOOTSTRAP = 2000

LOW_THRESHOLD = float(RISK_THRESHOLDS["low"])    # 0.217
HIGH_THRESHOLD = float(RISK_THRESHOLDS["high"])  # 0.725
PLATT_INTERCEPT = float(PLATT_PARAMS["intercept"])
PLATT_SLOPE = float(PLATT_PARAMS["slope"])

# Published full-cohort M4 performance (eClinicalMedicine manuscript Tables 2-3)
PAPER_AUC = {
    "cv_mean": 0.965,
    "internal": 0.950,
    "internal_ci": (0.929, 0.972),
    "external": 0.965,
    "external_ci": (0.954, 0.976),
}
