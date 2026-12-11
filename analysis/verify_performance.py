# -*- coding: utf-8 -*-
"""
Verify the locked M4 XGBoost model + out-of-fold Platt recalibration on the
released 123-feature synthetic verification subsets.
"""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    brier_score_loss,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (  # noqa: E402
    FEATURE_NAMES,
    TARGET_COLUMN,
    LOCKED_M4_DIR,
    SUBSET_INTERNAL,
    SUBSET_EXTERNAL,
    LOW_THRESHOLD,
    HIGH_THRESHOLD,
    PLATT_INTERCEPT,
    PLATT_SLOPE,
    PAPER_AUC,
)

INTERNAL_AUC_MIN = 0.88
EXTERNAL_AUC_MIN = 0.90


def load_locked_model():
    paths = {
        "pipeline": LOCKED_M4_DIR / "best_model.joblib",
        "metadata": LOCKED_M4_DIR / "model_metadata.json",
    }
    missing = [p for p in paths.values() if not p.exists()]
    if missing:
        sys.exit("Missing locked-model artifact files:\n  " + "\n  ".join(str(p) for p in missing))
    pipeline = joblib.load(paths["pipeline"])
    with open(paths["metadata"], encoding="utf-8") as f:
        metadata = json.load(f)
    if metadata.get("feature_names") != FEATURE_NAMES:
        sys.exit("Feature-name mismatch between model_metadata.json and feature_config.FEATURE_NAMES.")
    return pipeline, metadata


def calibrate_platt(raw, intercept=PLATT_INTERCEPT, slope=PLATT_SLOPE):
    """Apply frozen out-of-fold logistic (Platt) recalibration equation."""
    lp = logit(np.clip(np.asarray(raw, dtype=float), 1e-6, 1.0 - 1e-6))
    return expit(intercept + slope * lp)


def score(pipeline, df, metadata):
    X = df[FEATURE_NAMES].astype(float)
    raw = pipeline.predict_proba(X)[:, 1]
    a = float(metadata.get("platt_intercept", PLATT_INTERCEPT))
    b = float(metadata.get("platt_slope", PLATT_SLOPE))
    return calibrate_platt(raw, a, b)


def metric_block(y_true, prob):
    pred = (prob >= 0.50).astype(int)
    return {
        "AUC": roc_auc_score(y_true, prob),
        "AP": average_precision_score(y_true, prob),
        "Brier": brier_score_loss(y_true, prob),
        "Accuracy": accuracy_score(y_true, pred),
        "Precision": precision_score(y_true, pred, zero_division=0),
        "Sensitivity": recall_score(y_true, pred, zero_division=0),
        "Specificity": recall_score(1 - y_true, 1 - pred, zero_division=0),
        "F1": f1_score(y_true, pred, zero_division=0),
    }


def strata_lc_proportion(y_true, prob):
    groups = {
        f"Low (<= {LOW_THRESHOLD:.3f})": prob <= LOW_THRESHOLD,
        f"Intermediate ({LOW_THRESHOLD:.3f}–{HIGH_THRESHOLD:.3f})": (prob > LOW_THRESHOLD) & (prob <= HIGH_THRESHOLD),
        f"High (> {HIGH_THRESHOLD:.3f})": prob > HIGH_THRESHOLD,
    }
    out = {}
    for name, mask in groups.items():
        n = int(mask.sum())
        lc = int(((y_true == 1) & mask).sum())
        out[name] = (n, lc, (lc / n) if n else float("nan"))
    return out


def main():
    print("=" * 68)
    print("Locked M4 XGBoost + Platt Recalibration Verification (Synthetic Data)")
    print("=" * 68)

    pipeline, meta = load_locked_model()
    print(
        f"Model: {meta.get('model_name')} | cv_auc={meta.get('cv_auc'):.4f} | "
        f"calibration={meta.get('calibration_method')} | n_features={meta.get('n_features')}"
    )
    print(f"Dual risk boundaries: Low <= {LOW_THRESHOLD:.3f} | High > {HIGH_THRESHOLD:.3f}")

    all_ok = True
    for label, path, auc_min, paper_key in [
        ("Internal-test synthetic subset", SUBSET_INTERNAL, INTERNAL_AUC_MIN, "internal"),
        ("External synthetic subset", SUBSET_EXTERNAL, EXTERNAL_AUC_MIN, "external"),
    ]:
        df = pd.read_csv(path)
        y = df[TARGET_COLUMN].astype(int).values
        prob = score(pipeline, df, meta)
        m = metric_block(y, prob)
        ok = m["AUC"] >= auc_min
        all_ok = all_ok and ok
        print(f"\n[{label}] (n={len(df)}) -> {'PASS' if ok else 'FAIL'} (paper full-cohort AUC={PAPER_AUC[paper_key]:.3f})")
        print(
            f"  AUC={m['AUC']:.4f} | AP={m['AP']:.4f} | Brier={m['Brier']:.4f} | "
            f"Acc={m['Accuracy']:.4f} | Sens={m['Sensitivity']:.4f} | Spec={m['Specificity']:.4f}"
        )
        for sname, (n, lc, rate) in strata_lc_proportion(y, prob).items():
            print(f"  {sname:32s}: {lc:3d}/{n:<3d} ({rate*100:5.1f}%)")

    if not all_ok:
        sys.exit("Verification FAILED: synthetic AUC below expected threshold.")
    print("\nALL VERIFICATION CHECKS PASSED.")


if __name__ == "__main__":
    main()
