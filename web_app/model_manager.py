# -*- coding: utf-8 -*-
"""
Model persistence: save/load locked M4 XGBoost artifacts with out-of-fold Platt recalibration.
"""

import os
import json
import numpy as np
import joblib
from feature_config import FEATURE_NAMES, N_FEATURES, RISK_THRESHOLDS, PLATT_PARAMS


def save_model_artifact(pipeline, calibrator, shap_background, model_name,
                        cv_auc, output_dir='saved_model', training_samples=None,
                        calibration_method='platt_oof', feature_importance=None,
                        platt_intercept=None, platt_slope=None):
    """Save the complete model artifact to disk."""
    os.makedirs(output_dir, exist_ok=True)
    joblib.dump(pipeline, os.path.join(output_dir, 'best_model.joblib'))
    if calibrator is not None:
        joblib.dump(calibrator, os.path.join(output_dir, 'calibrator.joblib'))
    if shap_background is not None:
        np.save(os.path.join(output_dir, 'shap_background.npy'), shap_background)

    a = PLATT_PARAMS['intercept'] if platt_intercept is None else float(platt_intercept)
    b = PLATT_PARAMS['slope'] if platt_slope is None else float(platt_slope)

    metadata = {
        'model_name': model_name,
        'cv_auc': float(cv_auc),
        'feature_names': FEATURE_NAMES,
        'n_features': N_FEATURES,
        'risk_thresholds': RISK_THRESHOLDS,
        'calibration_method': calibration_method,
        'platt_intercept': a,
        'platt_slope': b,
        'training_samples': training_samples,
        'random_seed': 42,
        'feature_importance': feature_importance,
    }
    with open(os.path.join(output_dir, 'model_metadata.json'), 'w', encoding='utf-8') as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    with open(os.path.join(output_dir, 'calibrator.json'), 'w', encoding='utf-8') as f:
        json.dump({'method': calibration_method, 'intercept': a, 'slope': b}, f, indent=2)
    return output_dir


def load_model_artifact(model_dir='saved_model'):
    """Load locked model artifact from disk."""
    if not os.path.isdir(model_dir):
        return None, f"Model directory not found: {model_dir}"

    model_path = os.path.join(model_dir, 'best_model.joblib')
    meta_path = os.path.join(model_dir, 'model_metadata.json')
    for p in (model_path, meta_path):
        if not os.path.exists(p):
            return None, f"Missing file: {p}"

    pipeline = joblib.load(model_path)
    with open(meta_path, 'r', encoding='utf-8') as f:
        metadata = json.load(f)

    # Load optional Platt JSON or legacy sklearn calibrator.joblib
    calibrator = None
    calib_json = os.path.join(model_dir, 'calibrator.json')
    calib_joblib = os.path.join(model_dir, 'calibrator.joblib')
    if os.path.exists(calib_json):
        with open(calib_json, 'r', encoding='utf-8') as f:
            calibrator = json.load(f)
    elif 'platt_intercept' in metadata and 'platt_slope' in metadata:
        calibrator = {
            'method': metadata.get('calibration_method', 'platt_oof'),
            'intercept': float(metadata['platt_intercept']),
            'slope': float(metadata['platt_slope']),
        }
    elif os.path.exists(calib_joblib):
        calibrator = joblib.load(calib_joblib)

    saved_features = metadata.get('feature_names', [])
    if len(saved_features) != N_FEATURES:
        return None, f"Feature count mismatch: saved={len(saved_features)}, expected={N_FEATURES}"
    if saved_features != FEATURE_NAMES:
        return None, "Feature names mismatch between saved model and current config"

    shap_bg_path = os.path.join(model_dir, 'shap_background.npy')
    shap_background = np.load(shap_bg_path) if os.path.exists(shap_bg_path) else None

    return {
        'pipeline': pipeline,
        'calibrator': calibrator,
        'metadata': metadata,
        'shap_background': shap_background,
    }, None
