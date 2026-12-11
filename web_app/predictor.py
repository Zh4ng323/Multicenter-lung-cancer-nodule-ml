# -*- coding: utf-8 -*-
"""
Inference engine: load locked M4 XGBoost model and perform predictions with
out-of-fold Platt logistic recalibration and dual-threshold risk stratification.
"""

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from feature_config import FEATURE_NAMES, PLATT_PARAMS, RISK_THRESHOLDS
from model_manager import load_model_artifact
from risk_stratifier import assign_risk_level, assign_risk_levels_batch


class DiagnosisPredictor:
    """Loads a saved model artifact and provides single/batch prediction."""

    def __init__(self, model_dir='saved_model'):
        self.model_dir = model_dir
        self.pipeline = None
        self.calibrator = None
        self.metadata = None
        self.shap_background = None
        self._loaded = False

    def load(self):
        """Load model artifact from disk."""
        artifact, err = load_model_artifact(self.model_dir)
        if err:
            raise RuntimeError(err)
        self.pipeline = artifact['pipeline']
        self.calibrator = artifact['calibrator']
        self.metadata = artifact['metadata']
        self.shap_background = artifact['shap_background']
        self._loaded = True
        return self

    @property
    def is_loaded(self):
        return self._loaded

    def _thresholds(self):
        if self.metadata and 'risk_thresholds' in self.metadata:
            return self.metadata['risk_thresholds']
        return RISK_THRESHOLDS

    def _calibrate(self, raw_probs):
        """Apply frozen out-of-fold Platt logistic recalibration (or sklearn calibrator)."""
        raw = np.asarray(raw_probs, dtype=float).ravel()
        if isinstance(self.calibrator, dict) and 'intercept' in self.calibrator and 'slope' in self.calibrator:
            a = float(self.calibrator['intercept'])
            b = float(self.calibrator['slope'])
            lp = logit(np.clip(raw, 1e-6, 1.0 - 1e-6))
            return expit(a + b * lp)
        if self.calibrator is not None and hasattr(self.calibrator, 'transform'):
            cal = self.calibrator.transform(raw.reshape(-1, 1)).ravel()
            return np.clip(cal, 0.001, 0.999)
        a = float(PLATT_PARAMS['intercept'])
        b = float(PLATT_PARAMS['slope'])
        return expit(a + b * logit(np.clip(raw, 1e-6, 1.0 - 1e-6)))

    def _prepare_features(self, df):
        """Normalise Sex encoding, reorder 123 columns to exact training order, coerce float."""
        df = df.copy()
        if 'Sex_male' not in df.columns and 'Sex_1F2M' in df.columns:
            raw_sex = pd.to_numeric(df['Sex_1F2M'], errors='coerce')
            df['Sex_male'] = raw_sex - 1.0
        missing = [f for f in FEATURE_NAMES if f not in df.columns]
        if missing:
            for f in missing:
                df[f] = np.nan
        df = df[FEATURE_NAMES]
        try:
            df = df.astype(float)
        except (TypeError, ValueError) as e:
            print(f"Warning: could not coerce all features to float: {e}")
        return df

    def predict_single(self, feature_dict):
        """Predict for a single patient. feature_dict: {feature_name: value}."""
        if not self._loaded:
            raise RuntimeError("Model not loaded. Call .load() first.")
        df = self._prepare_features(pd.DataFrame([feature_dict]))
        raw_prob = float(self.pipeline.predict_proba(df)[0, 1])
        cal_prob = float(self._calibrate(np.array([raw_prob]))[0])
        risk = assign_risk_level(cal_prob, thresholds=self._thresholds())
        return {
            'raw_probability': raw_prob,
            'calibrated_probability': cal_prob,
            'risk_level': risk['level'],
            'risk_level_label': risk['label'],
            'risk_score': risk['score'],
            'risk_color': risk['color'],
        }

    def predict_batch(self, df):
        """Predict for a batch of patients using the full locked pipeline."""
        if not self._loaded:
            raise RuntimeError("Model not loaded. Call .load() first.")
        df_clean = self._prepare_features(df)
        raw_probs = self.pipeline.predict_proba(df_clean)[:, 1].astype(float)
        cal_probs = self._calibrate(raw_probs)
        risks = assign_risk_levels_batch(cal_probs, thresholds=self._thresholds())
        predictions = pd.DataFrame({
            'Raw_Probability': raw_probs,
            'Calibrated_Probability': cal_probs,
            'Risk_Level': [r['level'] for r in risks],
            'Risk_Level_Label': [r['label'] for r in risks],
            'Risk_Score': [r['score'] for r in risks],
        })
        return predictions, risks

    def predict_batch_no_impute(self, df):
        """Predict for partial manual entries using training standardisation while preserving NaN for XGBoost."""
        if not self._loaded:
            raise RuntimeError("Model not loaded. Call .load() first.")
        df_clean = self._prepare_features(df)
        pre = self.pipeline.named_steps.get('preprocessor')
        model = self.pipeline.named_steps.get('model')
        if model is None:
            raw_probs = self.pipeline.predict_proba(df_clean)[:, 1].astype(float)
        else:
            try:
                # Apply fitted scaler directly (keeps NaN intact for native XGBoost handling)
                if pre is not None and hasattr(pre, 'named_steps') and 'scaler' in pre.named_steps:
                    X_scaled = pre.named_steps['scaler'].transform(df_clean)
                else:
                    X_scaled = df_clean.values
                raw_probs = model.predict_proba(X_scaled)[:, 1].astype(float)
            except Exception:
                raw_probs = self.pipeline.predict_proba(df_clean)[:, 1].astype(float)
        cal_probs = self._calibrate(raw_probs)
        risks = assign_risk_levels_batch(cal_probs, thresholds=self._thresholds())
        predictions = pd.DataFrame({
            'Raw_Probability': raw_probs,
            'Calibrated_Probability': cal_probs,
            'Risk_Level': [r['level'] for r in risks],
            'Risk_Level_Label': [r['label'] for r in risks],
            'Risk_Score': [r['score'] for r in risks],
        })
        return predictions, risks

    def get_model_info(self):
        """Return model metadata for UI display."""
        if not self._loaded:
            return {}
        return {
            'model_name': self.metadata.get('model_name', 'XGBoost M4'),
            'cv_auc': self.metadata.get('cv_auc', 0.9654),
            'n_features': self.metadata.get('n_features', 123),
            'training_samples': self.metadata.get('training_samples', 1264),
            'calibration_method': self.metadata.get('calibration_method', 'platt_oof'),
        }
