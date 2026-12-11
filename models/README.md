# Locked Model Artifact (`models/locked_m4_xgboost/`)

- `best_model.joblib`: Locked 123-input `XGBClassifier` pipeline (`SimpleImputer` + `StandardScaler` + `XGBClassifier`) fitted on all 1264 training participants (`scikit-learn 1.3.2`, `xgboost 2.1.2`).
- `calibrator.json`: Frozen 10-fold out-of-fold Platt logistic recalibration parameters (`intercept = −0.3835907`, `slope = 0.7082934`).
- `model_metadata.json`: Exact 123-feature ordering, training CV AUC (`0.9654`), and locked dual risk boundaries (`Low ≤ 0.217`, `Intermediate 0.217–0.725`, `High > 0.725`).
- `shap_background.npy`: 100 synthetic standardised rows (zero real participant data) retained for interface compatibility; XGBoost explanations use exact `shap.TreeExplainer`.
