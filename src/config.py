"""
Project constants for the Predictive Maintenance Pipeline.

Centralises all configuration values so they can be updated in one place
without hunting through multiple source files.
"""

import os

# ---------------------------------------------------------------------------
# Paths - all relative to the project root
# ---------------------------------------------------------------------------
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

RAW_DATA_DIR = os.path.join(_PROJECT_ROOT, "data", "raw")
PROCESSED_DATA_DIR = os.path.join(_PROJECT_ROOT, "data", "processed")
MODEL_DIR = os.path.join(_PROJECT_ROOT, "models")

RAW_DATA_PATH = os.path.join(RAW_DATA_DIR, "train_FD001.txt")
PROCESSED_DATA_PATH = os.path.join(PROCESSED_DATA_DIR, "train_FD001_processed.csv")
FEATURES_DATA_PATH = os.path.join(PROCESSED_DATA_DIR, "train_FD001_features.csv")

# ---------------------------------------------------------------------------
# Model artifacts and outputs
# ---------------------------------------------------------------------------
OUTPUTS_DIR = os.path.join(_PROJECT_ROOT, "outputs")

MODEL_PATH = os.path.join(MODEL_DIR, "rul_model_fd001.joblib")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler_fd001.joblib")
METRICS_PATH = os.path.join(OUTPUTS_DIR, "model_metrics.json")
PREDICTIONS_PATH = os.path.join(OUTPUTS_DIR, "rul_predictions.csv")

# ---------------------------------------------------------------------------
# Remaining Useful Life
# ---------------------------------------------------------------------------
RUL_CAP = 125  # maximum RUL value (cycles); values above this are clipped

# ---------------------------------------------------------------------------
# C-MAPSS column names (order must match the .txt files exactly)
# ---------------------------------------------------------------------------
CMAPSS_COLUMN_NAMES = [
    "unit_number",
    "time_in_cycles",
    "op_setting_1",
    "op_setting_2",
    "op_setting_3",
] + [f"sensor_{i}" for i in range(1, 22)]  # sensor_1 through sensor_21

# ---------------------------------------------------------------------------
# Near-constant sensor threshold
# ---------------------------------------------------------------------------
NEAR_CONSTANT_THRESHOLD = 0.01  # variance threshold for dropping sensors

# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------
ROLLING_WINDOW = 5  # default window size for rolling statistics and trends

# ---------------------------------------------------------------------------
# Health classification thresholds (in cycles of RUL)
# ---------------------------------------------------------------------------
CRITICAL_THRESHOLD = 30   # RUL <= 30 -> Critical
WATCH_THRESHOLD = 80      # 31-80 -> Watch; RUL > 80 -> Normal

# ---------------------------------------------------------------------------
# Model training
# ---------------------------------------------------------------------------
# Columns to exclude when selecting features for model training
_EXCLUDE_FEATURES = [
    "unit_number",
    "time_in_cycles",
    "RUL",
    "health_status",
    "health_priority",
    "maintenance_text",
]

# XGBoost parameters (kept simple and interpretable)
XGBOOST_PARAMS = {
    "n_estimators": 200,
    "max_depth": 6,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": 42,
}

# Train/test split ratio (fraction of units used for training)
TRAIN_SPLIT_RATIO = 0.80

# ---------------------------------------------------------------------------
# Anomaly detection
# ---------------------------------------------------------------------------
ANOMALY_MODEL_PATH = os.path.join(MODEL_DIR, "anomaly_model_fd001.joblib")
ANOMALY_RESULTS_PATH = os.path.join(OUTPUTS_DIR, "anomaly_results.csv")
ASSET_SUMMARY_PATH = os.path.join(OUTPUTS_DIR, "asset_health_summary.csv")

# Isolation Forest parameters
ISOLATION_FOREST_PARAMS = {
    "n_estimators": 100,
    "contamination": 0.05,
    "random_state": 42,
    "n_jobs": -1,
}
