#!/usr/bin/env python
"""
Train a Remaining Useful Life (RUL) prediction model on FD001 feature data.

Usage
-----
    python scripts/train_rul_fd001.py

What it does
------------
1. Loads ``data/processed/train_FD001_features.csv``.
2. Selects feature columns (excludes IDs, target, and classification labels).
3. Splits data by engine unit to prevent leakage.
4. Trains an XGBoost regressor (or RandomForest fallback).
5. Evaluates on the held-out test units.
6. Saves: model, metrics JSON, and predictions CSV.

Output files
------------
- ``models/rul_model_fd001.joblib`` - trained model
- ``outputs/model_metrics.json``     - MAE, RMSE, R2
- ``outputs/rul_predictions.csv``    - true vs predicted RUL
"""

import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import pandas as pd

from src.config import FEATURES_DATA_PATH
from src.model_training import run_training_pipeline
from src.model_evaluation import (
    compute_metrics,
    create_evaluation_summary,
    generate_predictions,
    save_metrics,
    save_predictions,
)


def main() -> None:
    print("=" * 60)
    print("RUL MODEL TRAINING - FD001")
    print("=" * 60)
    print()

    # 1. Load feature data --------------------------------------------------
    print(f"[1/5] Loading feature data from: {FEATURES_DATA_PATH}")
    df = pd.read_csv(FEATURES_DATA_PATH)
    print(f"      Loaded {len(df):,} rows x {len(df.columns)} columns")
    print(f"      Units: {df['unit_number'].nunique()}")

    # 2. Train --------------------------------------------------------------
    print("[2/5] Training RUL model")
    model, X_test, y_test, y_train, train_df, feature_cols = (
        run_training_pipeline(df)
    )

    # 3. Evaluate -----------------------------------------------------------
    print("[3/5] Evaluating model")

    # Training metrics
    X_train_full = train_df[feature_cols].values
    y_train_full = train_df["RUL"].values
    train_pred = generate_predictions(model, X_train_full)
    train_metrics = compute_metrics(y_train_full, train_pred)

    # Test metrics
    test_pred = generate_predictions(model, X_test)
    test_metrics = compute_metrics(y_test, test_pred)

    print(f"      Train - MAE: {train_metrics['mae']:.1f}, "
          f"RMSE: {train_metrics['rmse']:.1f}, "
          f"R2: {train_metrics['r2']:.3f}")
    print(f"      Test  - MAE: {test_metrics['mae']:.1f}, "
          f"RMSE: {test_metrics['rmse']:.1f}, "
          f"R2: {test_metrics['r2']:.3f}")

    # 4. Save outputs -------------------------------------------------------
    print("[4/5] Saving outputs")
    summary = create_evaluation_summary(
        y_test, test_pred,
        train_metrics=train_metrics,
        test_metrics=test_metrics,
    )
    save_metrics(summary)
    save_predictions(y_test, test_pred)

    # 5. Summary ------------------------------------------------------------
    print("[5/5] Training summary")
    print()
    print(summary["interpretation"])
    print()
    print("Training complete! All artifacts saved.")


if __name__ == "__main__":
    main()
