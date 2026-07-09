#!/usr/bin/env python
"""
Run anomaly detection on the FD001 feature dataset.

Usage
-----
    python scripts/run_anomaly_fd001.py

What it does
------------
1. Loads ``data/processed/train_FD001_features.csv``.
2. Selects numeric feature columns (excludes IDs, target, labels).
3. Trains an Isolation Forest model (contamination=5%).
4. Flags anomalies across all engine cycles.
5. Saves the model and results.

Output files
------------
- ``models/anomaly_model_fd001.joblib`` - trained anomaly detector
- ``outputs/anomaly_results.csv``     - feature data + anomaly labels
"""

import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import pandas as pd

from src.config import FEATURES_DATA_PATH, ANOMALY_RESULTS_PATH
from src.anomaly_detection import run_anomaly_pipeline, save_anomaly_results


def main() -> None:
    print("=" * 60)
    print("ANOMALY DETECTION - FD001")
    print("=" * 60)
    print()

    # 1. Load ----------------------------------------------------------------
    print(f"[1/4] Loading feature data from: {FEATURES_DATA_PATH}")
    df = pd.read_csv(FEATURES_DATA_PATH)
    print(f"      Loaded {len(df):,} rows x {len(df.columns)} columns")

    # 2. Run pipeline --------------------------------------------------------
    print("[2/4] Training anomaly detection model")
    model, results_df = run_anomaly_pipeline(df)

    # 3. Save results --------------------------------------------------------
    print("[3/4] Saving anomaly results")
    save_anomaly_results(results_df)

    # 4. Summary -------------------------------------------------------------
    print("[4/4] Summary")
    n_total = len(results_df)
    n_anomalies = (results_df["anomaly_label"] == "Anomaly").sum()
    n_normal = n_total - n_anomalies
    anomaly_pct = 100 * n_anomalies / n_total

    print(f"      Total rows:       {n_total:,}")
    print(f"      Normal:           {n_normal:,}")
    print(f"      Anomalies:        {n_anomalies:,}")
    print(f"      Anomaly %:        {anomaly_pct:.1f}%")
    print()
    print("Anomaly detection complete!")


if __name__ == "__main__":
    main()
