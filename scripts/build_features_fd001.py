#!/usr/bin/env python
"""
Build features and health classification for the FD001 processed dataset.

Usage
-----
    python scripts/build_features_fd001.py

What it does
------------
1. Loads ``data/processed/train_FD001_processed.csv``.
2. Engineers degradation features: rolling mean, std, trends, cycle progress.
3. Classifies asset health: Critical / Watch / Normal.
4. Generates a maintenance summary with interpretation text.
5. Saves the feature DataFrame to ``data/processed/train_FD001_features.csv``.
"""

import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.config import (
    FEATURES_DATA_PATH,
    PROCESSED_DATA_PATH,
    ROLLING_WINDOW,
)
from src.feature_engineering import create_feature_dataframe, get_sensor_columns
from src.health_classification import classify_health, create_maintenance_summary


def main() -> None:
    print("=" * 60)
    print("FD001 FEATURE ENGINEERING & HEALTH CLASSIFICATION")
    print("=" * 60)
    print()

    # 1. Load processed data ------------------------------------------------
    print(f"[1/5] Loading processed data from: {PROCESSED_DATA_PATH}")
    import pandas as pd

    df = pd.read_csv(PROCESSED_DATA_PATH)
    print(f"      Loaded {len(df):,} rows x {len(df.columns)} columns")

    # 2. Feature engineering ------------------------------------------------
    print(f"[2/5] Engineering features (rolling window={ROLLING_WINDOW})")
    sensor_cols = get_sensor_columns(df)
    print(f"      Sensor columns found: {len(sensor_cols)} -> {sensor_cols}")
    df = create_feature_dataframe(df, sensor_cols=sensor_cols, window=ROLLING_WINDOW)
    print(f"      After engineering: {len(df):,} rows x {len(df.columns)} columns")

    # 3. Health classification ----------------------------------------------
    print("[3/5] Classifying asset health")
    df = classify_health(df)
    health_counts = df["health_status"].value_counts().to_dict()
    print(f"      Health distribution: {health_counts}")

    # 4. Maintenance summary ------------------------------------------------
    print("[4/5] Generating maintenance summary")
    summary = create_maintenance_summary(df)
    print(f"      Summary: {len(summary)} engine(s)")
    for _, row in summary.iterrows():
        print(f"      - {row['maintenance_text']}")

    # 5. Save ---------------------------------------------------------------
    output_path = FEATURES_DATA_PATH
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    print(f"[5/5] Saving feature DataFrame to: {output_path}")
    df.to_csv(output_path, index=False)
    file_size_kb = os.path.getsize(output_path) / 1024
    print(f"      Saved {file_size_kb:.1f} kB")
    print()
    print("Feature engineering and health classification complete!")


if __name__ == "__main__":
    main()
