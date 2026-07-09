#!/usr/bin/env python
"""
Build the final asset-level health summary for all FD001 engine units.

Usage
-----
    python scripts/build_asset_summary_fd001.py

What it does
------------
1. Loads the feature DataFrame, RUL predictions, and anomaly results.
2. Extracts a representative operating snapshot for every engine unit.
3. Merges health status, anomaly flags, predicted RUL, and maintenance text.
4. Saves the summary CSV.

Output
------
``outputs/asset_health_summary.csv`` - one row per engine unit
"""

import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import pandas as pd

from src.config import FEATURES_DATA_PATH
from src.asset_summary import (
    DEFAULT_SNAPSHOT_PROGRESS,
    build_asset_summary,
    load_anomaly_results,
    load_predictions,
    save_asset_summary,
)


def main() -> None:
    print("=" * 60)
    print("ASSET HEALTH SUMMARY - FD001")
    print("=" * 60)
    print()
    print(
        "Dashboard summary uses a representative operating snapshot, "
        "not the final failure cycle."
    )
    print(f"Target cycle progress: {DEFAULT_SNAPSHOT_PROGRESS:.0%}")
    print()

    # 1. Load data -----------------------------------------------------------
    print("[1/4] Loading data")
    features_df = pd.read_csv(FEATURES_DATA_PATH)
    print(f"      Features: {len(features_df):,} rows x {len(features_df.columns)} columns")

    predictions_df = load_predictions()
    if predictions_df is not None:
        print(f"      Predictions: {len(predictions_df):,} rows loaded")

    anomaly_df = load_anomaly_results()
    if anomaly_df is not None:
        print(f"      Anomaly results: {len(anomaly_df):,} rows loaded")

    # 2. Build summary -------------------------------------------------------
    print("[2/4] Building asset summary")
    summary = build_asset_summary(
        features_df,
        predictions_df,
        anomaly_df,
        selection_strategy="operating_snapshot",
        target_cycle_progress=DEFAULT_SNAPSHOT_PROGRESS,
    )
    print(f"      Units in summary: {len(summary)}")

    # 3. Print summary stats ------------------------------------------------
    print("[3/4] Summary statistics")
    if "health_status" in summary.columns:
        health_counts = summary["health_status"].value_counts().to_dict()
        for status, count in sorted(health_counts.items()):
            print(f"      {status}: {count}")

    if "anomaly_label" in summary.columns:
        anomaly_counts = summary["anomaly_label"].value_counts().to_dict()
        print(f"      Anomaly label distribution:")
        for label, count in sorted(anomaly_counts.items()):
            print(f"        {label}: {count}")

    # 4. Save ----------------------------------------------------------------
    print("[4/4] Saving asset summary")
    save_asset_summary(summary)

    # Top 10 assets (already sorted by priority)
    print()
    print("Top-priority assets (first 10):")
    print(summary[["unit_number", "health_status", "health_priority", "anomaly_label"]].head(10).to_string(index=False))
    print()
    print("Asset summary complete!")


if __name__ == "__main__":
    main()
