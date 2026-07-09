#!/usr/bin/env python
"""
Preprocess the NASA C-MAPSS FD001 training dataset.

Usage
-----
    python scripts/preprocess_fd001.py

What it does
------------
1. Loads raw FD001 data from ``data/raw/train_FD001.txt``.
2. Validates column structure.
3. Computes Remaining Useful Life (RUL) labels.
4. Caps RUL at 125 cycles (configurable via src/config.py).
5. Removes constant / near-constant sensor columns.
6. Saves the processed DataFrame as ``data/processed/train_FD001_processed.csv``.
"""

import os
import sys

# Ensure the project root is on sys.path so imports work when the script
# is run from any directory.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.config import PROCESSED_DATA_PATH, RAW_DATA_PATH, RUL_CAP
from src.data_loader import load_fd001
from src.preprocessing import create_processed_dataset


def main() -> None:
    print("=" * 60)
    print("FD001 PREPROCESSING PIPELINE")
    print("=" * 60)
    print()

    # 1. Load raw data ------------------------------------------------------
    print(f"[1/4] Loading raw data from: {RAW_DATA_PATH}")
    raw_df = load_fd001(RAW_DATA_PATH)
    print(f"      Loaded {len(raw_df):,} rows x {len(raw_df.columns)} columns")

    # 2. Preprocess ---------------------------------------------------------
    print(f"[2/4] Preprocessing (RUL computation, cap={RUL_CAP}, drop constant sensors)")
    processed_df, info = create_processed_dataset(raw_df)
    print(f"      -> {info['n_rows']:,} rows x {info['n_columns']} columns")

    if info["dropped_sensors"]:
        print(f"      Dropped low-variance sensors: {info['dropped_sensors']}")
    else:
        print("      No low-variance sensors detected - all retained.")

    # Quick sanity check ----------------------------------------------------
    print("[3/4] Sanity checks")
    print(f"      RUL range : {processed_df['RUL'].min():.0f} - {processed_df['RUL'].max():.0f}")
    print(f"      Unique engines : {processed_df['unit_number'].nunique()}")

    # 3. Save ----------------------------------------------------------------
    output_path = PROCESSED_DATA_PATH
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    print(f"[4/4] Saving processed data to: {output_path}")
    processed_df.to_csv(output_path, index=False)

    file_size_kb = os.path.getsize(output_path) / 1024
    print(f"      Saved {file_size_kb:.1f} kB")
    print()
    print("Preprocessing complete!")


if __name__ == "__main__":
    main()
