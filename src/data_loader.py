"""
Data loader for NASA C-MAPSS FD001 turbofan engine degradation dataset.

Reads the standard whitespace-separated .txt format and returns a clean
pandas DataFrame with proper column names.
"""

from pathlib import Path
from typing import Optional

import pandas as pd

from src.config import CMAPSS_COLUMN_NAMES


def load_fd001(file_path: str) -> pd.DataFrame:
    """Load the NASA C-MAPSS FD001 training data from a .txt file.

    Parameters
    ----------
    file_path : str
        Absolute or relative path to the train_FD001.txt file.

    Returns
    -------
    pd.DataFrame
        Cleaned DataFrame with columns:
        unit_number, time_in_cycles, op_setting_1, op_setting_2,
        op_setting_3, sensor_1 through sensor_21.

    Raises
    ------
    FileNotFoundError
        If *file_path* does not exist.
    ValueError
        If the loaded DataFrame does not have the expected number of columns
        (26) after cleaning.
    """
    path = Path(file_path).resolve()

    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")

    # C-MAPSS files are space-separated with possible multiple spaces
    # Use read_csv with sep=r'\s+' to handle any amount of whitespace
    raw_df: pd.DataFrame = pd.read_csv(
        path,
        sep=r"\s+",
        header=None,
        engine="python",
    )

    # Drop columns that are entirely NaN (trailing empty columns from
    # malformed rows)
    raw_df = raw_df.dropna(axis=1, how="all")

    # The FD001 training file should have exactly 26 columns
    num_columns = raw_df.shape[1]
    if num_columns != 26:
        raise ValueError(
            f"Expected 26 columns for FD001, but got {num_columns} "
            f"after cleaning. Check the data file at: {path}"
        )

    raw_df.columns = CMAPSS_COLUMN_NAMES

    # Ensure numeric types (paranoid guard - they should already be numeric)
    for col in raw_df.columns:
        raw_df[col] = pd.to_numeric(raw_df[col], errors="coerce")

    # Drop any rows that went NaN during coercion (should be none)
    before = len(raw_df)
    raw_df = raw_df.dropna()
    after = len(raw_df)
    if after < before:
        print(
            f"Warning: Dropped {before - after} row(s) with non-numeric values."
        )

    return raw_df.reset_index(drop=True)
