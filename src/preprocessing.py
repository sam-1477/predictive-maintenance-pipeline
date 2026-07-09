"""
Preprocessing functions for the Predictive Maintenance Pipeline.

Provides validation, Remaining Useful Life (RUL) computation, RUL capping,
and removal of low-variance sensor columns.
"""

from typing import Optional, Tuple

import numpy as np
import pandas as pd

from src.config import CMAPSS_COLUMN_NAMES, NEAR_CONSTANT_THRESHOLD


def validate_columns(df: pd.DataFrame) -> None:
    """Raise a ValueError if *df* is missing any required C-MAPSS column.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame to validate.

    Raises
    ------
    ValueError
        If one or more expected columns are missing.
    """
    missing = [col for col in CMAPSS_COLUMN_NAMES if col not in df.columns]
    if missing:
        raise ValueError(
            f"Missing required columns: {missing}. "
            f"Expected {len(CMAPSS_COLUMN_NAMES)} columns: {CMAPSS_COLUMN_NAMES}"
        )


def add_rul_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Compute and append a Remaining Useful Life (RUL) column.

    RUL for each row is defined as:
        RUL = max_cycles_for_unit - current_cycles

    This is standard practice for run-to-failure datasets: the last cycle
    of each unit has RUL = 0.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame that must contain 'unit_number' and 'time_in_cycles'.

    Returns
    -------
    pd.DataFrame
        A copy of *df* with a new 'RUL' column appended.
    """
    df = df.copy()
    max_cycle_per_unit = df.groupby("unit_number")["time_in_cycles"].transform("max")
    df["RUL"] = max_cycle_per_unit - df["time_in_cycles"]
    return df


def cap_rul(
    df: pd.DataFrame, cap_value: Optional[int] = None
) -> pd.DataFrame:
    """Clip the RUL column at *cap_value* (default: config.RUL_CAP).

    Capping prevents the model from over-learning on very early engine
    cycles where degradation has not yet started.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with an 'RUL' column.
    cap_value : int, optional
        Maximum RUL value.  If None, uses src.config.RUL_CAP (125).

    Returns
    -------
    pd.DataFrame
        Copy of *df* with 'RUL' values capped.
    """
    if cap_value is None:
        from src.config import RUL_CAP

        cap_value = RUL_CAP

    df = df.copy()
    df["RUL"] = df["RUL"].clip(upper=cap_value)
    return df


def remove_constant_sensors(
    df: pd.DataFrame,
    threshold: float = NEAR_CONSTANT_THRESHOLD,
) -> Tuple[pd.DataFrame, list]:
    """Drop sensor columns whose variance is below *threshold*.

    Constant or near-constant sensors provide no information for
    degradation modelling and can be safely removed.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame that includes sensor_1 through sensor_21 columns.
    threshold : float, optional
        Variance below which a sensor column is considered constant.
        Default: src.config.NEAR_CONSTANT_THRESHOLD (0.01).

    Returns
    -------
    df : pd.DataFrame
        DataFrame with low-variance sensor columns dropped.
    dropped : list of str
        Names of the dropped columns (empty list if none were dropped).
    """
    sensor_cols = [col for col in df.columns if col.startswith("sensor_")]
    variances = df[sensor_cols].var()
    low_var_cols = variances[variances < threshold].index.tolist()

    if low_var_cols:
        df = df.drop(columns=low_var_cols)

    return df, low_var_cols


def create_processed_dataset(
    df: pd.DataFrame,
    cap_value: Optional[int] = None,
    drop_constant: bool = True,
    threshold: float = NEAR_CONSTANT_THRESHOLD,
) -> Tuple[pd.DataFrame, dict]:
    """Run the full preprocessing pipeline on a raw FD001 DataFrame.

    Steps (in order):
        1. Validate required columns are present.
        2. Add RUL labels.
        3. Cap RUL values.
        4. Optionally drop constant / near-constant sensor columns.

    Parameters
    ----------
    df : pd.DataFrame
        Raw DataFrame from data_loader.load_fd001().
    cap_value : int, optional
        RUL cap value; uses config.RUL_CAP if None.
    drop_constant : bool
        If True, drops low-variance sensor columns (default True).
    threshold : float
        Variance threshold for constant-column detection.

    Returns
    -------
    df : pd.DataFrame
        Fully processed DataFrame.
    info : dict
        Dictionary with keys 'dropped_sensors' (list) and 'n_rows',
        'n_columns' (int) for logging/reporting.
    """
    validate_columns(df)

    df = add_rul_labels(df)
    df = cap_rul(df, cap_value=cap_value)

    dropped: list = []
    if drop_constant:
        df, dropped = remove_constant_sensors(df, threshold=threshold)

    info = {
        "dropped_sensors": dropped,
        "n_rows": len(df),
        "n_columns": len(df.columns),
    }

    return df, info
