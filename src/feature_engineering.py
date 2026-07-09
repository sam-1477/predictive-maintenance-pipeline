"""
Feature engineering for the Predictive Maintenance Pipeline.

Creates degradation-relevant features from raw sensor time-series data,
grouped by unit to avoid data leakage across engines.
"""

from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from src.config import ROLLING_WINDOW


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def get_sensor_columns(df: pd.DataFrame) -> List[str]:
    """Return the list of sensor columns present in *df*.

    Only columns matching the pattern ``sensor_N`` are included - this
    naturally excludes constant sensors that were dropped during
    preprocessing.  Sorting uses a natural-order key that handles both
    numeric suffixes (``sensor_1``) and arbitrary suffixes (``sensor_a``)
    gracefully.
    """
    sensor_cols = [col for col in df.columns if col.startswith("sensor_")]

    def _sort_key(name: str) -> tuple:
        suffix = name.split("_", 1)[1]
        try:
            return (0, int(suffix), suffix)
        except ValueError:
            return (1, 0, suffix)

    return sorted(sensor_cols, key=_sort_key)


# ---------------------------------------------------------------------------
# Rolling-window features (grouped by unit)
# ---------------------------------------------------------------------------


def add_rolling_mean(
    df: pd.DataFrame,
    sensor_cols: Optional[List[str]] = None,
    window: int = ROLLING_WINDOW,
) -> pd.DataFrame:
    """Add rolling-mean features for each sensor, grouped by engine unit.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain 'unit_number' and the sensor columns.
    sensor_cols : list of str, optional
        Sensor columns to process.  If None, uses all columns starting
        with ``sensor_``.
    window : int
        Rolling window size in cycles (default: config.ROLLING_WINDOW).

    Returns
    -------
    pd.DataFrame
        Copy of *df* with new columns ``{sensor}_rolling_mean_{window}``.
    """
    if sensor_cols is None:
        sensor_cols = get_sensor_columns(df)

    results = []
    for _unit, group in df.groupby("unit_number", sort=False):
        g = group.copy()
        rolled = g[sensor_cols].rolling(window=window, min_periods=1).mean()
        for col in rolled.columns:
            g[f"{col}_rolling_mean_{window}"] = rolled[col].values
        results.append(g)
    return pd.concat(results, ignore_index=True)


def add_rolling_std(
    df: pd.DataFrame,
    sensor_cols: Optional[List[str]] = None,
    window: int = ROLLING_WINDOW,
) -> pd.DataFrame:
    """Add rolling-standard-deviation features for each sensor, grouped by engine unit.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain 'unit_number' and the sensor columns.
    sensor_cols : list of str, optional
        Sensor columns to process.
    window : int
        Rolling window size in cycles.

    Returns
    -------
    pd.DataFrame
        Copy of *df* with new columns ``{sensor}_rolling_std_{window}``.
    """
    if sensor_cols is None:
        sensor_cols = get_sensor_columns(df)

    results = []
    for _unit, group in df.groupby("unit_number", sort=False):
        g = group.copy()
        rolled = g[sensor_cols].rolling(window=window, min_periods=1).std()
        for col in rolled.columns:
            g[f"{col}_rolling_std_{window}"] = rolled[col].values
        results.append(g)
    return pd.concat(results, ignore_index=True)


def add_sensor_trends(
    df: pd.DataFrame,
    sensor_cols: Optional[List[str]] = None,
    window: int = ROLLING_WINDOW,
) -> pd.DataFrame:
    """Add sensor trend (slope) features computed over a rolling window.

    For each engine unit and sensor, fits a linear regression over the
    most recent *window* cycles and stores the slope.  A positive slope
    means the sensor reading is trending upward.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain 'unit_number' and the sensor columns.
    sensor_cols : list of str, optional
        Sensor columns to process.
    window : int
        Window size for the trend calculation.

    Returns
    -------
    pd.DataFrame
        Copy of *df* with new columns ``{sensor}_trend_{window}``.
    """
    if sensor_cols is None:
        sensor_cols = get_sensor_columns(df)

    def _rolling_slope(series: np.ndarray, w: int) -> np.ndarray:
        """Vectorised rolling slope using np.polyfit over window *w*."""
        slopes = np.full(len(series), np.nan)
        for i in range(len(series)):
            start = max(0, i - w + 1)
            seg = series[start : i + 1]
            if len(seg) >= 2:
                x = np.arange(len(seg))
                slopes[i] = np.polyfit(x, seg, 1)[0]
            else:
                slopes[i] = 0.0
        return slopes

    results = []
    for _unit, group in df.groupby("unit_number", sort=False):
        g = group.copy()
        for col in sensor_cols:
            g[f"{col}_trend_{window}"] = _rolling_slope(g[col].values, window)
        results.append(g)
    return pd.concat(results, ignore_index=True)


# ---------------------------------------------------------------------------
# Cycle progress
# ---------------------------------------------------------------------------


def add_cycle_progress(df: pd.DataFrame) -> pd.DataFrame:
    """Add a normalised cycle-progress column (0 to 1) per engine unit.

    ``cycle_progress = time_in_cycles / max_cycles_for_unit``
    0.0 = first recorded cycle, 1.0 = last cycle (failure).

    Parameters
    ----------
    df : pd.DataFrame
        Must contain 'unit_number' and 'time_in_cycles'.

    Returns
    -------
    pd.DataFrame
        Copy of *df* with a new 'cycle_progress' column.
    """
    df = df.copy()
    max_cycle_per_unit = df.groupby("unit_number")["time_in_cycles"].transform("max")
    df["cycle_progress"] = df["time_in_cycles"] / max_cycle_per_unit
    return df


# ---------------------------------------------------------------------------
# Full feature-engineering pipeline
# ---------------------------------------------------------------------------


def create_feature_dataframe(
    df: pd.DataFrame,
    sensor_cols: Optional[List[str]] = None,
    window: int = ROLLING_WINDOW,
) -> pd.DataFrame:
    """Run the full feature-engineering pipeline on a processed DataFrame.

    Steps (in order):
        1. Identify active sensor columns (excludes already-dropped sensors).
        2. Add rolling-mean features.
        3. Add rolling-standard-deviation features.
        4. Add sensor trend (slope) features.
        5. Add normalised cycle progress.

    Parameters
    ----------
    df : pd.DataFrame
        Processed DataFrame from ``preprocessing.create_processed_dataset()``.
        Must include 'unit_number', 'time_in_cycles', and sensor columns.
    sensor_cols : list of str, optional
        Sensor columns to engineer.  If None, auto-detects.
    window : int
        Rolling window size (default: config.ROLLING_WINDOW, 5).

    Returns
    -------
    pd.DataFrame
        Feature DataFrame with all original columns plus engineered features.
    """
    if sensor_cols is None:
        sensor_cols = get_sensor_columns(df)

    if not sensor_cols:
        raise ValueError(
            "No sensor columns found in DataFrame. "
            "Ensure the data was properly preprocessed first."
        )

    print(f"Engineering features for {len(sensor_cols)} sensor(s) "
          f"with window={window}")

    df = add_rolling_mean(df, sensor_cols=sensor_cols, window=window)
    df = add_rolling_std(df, sensor_cols=sensor_cols, window=window)
    df = add_sensor_trends(df, sensor_cols=sensor_cols, window=window)
    df = add_cycle_progress(df)

    return df
