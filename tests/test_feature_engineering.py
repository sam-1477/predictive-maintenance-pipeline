"""
Tests for src/feature_engineering.py — rolling statistics, sensor trends,
and cycle progress.

All tests use small synthetic DataFrames built in memory.  The full
NASA C-MAPSS dataset is not required.
"""

import numpy as np
import pandas as pd
import pytest

from src.feature_engineering import (
    add_cycle_progress,
    add_rolling_mean,
    add_rolling_std,
    add_sensor_trends,
    create_feature_dataframe,
    get_sensor_columns,
)


# ---------------------------------------------------------------------------
# Helper: build a small processed-style DataFrame with sensor columns
# ---------------------------------------------------------------------------


def _make_sensor_df(
    unit_cycles: list[tuple[int, int]] = None,
) -> pd.DataFrame:
    """Return a DataFrame with unit_number, time_in_cycles, and 3 sensors.

    Sensor values increase linearly with cycle so we can test rolling
    stats predictably.
    """
    if unit_cycles is None:
        unit_cycles = [(1, i + 1) for i in range(10)]

    rows = []
    for unit, cycle in unit_cycles:
        row = {
            "unit_number": unit,
            "time_in_cycles": cycle,
        }
        # sensor_a: 100 + cycle * 10   (steep)
        # sensor_b: 200 + cycle * 2    (shallow)
        # sensor_c: 300                 (constant)
        row["sensor_a"] = 100.0 + cycle * 10.0
        row["sensor_b"] = 200.0 + cycle * 2.0
        row["sensor_c"] = 300.0
        rows.append(row)

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# get_sensor_columns
# ---------------------------------------------------------------------------


class TestGetSensorColumns:
    def test_returns_only_sensor_cols(self):
        df = _make_sensor_df()
        cols = get_sensor_columns(df)
        assert cols == ["sensor_a", "sensor_b", "sensor_c"]

    def test_ignores_non_sensor_cols(self):
        df = _make_sensor_df()
        df["RUL"] = [10 - i for i in range(10)]
        df["extra_col"] = 42
        cols = get_sensor_columns(df)
        assert "RUL" not in cols
        assert "extra_col" not in cols
        assert "unit_number" not in cols


# ---------------------------------------------------------------------------
# add_rolling_mean
# ---------------------------------------------------------------------------


class TestAddRollingMean:
    def test_adds_columns(self):
        df = _make_sensor_df()
        result = add_rolling_mean(df, window=3)
        assert "sensor_a_rolling_mean_3" in result.columns
        assert "sensor_b_rolling_mean_3" in result.columns

    def test_first_value_equals_original(self):
        """With min_periods=1, the first point's rolling mean = itself."""
        df = _make_sensor_df([(1, 1), (1, 2)])
        result = add_rolling_mean(df, window=5)
        assert result.loc[0, "sensor_a_rolling_mean_5"] == 110.0

    def test_grouped_by_unit(self):
        """Rolling stats should reset at a new unit."""
        cycles = [(1, 1), (1, 2), (2, 1), (2, 2)]
        df = _make_sensor_df(unit_cycles=cycles)
        result = add_rolling_mean(df, window=3)

        # Unit 1, cycle 2: mean of [110, 120] = 115
        val_u1 = result.loc[1, "sensor_a_rolling_mean_3"]
        # Unit 2, cycle 1: only one value = 110
        val_u2 = result.loc[2, "sensor_a_rolling_mean_3"]
        assert val_u1 == 115.0, f"Expected 115, got {val_u1}"
        assert val_u2 == 110.0, f"Expected 110, got {val_u2}"


# ---------------------------------------------------------------------------
# add_rolling_std
# ---------------------------------------------------------------------------


class TestAddRollingStd:
    def test_adds_columns(self):
        df = _make_sensor_df()
        result = add_rolling_std(df, window=3)
        assert "sensor_a_rolling_std_3" in result.columns

    def test_constant_sensor_std_is_zero(self):
        """A flat sensor should have zero rolling std."""
        df = _make_sensor_df()
        result = add_rolling_std(df, window=5)
        # sensor_c is constant 300 — std should be 0 everywhere
        assert (result["sensor_c_rolling_std_5"].dropna() == 0.0).all()


# ---------------------------------------------------------------------------
# add_sensor_trends
# ---------------------------------------------------------------------------


class TestAddSensorTrends:
    def test_adds_columns(self):
        df = _make_sensor_df()
        result = add_sensor_trends(df, window=5)
        assert "sensor_a_trend_5" in result.columns

    def test_linear_increasing_slope_positive(self):
        """sensor_a = 100 + 10*cycle → slope ≈ 10."""
        df = _make_sensor_df()
        result = add_sensor_trends(df, window=10)
        # Last row has full 10-point window, slope should be ~10
        last_slope = result.loc[9, "sensor_a_trend_10"]
        assert 9.5 < last_slope < 10.5, f"Expected ~10, got {last_slope}"

    def test_constant_sensor_slope_zero(self):
        """sensor_c = 300 → slope ≈ 0."""
        df = _make_sensor_df()
        result = add_sensor_trends(df, window=10)
        last_slope = result.loc[9, "sensor_c_trend_10"]
        assert abs(last_slope) < 1e-9, f"Expected ~0, got {last_slope}"

    def test_grouped_by_unit(self):
        """Trend should not leak across units."""
        cycles = [(1, 1), (1, 2), (2, 1), (2, 2)]
        df = _make_sensor_df(unit_cycles=cycles)
        result = add_sensor_trends(df, window=3)
        # Unit 2, cycle 1: only one point → slope = 0
        assert result.loc[2, "sensor_a_trend_3"] == 0.0


# ---------------------------------------------------------------------------
# add_cycle_progress
# ---------------------------------------------------------------------------


class TestAddCycleProgress:
    def test_progress_range(self):
        df = _make_sensor_df()
        result = add_cycle_progress(df)
        assert result.loc[0, "cycle_progress"] == 0.1   # 1/10
        assert result.loc[9, "cycle_progress"] == 1.0   # 10/10

    def test_multi_unit(self):
        cycles = [(1, 1), (1, 5), (2, 1), (2, 3)]
        df = _make_sensor_df(unit_cycles=cycles)
        result = add_cycle_progress(df)
        # Unit 1: max=5 → 1/5=0.2, 5/5=1.0
        # Unit 2: max=3 → 1/3=0.333, 3/3=1.0
        assert result.loc[0, "cycle_progress"] == 0.2
        assert result.loc[1, "cycle_progress"] == 1.0
        assert round(result.loc[2, "cycle_progress"], 3) == 0.333
        assert result.loc[3, "cycle_progress"] == 1.0


# ---------------------------------------------------------------------------
# create_feature_dataframe (integration)
# ---------------------------------------------------------------------------


class TestCreateFeatureDataframe:
    def test_adds_all_feature_groups(self):
        df = _make_sensor_df()
        result = create_feature_dataframe(df, window=3)

        assert "cycle_progress" in result.columns
        assert "sensor_a_rolling_mean_3" in result.columns
        assert "sensor_a_rolling_std_3" in result.columns
        assert "sensor_a_trend_3" in result.columns

    def test_no_sensor_cols_raises(self):
        df = pd.DataFrame({"unit_number": [1], "time_in_cycles": [1]})
        with pytest.raises(ValueError, match="No sensor columns"):
            create_feature_dataframe(df)