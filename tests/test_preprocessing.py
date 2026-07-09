"""
Tests for src/preprocessing.py — RUL labels, capping, validation, and
constant-sensor removal.

All tests use small synthetic DataFrames built in memory.  The full
NASA C-MAPSS dataset is not required.
"""

import numpy as np
import pandas as pd
import pytest

from src.config import CMAPSS_COLUMN_NAMES
from src.preprocessing import (
    add_rul_labels,
    cap_rul,
    create_processed_dataset,
    remove_constant_sensors,
    validate_columns,
)


# ---------------------------------------------------------------------------
# Helper: build a minimal valid C-MAPSS DataFrame
# ---------------------------------------------------------------------------

def _make_minimal_df(
    unit_cycles: list[tuple[int, int]] = None,
    sensor_value: float = 500.0,
) -> pd.DataFrame:
    """Return a DataFrame with the correct 26 columns and sensible defaults.

    Parameters
    ----------
    unit_cycles : list of (unit_number, time_in_cycles)
        If None, defaults to a single engine with 5 cycles.
    sensor_value : float
        Default value for all 21 sensor columns.
    """
    if unit_cycles is None:
        unit_cycles = [(1, i + 1) for i in range(5)]

    rows = []
    for unit, cycle in unit_cycles:
        row = {
            "unit_number": unit,
            "time_in_cycles": cycle,
            "op_setting_1": 10.0,
            "op_setting_2": 0.25,
            "op_setting_3": 100.0,
        }
        for s in range(1, 22):
            # Create enough spread so variance exceeds the near-constant
            # threshold (default 0.01) — each sensor gets a unique offset
            # and a per-cycle drift.
            base = 500.0 + s * 10.0
            row[f"sensor_{s}"] = base + (cycle * 5.0) + (unit * 0.5)
        rows.append(row)

    return pd.DataFrame(rows, columns=CMAPSS_COLUMN_NAMES)


# ---------------------------------------------------------------------------
# validate_columns
# ---------------------------------------------------------------------------


class TestValidateColumns:
    def test_valid_df_passes(self):
        """A DataFrame with all 26 columns should pass."""
        df = _make_minimal_df()
        validate_columns(df)  # no exception expected

    def test_missing_column_raises(self):
        """Missing a required column should raise ValueError."""
        df = _make_minimal_df()
        df = df.drop(columns=["sensor_5"])
        with pytest.raises(ValueError, match="sensor_5"):
            validate_columns(df)

    def test_missing_multiple_columns_raises(self):
        """Multiple missing columns should all appear in the error."""
        df = _make_minimal_df()
        df = df.drop(columns=["time_in_cycles", "sensor_21"])
        with pytest.raises(ValueError) as exc:
            validate_columns(df)
        assert "time_in_cycles" in str(exc.value)
        assert "sensor_21" in str(exc.value)


# ---------------------------------------------------------------------------
# add_rul_labels
# ---------------------------------------------------------------------------


class TestAddRulLabels:
    def test_single_engine_rul(self):
        """For a single engine with 5 cycles, RUL should be [4, 3, 2, 1, 0]."""
        df = _make_minimal_df()
        df = add_rul_labels(df)

        expected_rul = [4, 3, 2, 1, 0]
        actual = df["RUL"].tolist()
        assert actual == expected_rul, f"Expected {expected_rul}, got {actual}"

    def test_multi_engine_rul(self):
        """Each engine's RUL should be computed independently."""
        cycles = [
            (1, 1), (1, 2), (1, 3),  # engine 1: 3 cycles → RUL 2,1,0
            (2, 1), (2, 2),            # engine 2: 2 cycles → RUL 1,0
        ]
        df = _make_minimal_df(unit_cycles=cycles)
        df = add_rul_labels(df)

        expected = [2, 1, 0, 1, 0]
        assert df["RUL"].tolist() == expected

    def test_original_df_not_mutated(self):
        """add_rul_labels should return a copy, not mutate the original."""
        df = _make_minimal_df()
        result = add_rul_labels(df)
        assert "RUL" not in df.columns
        assert "RUL" in result.columns


# ---------------------------------------------------------------------------
# cap_rul
# ---------------------------------------------------------------------------


class TestCapRul:
    def test_caps_values_above_limit(self):
        """RUL values above the cap should be clipped."""
        cycles = [(1, i + 1) for i in range(10)]
        df = _make_minimal_df(unit_cycles=cycles)
        df = add_rul_labels(df)

        result = cap_rul(df, cap_value=5)
        # Original RUL: [9,8,7,6,5,4,3,2,1,0], capped at 5 → [5,5,5,5,5,4,3,2,1,0]
        expected = [5, 5, 5, 5, 5, 4, 3, 2, 1, 0]
        assert result["RUL"].tolist() == expected

    def test_no_cap_when_all_values_below(self):
        """Values already below the cap should stay unchanged."""
        df = _make_minimal_df()  # 5 cycles → RUL max = 4
        df = add_rul_labels(df)
        result = cap_rul(df, cap_value=100)
        assert result["RUL"].tolist() == [4, 3, 2, 1, 0]


# ---------------------------------------------------------------------------
# remove_constant_sensors
# ---------------------------------------------------------------------------


class TestRemoveConstantSensors:
    def test_drops_constant_column(self):
        """A sensor with zero variance should be dropped."""
        df = _make_minimal_df()
        df["sensor_10"] = 500.0  # perfectly constant
        df, dropped = remove_constant_sensors(df)
        assert "sensor_10" in dropped
        assert "sensor_10" not in df.columns

    def test_retains_varying_columns(self):
        """Columns with meaningful variance should stay."""
        df = _make_minimal_df()
        df, dropped = remove_constant_sensors(df, threshold=0.001)
        # All our synthetic sensors vary slightly — none should drop
        assert len(dropped) == 0

    def test_drops_near_constant_with_threshold(self):
        """A sensor with very low variance should be dropped at high threshold."""
        df = _make_minimal_df()
        df["sensor_10"] = 500.0 + np.random.default_rng(42).normal(0, 1e-8, len(df))
        df, dropped = remove_constant_sensors(df, threshold=1e-6)
        assert "sensor_10" in dropped


# ---------------------------------------------------------------------------
# create_processed_dataset (integration)
# ---------------------------------------------------------------------------


class TestCreateProcessedDataset:
    def test_full_pipeline(self):
        """The end-to-end pipeline should produce a DataFrame with RUL."""
        df = _make_minimal_df()
        result, info = create_processed_dataset(df)

        assert "RUL" in result.columns
        assert result["RUL"].max() <= 125
        assert info["n_rows"] == len(df)
        assert "dropped_sensors" in info

    def test_invalid_df_raises(self):
        """A DataFrame missing columns should raise ValueError early."""
        df = pd.DataFrame({"bad_column": [1, 2, 3]})
        with pytest.raises(ValueError):
            create_processed_dataset(df)