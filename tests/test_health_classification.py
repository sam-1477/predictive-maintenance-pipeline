"""
Tests for src/health_classification.py — health tiers, priority assignment,
maintenance interpretation, and summary generation.

All tests use small synthetic DataFrames built in memory.
"""

import pandas as pd
import pytest

from src.health_classification import (
    classify_health,
    create_maintenance_summary,
    generate_maintenance_text,
)


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------


def _make_rul_df(rul_values: list[float]) -> pd.DataFrame:
    """Build a minimal DataFrame with RUL values and unit info."""
    return pd.DataFrame(
        {
            "unit_number": range(1, len(rul_values) + 1),
            "time_in_cycles": [100] * len(rul_values),
            "RUL": rul_values,
        }
    )


# ---------------------------------------------------------------------------
# classify_health
# ---------------------------------------------------------------------------


class TestClassifyHealth:
    def test_critical_at_30(self):
        df = _make_rul_df([30, 29, 0])
        result = classify_health(df)
        assert (result["health_status"] == "Critical").all()

    def test_critical_at_31(self):
        """RUL=31 is WATCH, not Critical."""
        df = _make_rul_df([31])
        result = classify_health(df)
        assert result.loc[0, "health_status"] == "Watch"

    def test_watch_range(self):
        df = _make_rul_df([31, 50, 80])
        result = classify_health(df)
        assert (result["health_status"] == "Watch").all()

    def test_normal_above_80(self):
        df = _make_rul_df([81, 100, 200])
        result = classify_health(df)
        assert (result["health_status"] == "Normal").all()

    def test_priority_values(self):
        df = _make_rul_df([10, 50, 100])
        result = classify_health(df)
        assert result["health_priority"].tolist() == [1, 2, 3]

    def test_mixed_fleet(self):
        """Multiple engines with different RUL values."""
        df = _make_rul_df([5, 45, 100, 10, 80, 81])
        result = classify_health(df)
        expected_status = ["Critical", "Watch", "Normal", "Critical", "Watch", "Normal"]
        assert result["health_status"].tolist() == expected_status
        expected_priority = [1, 2, 3, 1, 2, 3]
        assert result["health_priority"].tolist() == expected_priority

    def test_does_not_mutate_original(self):
        df = _make_rul_df([50])
        original_cols = list(df.columns)
        result = classify_health(df)
        assert "health_status" not in df.columns
        assert list(df.columns) == original_cols


# ---------------------------------------------------------------------------
# generate_maintenance_text
# ---------------------------------------------------------------------------


class TestGenerateMaintenanceText:
    def test_critical_text(self):
        text = generate_maintenance_text(12, "Critical", 15.0)
        assert "Unit 12" in text
        assert "CRITICAL" in text
        assert "15" in text
        assert "Immediate" in text or "immediate" in text.lower()

    def test_watch_text(self):
        text = generate_maintenance_text(5, "Watch", 50.0)
        assert "Unit 5" in text
        assert "WATCH" in text
        assert "50" in text

    def test_normal_text(self):
        text = generate_maintenance_text(3, "Normal", 120.0)
        assert "Unit 3" in text
        assert "NORMAL" in text
        assert "120" in text
        assert "routine" in text.lower()

    def test_unknown_status_handled(self):
        text = generate_maintenance_text(99, "BogusStatus", 50)
        assert "Unit 99" in text


# ---------------------------------------------------------------------------
# create_maintenance_summary
# ---------------------------------------------------------------------------


class TestCreateMaintenanceSummary:
    def test_one_row_per_unit(self):
        """Summary should return exactly one row per engine."""
        rows = []
        for u in [1, 2, 3]:
            for c in range(1, 11):
                rows.append({
                    "unit_number": u,
                    "time_in_cycles": c,
                    "RUL": 100 - c,
                    "health_status": "Normal",
                    "health_priority": 3,
                })
        df = pd.DataFrame(rows)
        summary = create_maintenance_summary(df)
        assert len(summary) == 3
        assert list(summary["unit_number"]) == [1, 2, 3]

    def test_picks_latest_cycle_per_unit(self):
        df = pd.DataFrame({
            "unit_number": [1, 1, 2, 2],
            "time_in_cycles": [5, 10, 3, 7],
            "RUL": [95, 90, 97, 93],
            "health_status": ["Normal", "Normal", "Watch", "Watch"],
            "health_priority": [3, 3, 2, 2],
        })
        summary = create_maintenance_summary(df)
        # Unit 1: cycle 10, Unit 2: cycle 7
        assert summary.loc[0, "time_in_cycles"] == 10
        assert summary.loc[1, "time_in_cycles"] == 7

    def test_has_maintenance_text(self):
        df = _make_rul_df([50])
        df = classify_health(df)
        summary = create_maintenance_summary(df)
        assert "maintenance_text" in summary.columns
        assert len(summary.loc[0, "maintenance_text"]) > 20

    def test_missing_columns_raises(self):
        df = pd.DataFrame({"unit_number": [1], "RUL": [50]})
        with pytest.raises(ValueError, match="Missing"):
            create_maintenance_summary(df)