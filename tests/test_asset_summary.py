"""
Tests for src/asset_summary.py — per-unit summary construction,
prediction and anomaly merging, and CSV output.

All tests use small synthetic data.  The full NASA dataset is NOT required.
"""

import os
import tempfile

import numpy as np
import pandas as pd
import pytest

from src.asset_summary import (
    build_asset_summary,
    load_anomaly_results,
    load_predictions,
    save_asset_summary,
    select_asset_snapshot_indices,
)


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------


def _make_feature_df(
    n_units: int = 3,
    cycles_per_unit: int = 10,
    seed: int = 42,
) -> pd.DataFrame:
    """Build a small feature DataFrame with health labels and RUL."""
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(1, n_units + 1):
        for c in range(1, cycles_per_unit + 1):
            row = {
                "unit_number": u,
                "time_in_cycles": c,
                "cycle_progress": c / cycles_per_unit,
                "RUL": float(max(0, 30 - (c - 5))),  # degrades after cycle 5
                "sensor_1": 500.0 + rng.normal(0, 3),
                "health_status": "Normal" if c <= 5 else ("Watch" if c <= 8 else "Critical"),
                "health_priority": 3 if c <= 5 else (2 if c <= 8 else 1),
            }
            rows.append(row)
    return pd.DataFrame(rows)


def _make_predictions_df(n_rows: int) -> pd.DataFrame:
    """Mock RUL predictions file."""
    return pd.DataFrame({"RUL_predicted": np.round(np.linspace(30, 0, n_rows), 1)})


def _make_anomaly_df(n_rows: int, anomaly_indices: list = None) -> pd.DataFrame:
    """Mock anomaly results file."""
    labels = np.full(n_rows, "Normal", dtype=object)
    scores = np.random.default_rng(42).uniform(-0.2, 0.2, n_rows)
    if anomaly_indices:
        for i in anomaly_indices:
            labels[i] = "Anomaly"
            scores[i] = -0.35
    return pd.DataFrame({"anomaly_label": labels, "anomaly_score": np.round(scores, 4)})


# ---------------------------------------------------------------------------
# build_asset_summary
# ---------------------------------------------------------------------------


class TestBuildAssetSummary:
    def test_one_row_per_unit(self):
        df = _make_feature_df(n_units=3, cycles_per_unit=10)
        summary = build_asset_summary(df)
        assert len(summary) == 3

    def test_sorted_by_priority(self):
        df = _make_feature_df(n_units=3, cycles_per_unit=10)
        summary = build_asset_summary(df, selection_strategy="final_cycle")
        priorities = summary["health_priority"].tolist()
        # All engines end at cycle 10 = Critical (priority 1), so all should be 1
        assert all(p == 1 for p in priorities)

    def test_contains_required_columns(self):
        df = _make_feature_df(n_units=2, cycles_per_unit=5)
        summary = build_asset_summary(df)
        for col in ["unit_number", "time_in_cycles", "RUL", "health_status",
                     "health_priority", "maintenance_interpretation"]:
            assert col in summary.columns, f"Missing: {col}"

    def test_maintenance_interpretation_filled(self):
        df = _make_feature_df(n_units=2, cycles_per_unit=5)
        summary = build_asset_summary(df)
        for text in summary["maintenance_interpretation"]:
            assert isinstance(text, str) and len(text) > 20

    def test_merges_predictions(self):
        df = _make_feature_df(n_units=2, cycles_per_unit=5)
        preds = _make_predictions_df(len(df))
        summary = build_asset_summary(df, predictions_df=preds)
        assert "predicted_RUL" in summary.columns

    def test_merges_anomaly_labels(self):
        df = _make_feature_df(n_units=2, cycles_per_unit=5)
        anomaly_df = _make_anomaly_df(len(df), anomaly_indices=[7, 9])
        summary = build_asset_summary(df, anomaly_df=anomaly_df)
        assert "anomaly_label" in summary.columns
        assert "anomaly_score" in summary.columns

    def test_no_predictions_fallback(self):
        df = _make_feature_df(n_units=2, cycles_per_unit=5)
        summary = build_asset_summary(df, predictions_df=None)
        assert "predicted_RUL" in summary.columns
        # Should fall back to actual RUL

    def test_deals_with_multi_engine_order(self):
        """Different units with different cycle counts."""
        df = _make_feature_df(n_units=5, cycles_per_unit=8)
        summary = build_asset_summary(df)
        assert len(summary) == 5
        # Each unit should appear exactly once
        assert sorted(summary["unit_number"].tolist()) == [1, 2, 3, 4, 5]

    def test_operating_snapshot_is_not_final_cycle(self):
        df = _make_feature_df(n_units=2, cycles_per_unit=20)
        summary = build_asset_summary(df, selection_strategy="operating_snapshot")

        assert len(summary) == 2
        assert all(summary["time_in_cycles"] < 20)
        assert set(summary["time_in_cycles"]) == {13}

    def test_operating_snapshot_selection_is_deterministic(self):
        df = _make_feature_df(n_units=3, cycles_per_unit=20)

        first = build_asset_summary(df, selection_strategy="operating_snapshot")
        second = build_asset_summary(df, selection_strategy="operating_snapshot")

        pd.testing.assert_frame_equal(first, second)

    def test_operating_snapshot_falls_back_without_cycle_progress(self):
        df = _make_feature_df(n_units=2, cycles_per_unit=20).drop(
            columns=["cycle_progress"]
        )
        idx = select_asset_snapshot_indices(df, strategy="operating_snapshot")
        selected = df.loc[idx]

        assert set(selected["time_in_cycles"]) == {13}


# ---------------------------------------------------------------------------
# save_asset_summary
# ---------------------------------------------------------------------------


class TestSaveAssetSummary:
    def test_saves_and_reloads(self):
        df = _make_feature_df(n_units=3, cycles_per_unit=5)
        summary = build_asset_summary(df)

        with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as tmp:
            tmp_path = tmp.name

        try:
            save_asset_summary(summary, summary_path=tmp_path)
            loaded = pd.read_csv(tmp_path)
            assert len(loaded) == 3
            assert "maintenance_interpretation" in loaded.columns
        finally:
            os.unlink(tmp_path)


# ---------------------------------------------------------------------------
# load helpers — integration-light (test with temp files)
# ---------------------------------------------------------------------------


class TestLoadHelpers:
    def test_load_predictions_existing(self):
        with tempfile.NamedTemporaryFile(suffix=".csv", delete=False, mode="w") as tmp:
            tmp.write("RUL_predicted\n10.0\n5.0\n")
            tmp_path = tmp.name
        try:
            df = load_predictions(path=tmp_path)
            assert df is not None
            assert len(df) == 2
        finally:
            os.unlink(tmp_path)

    def test_load_predictions_missing(self):
        df = load_predictions(path="/nonexistent/path.csv")
        assert df is None

    def test_load_anomaly_results_existing(self):
        with tempfile.NamedTemporaryFile(suffix=".csv", delete=False, mode="w") as tmp:
            tmp.write("anomaly_label,anomaly_score\nNormal,0.1\nAnomaly,-0.3\n")
            tmp_path = tmp.name
        try:
            df = load_anomaly_results(path=tmp_path)
            assert df is not None
            assert len(df) == 2
        finally:
            os.unlink(tmp_path)

    def test_load_anomaly_results_missing(self):
        df = load_anomaly_results(path="/nonexistent/path.csv")
        assert df is None
