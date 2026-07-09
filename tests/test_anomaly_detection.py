"""
Tests for src/anomaly_detection.py — Isolation Forest training,
anomaly labelling, and pipeline integration.

All tests use small synthetic data.  The full NASA dataset is NOT required.
"""

import os
import tempfile

import numpy as np
import pandas as pd
import pytest

from src.anomaly_detection import (
    generate_anomaly_labels,
    run_anomaly_pipeline,
    save_anomaly_results,
    select_anomaly_features,
    train_anomaly_model,
)


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------


def _make_feature_df(
    n_units: int = 4,
    cycles_per_unit: int = 15,
    seed: int = 42,
) -> pd.DataFrame:
    """Build a small feature DataFrame with sensor columns and RUL."""
    rng = np.random.default_rng(seed)
    rows = []

    for u in range(1, n_units + 1):
        for c in range(1, cycles_per_unit + 1):
            row = {
                "unit_number": u,
                "time_in_cycles": c,
                "op_setting_1": 10.0,
                "op_setting_2": 0.25,
                "sensor_1": 500.0 + rng.normal(0, 5),
                "sensor_2": 600.0 + rng.normal(0, 3),
                "sensor_3": 700.0 + rng.normal(0, 2),
                "cycle_progress": c / cycles_per_unit,
                "health_status": "Normal",
                "health_priority": 3,
            }
            rows.append(row)

    df = pd.DataFrame(rows)
    max_c = df.groupby("unit_number")["time_in_cycles"].transform("max")
    df["RUL"] = (max_c - df["time_in_cycles"]).clip(upper=125)

    # Inject 3 clear outlier rows (sensor values far from normal) to ensure
    # the model has something to detect.
    for idx, offset in [(10, 200), (20, 300), (50, -250)]:
        if idx < len(df):
            for s in ["sensor_1", "sensor_2", "sensor_3"]:
                df.loc[idx, s] += offset

    return df


# ---------------------------------------------------------------------------
# select_anomaly_features
# ---------------------------------------------------------------------------


class TestSelectAnomalyFeatures:
    def test_excludes_metadata(self):
        df = _make_feature_df()
        cols = select_anomaly_features(df)
        assert "unit_number" not in cols
        assert "time_in_cycles" not in cols
        assert "RUL" not in cols
        assert "health_status" not in cols
        assert "health_priority" not in cols

    def test_includes_numeric_features(self):
        df = _make_feature_df()
        cols = select_anomaly_features(df)
        for expected in ["op_setting_1", "sensor_1", "sensor_2", "cycle_progress"]:
            assert expected in cols, f"Missing: {expected}"


# ---------------------------------------------------------------------------
# train_anomaly_model
# ---------------------------------------------------------------------------


class TestTrainAnomalyModel:
    def test_trains_and_returns_model(self):
        df = _make_feature_df()
        cols = select_anomaly_features(df)
        X = df[cols].values.astype(np.float64)
        model = train_anomaly_model(X)
        assert hasattr(model, "predict")
        assert hasattr(model, "decision_function")


# ---------------------------------------------------------------------------
# generate_anomaly_labels
# ---------------------------------------------------------------------------


class TestGenerateAnomalyLabels:
    def test_returns_labels_and_scores(self):
        df = _make_feature_df()
        cols = select_anomaly_features(df)
        X = df[cols].values.astype(np.float64)
        model = train_anomaly_model(X)

        labels, scores = generate_anomaly_labels(model, X)
        assert len(labels) == len(df)
        assert len(scores) == len(df)
        assert set(np.unique(labels)) <= {"Normal", "Anomaly"}

    def test_at_least_one_anomaly_with_outliers(self):
        """The injected outliers should be flagged."""
        df = _make_feature_df()
        cols = select_anomaly_features(df)
        X = df[cols].values.astype(np.float64)
        model = train_anomaly_model(X)

        labels, _ = generate_anomaly_labels(model, X)
        anomaly_count = (labels == "Anomaly").sum()
        assert anomaly_count >= 1, f"Expected at least 1 anomaly, got {anomaly_count}"


# ---------------------------------------------------------------------------
# save_anomaly_results
# ---------------------------------------------------------------------------


class TestSaveAnomalyResults:
    def test_saves_csv_with_labels(self):
        df = _make_feature_df(n_units=2, cycles_per_unit=5)
        cols = select_anomaly_features(df)
        X = df[cols].values.astype(np.float64)
        model = train_anomaly_model(X)
        labels, scores = generate_anomaly_labels(model, X)
        df["anomaly_label"] = labels
        df["anomaly_score"] = scores

        with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as tmp:
            tmp_path = tmp.name

        try:
            save_anomaly_results(df, results_path=tmp_path)
            loaded = pd.read_csv(tmp_path)
            assert "anomaly_label" in loaded.columns
            assert "anomaly_score" in loaded.columns
            assert len(loaded) == len(df)
        finally:
            os.unlink(tmp_path)


# ---------------------------------------------------------------------------
# run_anomaly_pipeline (integration)
# ---------------------------------------------------------------------------


class TestRunAnomalyPipeline:
    def test_returns_model_and_results(self):
        df = _make_feature_df(n_units=3, cycles_per_unit=10)

        with tempfile.NamedTemporaryFile(suffix=".joblib", delete=False) as tmp:
            model_path = tmp.name

        try:
            model, results_df = run_anomaly_pipeline(
                df, model_path=model_path
            )
            assert hasattr(model, "predict")
            assert "anomaly_label" in results_df.columns
            assert "anomaly_score" in results_df.columns
            assert len(results_df) == len(df)
            assert os.path.exists(model_path)
        finally:
            os.unlink(model_path)