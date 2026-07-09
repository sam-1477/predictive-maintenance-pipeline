"""
Tests for src/model_evaluation.py — predictions, metrics, JSON/CSV output.

All tests use small synthetic data.  The full NASA dataset is NOT required.
"""

import json
import os
import tempfile

import numpy as np
import pandas as pd
import pytest

from src.model_evaluation import (
    compute_metrics,
    create_evaluation_summary,
    generate_predictions,
    save_metrics,
    save_predictions,
)


# ---------------------------------------------------------------------------
# Helper: minimal mock model that returns synthetic predictions
# ---------------------------------------------------------------------------


class _MockModel:
    """A mock regressor that returns predictions close to the true values."""

    def predict(self, X):
        # Return the first column with small noise (simulates reasonable model)
        rng = np.random.default_rng(42)
        return X[:, 0] + rng.normal(0, 3, size=len(X))


# ---------------------------------------------------------------------------
# generate_predictions
# ---------------------------------------------------------------------------


class TestGeneratePredictions:
    def test_returns_correct_shape(self):
        model = _MockModel()
        X = np.array([[10.0, 5.0], [20.0, 8.0], [30.0, 12.0]])
        preds = generate_predictions(model, X)
        assert preds.shape == (3,)


# ---------------------------------------------------------------------------
# compute_metrics
# ---------------------------------------------------------------------------


class TestComputeMetrics:
    def test_perfect_predictions(self):
        y = np.array([100.0, 80.0, 50.0, 30.0, 10.0])
        metrics = compute_metrics(y, y)
        assert metrics["mae"] == 0.0
        assert metrics["rmse"] == 0.0
        assert metrics["r2"] == 1.0
        assert metrics["n_samples"] == 5

    def test_imperfect_predictions(self):
        y_true = np.array([100.0, 50.0, 0.0])
        y_pred = np.array([110.0, 45.0, 5.0])  # off by ~5-10
        metrics = compute_metrics(y_true, y_pred)
        assert metrics["mae"] > 0
        assert metrics["rmse"] > 0
        assert metrics["r2"] < 1.0
        # Should still be reasonably high (errors are small relative to range)
        assert 0.9 < metrics["r2"] < 1.0


# ---------------------------------------------------------------------------
# create_evaluation_summary
# ---------------------------------------------------------------------------


class TestCreateEvaluationSummary:
    def test_includes_metrics_and_interpretation(self):
        y_true = np.array([100.0, 50.0, 0.0])
        y_pred = np.array([105.0, 48.0, 2.0])
        train_m = compute_metrics(y_true, y_pred)
        test_m = compute_metrics(y_true, y_pred)

        summary = create_evaluation_summary(
            y_true, y_pred, train_metrics=train_m, test_metrics=test_m
        )
        assert "test_metrics" in summary
        assert "train_metrics" in summary
        assert "interpretation" in summary
        assert "R²" in summary["interpretation"]
        assert isinstance(summary["interpretation"], str)

    def test_auto_computes_test_metrics(self):
        y_true = np.array([100.0, 50.0, 0.0])
        y_pred = np.array([105.0, 48.0, 2.0])
        summary = create_evaluation_summary(y_true, y_pred)
        assert "test_metrics" in summary
        assert summary["test_metrics"]["n_samples"] == 3


# ---------------------------------------------------------------------------
# save_metrics
# ---------------------------------------------------------------------------


class TestSaveMetrics:
    def test_saves_valid_json(self):
        summary = {
            "test_metrics": {"mae": 5.0, "rmse": 6.5, "r2": 0.85, "n_samples": 100},
            "interpretation": "Test interpretation.",
        }
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
            tmp_path = tmp.name

        try:
            save_metrics(summary, metrics_path=tmp_path)
            assert os.path.exists(tmp_path)

            with open(tmp_path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            assert loaded["test_metrics"]["r2"] == 0.85
            assert loaded["interpretation"] == "Test interpretation."
        finally:
            os.unlink(tmp_path)


# ---------------------------------------------------------------------------
# save_predictions
# ---------------------------------------------------------------------------


class TestSavePredictions:
    def test_saves_csv_with_required_columns(self):
        y_true = np.array([100.0, 50.0, 0.0])
        y_pred = np.array([105.0, 48.0, 2.0])

        with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as tmp:
            tmp_path = tmp.name

        try:
            save_predictions(y_true, y_pred, predictions_path=tmp_path)
            assert os.path.exists(tmp_path)

            df = pd.read_csv(tmp_path)
            for col in ["RUL_true", "RUL_predicted", "error", "abs_error"]:
                assert col in df.columns
            assert len(df) == 3
        finally:
            os.unlink(tmp_path)