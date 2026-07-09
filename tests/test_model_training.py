"""
Tests for src/model_training.py — feature selection, unit-based split,
model training, and artifact saving.

All tests use small synthetic DataFrames.  The full NASA dataset is NOT required.
"""

import os
import tempfile

import joblib
import numpy as np
import pandas as pd
import pytest

from src.model_training import (
    run_training_pipeline,
    save_model,
    select_feature_columns,
    split_by_unit,
    train_rul_model,
)


# ---------------------------------------------------------------------------
# Helper: build a small feature DataFrame
# ---------------------------------------------------------------------------


def _make_feature_df(
    n_units: int = 4,
    cycles_per_unit: int = 20,
    seed: int = 42,
) -> pd.DataFrame:
    """Build a synthetic feature DataFrame with RUL labels."""
    rng = np.random.default_rng(seed)
    rows = []

    for u in range(1, n_units + 1):
        for c in range(1, cycles_per_unit + 1):
            row = {
                "unit_number": u,
                "time_in_cycles": c,
                "op_setting_1": 10.0,
                "op_setting_2": 0.25,
                "op_setting_3": 100.0,
                "sensor_1": 500.0 + rng.normal(0, 5),
                "sensor_2": 600.0 + rng.normal(0, 3),
                "sensor_3": 700.0 + rng.normal(0, 2),
                "cycle_progress": c / cycles_per_unit,
                "health_status": "Normal",
                "health_priority": 3,
            }
            rows.append(row)

    df = pd.DataFrame(rows)

    # Add RUL as a target — roughly linear degradation
    max_cycle = df.groupby("unit_number")["time_in_cycles"].transform("max")
    df["RUL"] = (max_cycle - df["time_in_cycles"]).clip(upper=125)

    return df


# ---------------------------------------------------------------------------
# select_feature_columns
# ---------------------------------------------------------------------------


class TestSelectFeatureColumns:
    def test_excludes_metadata_and_target(self):
        df = _make_feature_df()
        cols = select_feature_columns(df)
        assert "unit_number" not in cols
        assert "time_in_cycles" not in cols
        assert "RUL" not in cols
        assert "health_status" not in cols
        assert "health_priority" not in cols

    def test_includes_sensor_and_op_cols(self):
        df = _make_feature_df()
        cols = select_feature_columns(df)
        for expected in ["op_setting_1", "sensor_1", "sensor_2", "cycle_progress"]:
            assert expected in cols, f"Missing: {expected}"


# ---------------------------------------------------------------------------
# split_by_unit
# ---------------------------------------------------------------------------


class TestSplitByUnit:
    def test_no_unit_leakage(self):
        """A unit should appear entirely in train OR test, never both."""
        df = _make_feature_df(n_units=10, cycles_per_unit=5)
        train_df, test_df = split_by_unit(df, train_ratio=0.8, random_state=42)

        train_units = set(train_df["unit_number"])
        test_units = set(test_df["unit_number"])
        assert len(train_units & test_units) == 0, "Unit leakage detected!"

    def test_train_test_covers_all_units(self):
        df = _make_feature_df(n_units=6, cycles_per_unit=5)
        train_df, test_df = split_by_unit(df, train_ratio=0.7, random_state=42)

        all_units = set(df["unit_number"])
        recovered = set(train_df["unit_number"]) | set(test_df["unit_number"])
        assert all_units == recovered

    def test_respects_random_state(self):
        df = _make_feature_df(n_units=10, cycles_per_unit=3)
        train1, _ = split_by_unit(df, train_ratio=0.5, random_state=42)
        train2, _ = split_by_unit(df, train_ratio=0.5, random_state=42)
        assert train1["unit_number"].tolist() == train2["unit_number"].tolist()


# ---------------------------------------------------------------------------
# train_rul_model
# ---------------------------------------------------------------------------


class TestTrainRulModel:
    def test_trains_and_predicts(self):
        df = _make_feature_df(n_units=8, cycles_per_unit=10)
        cols = [c for c in df.columns if c not in ("unit_number", "time_in_cycles", "RUL", "health_status", "health_priority")]
        X = df[cols].values.astype(np.float64)
        y = df["RUL"].values.astype(np.float64)

        model = train_rul_model(X, y)
        preds = model.predict(X)

        assert len(preds) == len(y)
        assert preds.shape == y.shape
        # Predictions should correlate positively with true RUL
        assert np.corrcoef(preds, y)[0, 1] > 0.5  # basic sanity


# ---------------------------------------------------------------------------
# save_model
# ---------------------------------------------------------------------------


class TestSaveModel:
    def test_saves_and_loads(self):
        df = _make_feature_df(n_units=4, cycles_per_unit=10)
        cols = [c for c in df.columns if c not in ("unit_number", "time_in_cycles", "RUL", "health_status", "health_priority")]
        X = df[cols].values.astype(np.float64)
        y = df["RUL"].values.astype(np.float64)
        model = train_rul_model(X, y)

        with tempfile.NamedTemporaryFile(suffix=".joblib", delete=False) as tmp:
            tmp_path = tmp.name

        try:
            save_model(model, model_path=tmp_path)
            loaded = joblib.load(tmp_path)
            preds_orig = model.predict(X[:5])
            preds_loaded = loaded.predict(X[:5])
            assert np.allclose(preds_orig, preds_loaded)
        finally:
            os.unlink(tmp_path)


# ---------------------------------------------------------------------------
# run_training_pipeline (integration)
# ---------------------------------------------------------------------------


class TestRunTrainingPipeline:
    def test_returns_all_outputs(self):
        df = _make_feature_df(n_units=6, cycles_per_unit=10)

        with tempfile.NamedTemporaryFile(suffix=".joblib", delete=False) as tmp:
            model_path = tmp.name

        try:
            model, X_test, y_test, y_train, train_df, cols = run_training_pipeline(
                df, model_path=model_path, train_ratio=0.7
            )
            assert X_test.shape[1] == len(cols)
            assert len(y_train) > 0
            assert len(y_test) > 0
            assert os.path.exists(model_path)
        finally:
            os.unlink(model_path)