"""
Tests for the Streamlit dashboard input files.

These checks keep dashboard testing lightweight: they verify that the
precomputed CSV and JSON outputs needed by the read-only dashboard exist and
can be loaded. Browser-level Streamlit testing is intentionally out of scope.
"""

import json
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

REQUIRED_DASHBOARD_INPUTS = [
    OUTPUTS_DIR / "asset_health_summary.csv",
    OUTPUTS_DIR / "model_metrics.json",
    OUTPUTS_DIR / "rul_predictions.csv",
]

OPTIONAL_ANOMALY_OUTPUT = OUTPUTS_DIR / "anomaly_results.csv"


def test_required_dashboard_input_files_exist():
    """All dashboard input artifacts should exist before Streamlit is launched."""
    missing_files = [path for path in REQUIRED_DASHBOARD_INPUTS if not path.exists()]
    assert missing_files == []


def test_asset_health_summary_loads_with_required_columns():
    """The asset summary should contain the core columns used by the dashboard."""
    summary_path = OUTPUTS_DIR / "asset_health_summary.csv"
    summary = pd.read_csv(summary_path)

    assert not summary.empty

    required_columns = {
        "unit_number",
        "health_status",
        "anomaly_label",
        "maintenance_interpretation",
    }
    assert required_columns.issubset(summary.columns)

    optional_numeric_columns = ["predicted_RUL", "anomaly_score", "health_priority"]
    for column in optional_numeric_columns:
        if column in summary.columns:
            numeric_values = pd.to_numeric(summary[column], errors="coerce")
            assert numeric_values.notna().any()


def test_model_metrics_json_can_be_read():
    """Model metrics should be valid JSON with readable metric values."""
    metrics_path = OUTPUTS_DIR / "model_metrics.json"
    with metrics_path.open("r", encoding="utf-8") as file:
        metrics = json.load(file)

    assert isinstance(metrics, dict)

    metric_block = metrics.get("test_metrics", metrics)
    assert isinstance(metric_block, dict)

    for metric_name in ["mae", "rmse", "r2"]:
        if metric_name in metric_block:
            assert isinstance(metric_block[metric_name], (int, float))


def test_prediction_output_loads_and_optional_anomaly_output_is_valid():
    """Prediction output is required; anomaly output is optional but validated when present."""
    predictions = pd.read_csv(OUTPUTS_DIR / "rul_predictions.csv")

    assert not predictions.empty
    assert {"RUL_predicted"}.issubset(predictions.columns)

    if OPTIONAL_ANOMALY_OUTPUT.exists():
        anomalies = pd.read_csv(OPTIONAL_ANOMALY_OUTPUT)
        assert not anomalies.empty
        assert {"anomaly_label", "anomaly_score"}.issubset(anomalies.columns)
