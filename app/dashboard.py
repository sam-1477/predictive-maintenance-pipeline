"""
Streamlit dashboard for the FD001 predictive maintenance portfolio demo.

The dashboard reads precomputed pipeline outputs only. It does not train,
retrain, or modify models. The purpose is to communicate machinery health,
RUL prediction, anomaly detection, and maintenance prioritisation concepts
from the NASA C-MAPSS FD001 rotating equipment degradation dataset.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

ASSET_SUMMARY_PATH = OUTPUTS_DIR / "asset_health_summary.csv"
MODEL_METRICS_PATH = OUTPUTS_DIR / "model_metrics.json"
RUL_PREDICTIONS_PATH = OUTPUTS_DIR / "rul_predictions.csv"
ANOMALY_RESULTS_PATH = OUTPUTS_DIR / "anomaly_results.csv"

REQUIRED_INPUT_FILES = [
    ASSET_SUMMARY_PATH,
    MODEL_METRICS_PATH,
    RUL_PREDICTIONS_PATH,
]

HEALTH_ORDER = ["Normal", "Watch", "Critical"]
ANOMALY_ORDER = ["Normal", "Anomaly"]


@st.cache_data
def load_csv(path: Path) -> pd.DataFrame:
    """Load a CSV dashboard input from disk."""
    return pd.read_csv(path)


@st.cache_data
def load_json(path: Path) -> dict:
    """Load a JSON dashboard input from disk."""
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def require_dashboard_inputs() -> None:
    """Stop the dashboard early if any expected output artifact is missing."""
    missing_files = [
        str(path.relative_to(PROJECT_ROOT))
        for path in REQUIRED_INPUT_FILES
        if not path.exists()
    ]
    if missing_files:
        st.error("The dashboard needs these pipeline output files before it can run:")
        st.code("\n".join(missing_files))
        st.stop()


def load_optional_anomaly_results() -> pd.DataFrame:
    """Load cycle-level anomaly results when that optional output exists."""
    if ANOMALY_RESULTS_PATH.exists():
        return load_csv(ANOMALY_RESULTS_PATH)
    return pd.DataFrame()


def metric_value(value: object, decimals: int = 1) -> str:
    """Format numeric KPI values for Streamlit metric cards."""
    if value is None:
        return "n/a"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if pd.isna(number):
        return "n/a"
    if number.is_integer():
        return f"{int(number):,}"
    return f"{number:,.{decimals}f}"


def get_test_metrics(metrics: dict) -> dict:
    """Return the preferred model metrics block for dashboard display."""
    test_metrics = metrics.get("test_metrics")
    if isinstance(test_metrics, dict):
        return test_metrics
    return metrics


def count_label(df: pd.DataFrame, column: str, label: str) -> int:
    """Count a label only when the source column exists."""
    if column not in df.columns:
        return 0
    return int((df[column] == label).sum())


def first_existing_column(columns: Iterable[str], candidates: Iterable[str]) -> str | None:
    """Find the first candidate column that exists in a DataFrame."""
    column_set = set(columns)
    for candidate in candidates:
        if candidate in column_set:
            return candidate
    return None


def build_count_frame(df: pd.DataFrame, column: str, order: list[str]) -> pd.DataFrame:
    """Create an ordered count table for Streamlit bar charts."""
    if column not in df.columns:
        return pd.DataFrame({"count": []})
    counts = df[column].value_counts().reindex(order, fill_value=0)
    return counts.rename_axis(column).reset_index(name="count").set_index(column)


def build_rul_distribution(values: pd.Series) -> pd.DataFrame:
    """Bin predicted RUL values into maintenance-friendly cycle ranges."""
    numeric_values = pd.to_numeric(values, errors="coerce").dropna()
    if numeric_values.empty:
        return pd.DataFrame({"count": []})

    bins = [0, 25, 50, 75, 100, 125, float("inf")]
    labels = ["0-25", "26-50", "51-75", "76-100", "101-125", "126+"]
    binned = pd.cut(
        numeric_values.clip(lower=0),
        bins=bins,
        labels=labels,
        include_lowest=True,
        right=True,
    )
    counts = binned.value_counts().reindex(labels, fill_value=0)
    return counts.rename_axis("predicted_RUL_range").reset_index(name="count").set_index(
        "predicted_RUL_range"
    )


def add_display_priority(df: pd.DataFrame) -> pd.DataFrame:
    """Add a readable maintenance priority column when only health priority exists."""
    output = df.copy()
    if "maintenance_priority" in output.columns:
        return output

    if "health_priority" in output.columns:
        priority_map = {
            1: "Priority 1",
            2: "Priority 2",
            3: "Priority 3",
        }
        numeric_priority = pd.to_numeric(output["health_priority"], errors="coerce")
        output["maintenance_priority"] = numeric_priority.map(priority_map).fillna("Review")
        return output

    if "health_status" in output.columns:
        status_map = {
            "Critical": "Priority 1",
            "Watch": "Priority 2",
            "Normal": "Priority 3",
        }
        output["maintenance_priority"] = output["health_status"].map(status_map).fillna("Review")

    return output


def priority_table(df: pd.DataFrame) -> pd.DataFrame:
    """Sort assets into a practical maintenance review order."""
    table = add_display_priority(df)
    sort_frame = table.copy()

    if "health_priority" in sort_frame.columns:
        sort_frame["_priority_rank"] = pd.to_numeric(
            sort_frame["health_priority"],
            errors="coerce",
        ).fillna(99)
    elif "health_status" in sort_frame.columns:
        sort_frame["_priority_rank"] = sort_frame["health_status"].map(
            {"Critical": 1, "Watch": 2, "Normal": 3}
        ).fillna(99)
    else:
        sort_frame["_priority_rank"] = 99

    if "anomaly_label" in sort_frame.columns:
        sort_frame["_anomaly_rank"] = (sort_frame["anomaly_label"] == "Anomaly").astype(int)
    else:
        sort_frame["_anomaly_rank"] = 0

    rul_column = first_existing_column(sort_frame.columns, ["predicted_RUL", "RUL"])
    if rul_column:
        sort_frame["_rul_rank"] = pd.to_numeric(sort_frame[rul_column], errors="coerce").fillna(
            float("inf")
        )
    else:
        sort_frame["_rul_rank"] = float("inf")

    sort_frame = sort_frame.sort_values(
        by=["_priority_rank", "_anomaly_rank", "_rul_rank"],
        ascending=[True, False, True],
    )

    display_columns = [
        "unit_number",
        "health_status",
        "maintenance_priority",
        "predicted_RUL",
        "anomaly_label",
        "anomaly_score",
        "maintenance_interpretation",
    ]
    available_columns = [column for column in display_columns if column in sort_frame.columns]
    return sort_frame[available_columns].head(10)


def render_kpis(asset_summary: pd.DataFrame, metrics: dict) -> None:
    """Render top-level operations and model performance KPI cards."""
    total_assets = (
        asset_summary["unit_number"].nunique()
        if "unit_number" in asset_summary.columns
        else len(asset_summary)
    )
    anomaly_count = count_label(asset_summary, "anomaly_label", "Anomaly")

    avg_predicted_rul = None
    if "predicted_RUL" in asset_summary.columns:
        avg_predicted_rul = pd.to_numeric(asset_summary["predicted_RUL"], errors="coerce").mean()

    test_metrics = get_test_metrics(metrics)

    st.subheader("Fleet KPIs")
    fleet_cols = st.columns(5)
    fleet_cols[0].metric("Total Assets", metric_value(total_assets))
    fleet_cols[1].metric("Normal Assets", metric_value(count_label(asset_summary, "health_status", "Normal")))
    fleet_cols[2].metric("Watch Assets", metric_value(count_label(asset_summary, "health_status", "Watch")))
    fleet_cols[3].metric(
        "Critical Assets",
        metric_value(count_label(asset_summary, "health_status", "Critical")),
    )
    fleet_cols[4].metric("Anomalies", metric_value(anomaly_count))

    model_cols = st.columns(4)
    model_cols[0].metric("Average Predicted RUL", metric_value(avg_predicted_rul))
    model_cols[1].metric("Model MAE", metric_value(test_metrics.get("mae"), decimals=2))
    model_cols[2].metric("Model RMSE", metric_value(test_metrics.get("rmse"), decimals=2))
    model_cols[3].metric("Model R2", metric_value(test_metrics.get("r2"), decimals=3))


def render_asset_health(asset_summary: pd.DataFrame) -> None:
    """Render the asset health table and health status count chart."""
    st.subheader("Asset Health Overview")
    st.caption(
        "This dashboard uses a representative operating snapshot from the full "
        "run-to-failure dataset, selecting an operating point around 65% of each "
        "unit's life. At that snapshot, it is acceptable for the dashboard to show "
        "Watch/Normal assets and no Critical/Anomaly assets; later-life snapshots "
        "or a different snapshot strategy may surface Critical/Anomaly cases."
    )
    st.dataframe(asset_summary, use_container_width=True, hide_index=True)

    st.subheader("Health Status Chart")
    health_counts = build_count_frame(asset_summary, "health_status", HEALTH_ORDER)
    if health_counts.empty:
        st.info("Health status data is not available in the asset summary file.")
    else:
        st.bar_chart(health_counts)


def render_anomaly_overview(asset_summary: pd.DataFrame, anomaly_results: pd.DataFrame) -> None:
    """Render Normal vs Anomaly counts from optional anomaly outputs."""
    st.subheader("Anomaly Overview")

    if "anomaly_label" in anomaly_results.columns:
        chart_source = anomaly_results
    else:
        chart_source = asset_summary
        if "anomaly_label" in asset_summary.columns and not ANOMALY_RESULTS_PATH.exists():
            st.caption(
                "Cycle-level anomaly results are not available, so this chart uses "
                "snapshot anomaly labels from the asset health summary."
            )

    anomaly_counts = build_count_frame(chart_source, "anomaly_label", ANOMALY_ORDER)
    if anomaly_counts.empty:
        st.info("Anomaly labels are not available in the dashboard input files.")
    else:
        st.bar_chart(anomaly_counts)


def render_rul_view(asset_summary: pd.DataFrame, rul_predictions: pd.DataFrame) -> None:
    """Render predicted RUL distribution and lowest-RUL asset table."""
    st.subheader("RUL Prediction View")

    prediction_column = first_existing_column(
        rul_predictions.columns,
        ["RUL_predicted", "predicted_RUL"],
    )
    if prediction_column is None and "predicted_RUL" in asset_summary.columns:
        distribution_values = asset_summary["predicted_RUL"]
    elif prediction_column is not None:
        distribution_values = rul_predictions[prediction_column]
    else:
        distribution_values = pd.Series(dtype=float)

    rul_distribution = build_rul_distribution(distribution_values)
    if rul_distribution.empty:
        st.info("Predicted RUL values are not available for charting.")
    else:
        st.bar_chart(rul_distribution)

    st.markdown("**Lowest Predicted RUL Assets**")
    rul_column = first_existing_column(asset_summary.columns, ["predicted_RUL", "RUL"])
    if rul_column is None:
        st.info("No asset-level RUL column is available.")
        return

    table_columns = [
        "unit_number",
        "time_in_cycles",
        "health_status",
        rul_column,
        "anomaly_label",
        "maintenance_interpretation",
    ]
    available_columns = [column for column in table_columns if column in asset_summary.columns]
    low_rul_assets = asset_summary.sort_values(by=rul_column, ascending=True)[available_columns].head(10)
    st.dataframe(low_rul_assets, use_container_width=True, hide_index=True)


def render_priority_table(asset_summary: pd.DataFrame) -> None:
    """Render the top 10 maintenance priorities."""
    st.subheader("Priority Maintenance Table")
    table = priority_table(asset_summary)
    if table.empty:
        st.info("No maintenance priority data is available.")
    else:
        st.dataframe(table, use_container_width=True, hide_index=True)


def render_engineering_interpretation() -> None:
    """Render concise engineering interpretation guidance."""
    st.subheader("Engineering Interpretation")
    st.markdown(
        """
- **Critical** means low remaining useful life and needs priority review.
- **Watch** means degradation should be monitored.
- **Normal** means no urgent action based on current model output.
- **Anomaly** means the sensor pattern differs from expected behavior.
        """.strip()
    )


def main() -> None:
    """Run the Streamlit dashboard."""
    st.set_page_config(
        page_title="Operations Technical Predictive Maintenance Dashboard",
        layout="wide",
    )

    require_dashboard_inputs()

    asset_summary = load_csv(ASSET_SUMMARY_PATH)
    metrics = load_json(MODEL_METRICS_PATH)
    rul_predictions = load_csv(RUL_PREDICTIONS_PATH)
    anomaly_results = load_optional_anomaly_results()

    st.title("Operations Technical Predictive Maintenance Dashboard")
    st.write(
        "This dashboard uses NASA C-MAPSS FD001 engine degradation data to demonstrate "
        "predictive maintenance concepts for rotating equipment, including process "
        "surveillance, machinery health monitoring, reliability engineering, maintenance "
        "prioritisation, and sensor-based condition monitoring."
    )

    render_kpis(asset_summary, metrics)
    render_asset_health(asset_summary)
    render_anomaly_overview(asset_summary, anomaly_results)
    render_rul_view(asset_summary, rul_predictions)
    render_priority_table(asset_summary)
    render_engineering_interpretation()


if __name__ == "__main__":
    main()
