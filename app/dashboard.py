"""
Streamlit dashboard for the FD001 predictive maintenance portfolio demo.

The dashboard reads precomputed pipeline outputs only. It does not train,
retrain, or modify models. The purpose is to communicate machinery health,
RUL prediction, anomaly detection, and maintenance prioritisation concepts
from the NASA C-MAPSS FD001 rotating equipment degradation dataset.
"""

from __future__ import annotations

import json
from html import escape
from pathlib import Path
from typing import Iterable

import pandas as pd
import plotly.express as px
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

COLOR_PRIMARY_RED = "#D71920"
COLOR_DEEP_NAVY = "#002F6C"
COLOR_DARK_NAVY = "#001F3F"
COLOR_DARK_TEXT = "#1F2937"
COLOR_LIGHT_BACKGROUND = "#F3F6FA"
COLOR_CARD_BACKGROUND = "#FFFFFF"
COLOR_BORDER = "#D9E2EC"
COLOR_WARNING = "#F59E0B"
COLOR_NORMAL = "#16A34A"

HEALTH_COLOR_MAP = {
    "Normal": COLOR_NORMAL,
    "Watch": COLOR_WARNING,
    "Critical": COLOR_PRIMARY_RED,
}
ANOMALY_COLOR_MAP = {
    "Normal": COLOR_DEEP_NAVY,
    "Anomaly": COLOR_PRIMARY_RED,
}
RUL_COLOR = COLOR_DEEP_NAVY


def apply_custom_theme() -> None:
    """Apply the professional red, navy, and white dashboard theme."""
    st.markdown(
        f"""
<style>
    :root {{
        --pm-red: {COLOR_PRIMARY_RED};
        --pm-navy: {COLOR_DEEP_NAVY};
        --pm-dark-navy: {COLOR_DARK_NAVY};
        --pm-text: {COLOR_DARK_TEXT};
        --pm-bg: {COLOR_LIGHT_BACKGROUND};
        --pm-card: {COLOR_CARD_BACKGROUND};
        --pm-border: {COLOR_BORDER};
        --pm-warning: {COLOR_WARNING};
        --pm-normal: {COLOR_NORMAL};
    }}

    .stApp {{
        background: var(--pm-bg);
        color: var(--pm-text);
    }}

    [data-testid="stAppViewContainer"] > .main {{
        background:
            linear-gradient(180deg, rgba(0, 31, 63, 0.05) 0%, rgba(0, 47, 108, 0.02) 280px, var(--pm-bg) 520px),
            var(--pm-bg);
    }}

    [data-testid="stHeader"] {{
        background: transparent;
    }}

    .block-container {{
        padding-top: 1.4rem;
        padding-bottom: 3rem;
        max-width: 1320px;
    }}

    .dashboard-hero {{
        background:
            linear-gradient(135deg, rgba(0, 31, 63, 0.98) 0%, rgba(0, 47, 108, 0.98) 68%, rgba(0, 31, 63, 0.98) 100%);
        border: 1px solid rgba(255, 255, 255, 0.14);
        border-radius: 10px;
        box-shadow: 0 22px 42px rgba(0, 31, 63, 0.28);
        margin-bottom: 1.15rem;
        overflow: hidden;
        padding: 2.25rem 2.35rem 2rem;
        position: relative;
    }}

    .dashboard-hero::before {{
        background: var(--pm-red);
        content: "";
        height: 8px;
        left: 0;
        position: absolute;
        right: 0;
        top: 0;
    }}

    .dashboard-hero::after {{
        background: var(--pm-red);
        bottom: 1.6rem;
        content: "";
        left: 0;
        position: absolute;
        top: 2rem;
        width: 8px;
    }}

    .dashboard-kicker {{
        color: #ffffff;
        font-size: 0.78rem;
        font-weight: 800;
        letter-spacing: 0.08em;
        opacity: 0.92;
        text-transform: uppercase;
        margin-bottom: 0.55rem;
    }}

    .dashboard-title,
    .dashboard-hero h1,
    .hero-title {{
        color: #FFD700 !important;
    }}

    .dashboard-title {{
        font-size: 2.35rem;
        font-weight: 800;
        letter-spacing: 0;
        line-height: 1.14;
        margin: 0;
        max-width: 1000px;
    }}

    .dashboard-subtitle {{
        color: #e6eef7;
        font-size: 1.03rem;
        font-weight: 650;
        margin-top: 0.75rem;
    }}

    .dashboard-banner-note {{
        background: rgba(255, 255, 255, 0.10);
        border: 1px solid rgba(255, 255, 255, 0.18);
        border-left: 4px solid var(--pm-red);
        border-radius: 8px;
        color: #ffffff;
        display: inline-block;
        font-size: 0.88rem;
        font-weight: 700;
        margin-top: 1.2rem;
        padding: 0.55rem 0.75rem;
    }}

    .dashboard-note {{
        background: #ffffff;
        border: 1px solid var(--pm-border);
        border-left: 7px solid var(--pm-red);
        border-radius: 8px;
        box-shadow: 0 10px 24px rgba(0, 31, 63, 0.10);
        color: var(--pm-dark-navy);
        font-size: 0.98rem;
        font-weight: 600;
        line-height: 1.5;
        margin: 0.95rem 0 1.55rem;
        padding: 1rem 1.15rem;
    }}

    .section-heading {{
        align-items: center;
        background: #ffffff;
        border: 1px solid var(--pm-border);
        border-left: 7px solid var(--pm-red);
        border-radius: 8px;
        box-shadow: 0 8px 18px rgba(0, 31, 63, 0.07);
        display: flex;
        gap: 0.65rem;
        margin: 1.85rem 0 0.8rem;
        padding: 0.72rem 0.95rem;
    }}

    .section-accent {{
        background: linear-gradient(180deg, var(--pm-red), #a90f16);
        border-radius: 2px;
        height: 1.6rem;
        width: 0.28rem;
    }}

    .section-title {{
        color: var(--pm-dark-navy);
        font-size: 1.22rem;
        font-weight: 800;
        letter-spacing: 0;
        margin: 0;
    }}

    .section-description {{
        color: #334155;
        font-size: 0.94rem;
        font-weight: 550;
        margin: -0.25rem 0 1rem 1rem;
    }}

    .kpi-card {{
        background: var(--pm-card);
        border: 1px solid var(--pm-border);
        border-left: 7px solid var(--kpi-accent);
        border-radius: 10px;
        box-shadow: 0 12px 24px rgba(0, 31, 63, 0.12);
        margin-bottom: 0.85rem;
        min-height: 126px;
        overflow: hidden;
        padding: 1.05rem 1.1rem 1rem;
        position: relative;
    }}

    .kpi-card::before {{
        background: linear-gradient(90deg, var(--kpi-accent), rgba(0, 47, 108, 0.12));
        content: "";
        height: 5px;
        left: 0;
        position: absolute;
        right: 0;
        top: 0;
    }}

    .kpi-label {{
        color: var(--pm-navy);
        font-size: 0.78rem;
        font-weight: 800;
        letter-spacing: 0.055em;
        line-height: 1.25;
        margin-bottom: 0.65rem;
        text-transform: uppercase;
    }}

    .kpi-value {{
        color: var(--pm-dark-navy);
        font-size: 2.05rem;
        font-weight: 800;
        line-height: 1.1;
    }}

    .table-caption {{
        background: #ffffff;
        border: 1px solid var(--pm-border);
        border-left: 5px solid var(--pm-navy);
        border-radius: 8px;
        color: #334155;
        font-size: 0.93rem;
        font-weight: 650;
        margin: 0.2rem 0 0.55rem;
        padding: 0.72rem 0.85rem;
    }}

    .st-key-dashboard-chart-card {{
        background: #ffffff;
        border: 1px solid var(--pm-border);
        border-radius: 10px;
        box-shadow: 0 12px 24px rgba(0, 31, 63, 0.09);
        padding: 0.9rem;
    }}

    div[data-testid="stVerticalBlockBorderWrapper"] {{
        background: #ffffff;
        border-color: var(--pm-border);
        border-radius: 10px;
        box-shadow: 0 12px 24px rgba(0, 31, 63, 0.09);
    }}

    .portfolio-table-card {{
        background: #FFFFFF;
        border: 1px solid #D9E2EC;
        border-radius: 10px;
        box-shadow: 0 12px 24px rgba(0, 31, 63, 0.09);
        margin: 0.25rem 0 1.25rem;
        overflow: hidden;
        padding: 0.85rem;
    }}

    .portfolio-table-scroll {{
        max-width: 100%;
        overflow-x: auto;
    }}

    .portfolio-table {{
        background: #FFFFFF;
        border-collapse: collapse;
        color: #1F2937;
        font-family: Arial, sans-serif;
        font-size: 15px;
        min-width: 760px;
        table-layout: auto;
        width: 100%;
    }}

    .portfolio-table-header {{
        background: #002F6C;
        border-bottom: 3px solid #D71920;
        color: #FFFFFF;
        font-size: 16px;
        font-weight: 700;
        padding: 12px 14px;
        position: sticky;
        text-align: left;
        top: 0;
        white-space: nowrap;
        z-index: 1;
    }}

    .portfolio-table-cell {{
        background: #FFFFFF;
        border-bottom: 1px solid #E5E7EB;
        color: #1F2937;
        font-size: 15px;
        line-height: 1.35;
        padding: 10px 14px;
        text-align: left;
        vertical-align: top;
        white-space: nowrap;
    }}

    .portfolio-table tbody tr:nth-child(even) .portfolio-table-cell {{
        background: #F8FAFC;
    }}

    .portfolio-table tbody tr:hover .portfolio-table-cell {{
        background: #EEF2F7;
    }}

    .portfolio-table-maintenance-cell {{
        line-height: 1.4;
        max-width: 520px;
        min-width: 260px;
        overflow-wrap: anywhere;
        white-space: normal;
    }}

    [data-testid="stPlotlyChart"] {{
        background: #ffffff;
        border-radius: 8px;
    }}

    div[data-testid="stAlert"] {{
        border-radius: 8px;
    }}

    .engineering-card {{
        background: #ffffff;
        border: 1px solid var(--pm-border);
        border-left: 7px solid var(--pm-navy);
        border-radius: 10px;
        box-shadow: 0 12px 24px rgba(0, 31, 63, 0.09);
        color: var(--pm-dark-navy);
        padding: 1rem 1.15rem;
    }}

    .engineering-card ul {{
        margin-bottom: 0;
        margin-top: 0;
        padding-left: 1.25rem;
    }}

    .engineering-card li {{
        margin: 0.35rem 0;
    }}
</style>
        """.strip(),
        unsafe_allow_html=True,
    )


def render_header() -> None:
    """Render the dashboard title banner and portfolio note."""
    st.markdown(
        """
<div class="dashboard-hero">
    <h1 class="dashboard-title" style="color: #FFD700 !important;">Operations Technical Predictive Maintenance Dashboard</h1>
    <div class="dashboard-subtitle">
        NASA C-MAPSS FD001 | Rotating Equipment Health Monitoring | Portfolio Demonstration
    </div>
    <div class="dashboard-banner-note">Public dataset demonstration - not an industrial deployment</div>
</div>
<div class="dashboard-note">
    This dashboard uses a representative operating snapshot from the full run-to-failure dataset.
    It is designed as a portfolio demonstration, not a validated industrial deployment.
</div>
        """.strip(),
        unsafe_allow_html=True,
    )


def render_section_header(title: str, description: str | None = None) -> None:
    """Render a consistent section heading."""
    description_markup = ""
    if description:
        description_markup = f'<p class="section-description">{escape(description)}</p>'

    st.markdown(
        f"""
<div class="section-heading">
    <div class="section-accent"></div>
    <h2 class="section-title">{escape(title)}</h2>
</div>
{description_markup}
        """.strip(),
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, accent_color: str = COLOR_DEEP_NAVY) -> None:
    """Render one KPI as a styled card."""
    st.markdown(
        f"""
<div class="kpi-card" style="--kpi-accent: {accent_color};">
    <div class="kpi-label">{escape(label)}</div>
    <div class="kpi-value">{escape(value)}</div>
</div>
        """.strip(),
        unsafe_allow_html=True,
    )


def render_table_caption(text: str) -> None:
    """Render a short explanatory caption above a table."""
    st.markdown(
        f'<div class="table-caption">{escape(text)}</div>',
        unsafe_allow_html=True,
    )


def render_professional_table(df: pd.DataFrame, table_class: str = "professional-table") -> None:
    """Render a screenshot-ready HTML table with escaped dashboard data."""
    display_df = df.copy()
    column_labels = {
        "unit_number": "Unit Number",
        "time_in_cycles": "Time in Cycles",
        "RUL": "RUL",
        "predicted_RUL": "Predicted RUL",
        "health_status": "Health Status",
        "health_priority": "Health Priority",
        "maintenance_priority": "Maintenance Priority",
        "anomaly_label": "Anomaly Label",
        "anomaly_score": "Anomaly Score",
        "maintenance_interpretation": "Maintenance Interpretation",
    }
    display_df.columns = [
        column_labels.get(str(column), str(column).replace("_", " ").title())
        for column in display_df.columns
    ]

    safe_table_class = escape(table_class, quote=True)
    header_html = "".join(
        f'<th class="portfolio-table-header" scope="col">{escape(str(column))}</th>'
        for column in display_df.columns
    )
    body_rows = []
    for row in display_df.itertuples(index=False, name=None):
        cells = []
        for column, value in zip(display_df.columns, row):
            cell_class = "portfolio-table-cell"
            if column == "Maintenance Interpretation":
                cell_class += " portfolio-table-maintenance-cell"
            cell_value = "" if pd.isna(value) else str(value)
            cells.append(
                f'<td class="{cell_class}">{escape(cell_value)}</td>'
            )
        cell_html = "".join(cells)
        body_rows.append(f"<tr>{cell_html}</tr>")

    body_html = "".join(body_rows)
    html = f"""
<div class="portfolio-table-card">
    <div class="portfolio-table-scroll">
        <table class="{safe_table_class} portfolio-table">
            <thead><tr>{header_html}</tr></thead>
            <tbody>{body_html}</tbody>
        </table>
    </div>
</div>
    """.strip()
    st.markdown(html, unsafe_allow_html=True)


def render_count_chart(
    counts: pd.DataFrame,
    label_column: str,
    order: list[str],
    color_map: dict[str, str],
    y_axis_title: str,
    chart_title: str,
) -> None:
    """Render a styled categorical count chart."""
    plot_df = counts.reset_index()
    fig = px.bar(
        plot_df,
        x=label_column,
        y="count",
        color=label_column,
        color_discrete_map=color_map,
        category_orders={label_column: order},
        text="count",
    )
    # Explicit chart readability styling for screenshot-ready portfolio presentation
    fig.update_layout(
        title={
            "text": chart_title,
            "x": 0.5,
            "xanchor": "center",
            "font": {"size": 28, "color": "#002F6C", "family": "Arial Black"},
        }
    )
    fig.update_xaxes(
        title_font={"size": 22, "color": "#1F2937"},
        tickfont={"size": 18, "color": "#1F2937"},
    )
    fig.update_yaxes(
        title_font={"size": 22, "color": "#1F2937"},
        tickfont={"size": 18, "color": "#1F2937"},
    )
    fig.update_traces(
        textfont={"size": 20, "color": "#111827"},
        textposition="outside",
        cliponaxis=False,
        marker_line_width=0,
    )
    fig.update_layout(
        height=380,
        margin=dict(t=90, l=80, r=40, b=80),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        showlegend=False,
        xaxis_title="",
        yaxis_title=y_axis_title,
        font=dict(color="#1F2937", size=18),
    )
    fig.update_yaxes(gridcolor="#EEF2F7", zeroline=False)
    fig.update_xaxes(categoryorder="array", categoryarray=order, showgrid=False)
    with st.container(border=True, key=f"{label_column}_chart_card"):
        st.plotly_chart(fig, use_container_width=True)


def render_rul_distribution_chart(rul_distribution: pd.DataFrame) -> None:
    """Render a styled predicted RUL distribution chart."""
    plot_df = rul_distribution.reset_index()
    fig = px.bar(
        plot_df,
        x="predicted_RUL_range",
        y="count",
        text="count",
        color_discrete_sequence=[RUL_COLOR],
    )
    # Explicit chart readability styling for screenshot-ready portfolio presentation
    fig.update_layout(
        title={
            "text": "Predicted Remaining Useful Life Distribution",
            "x": 0.5,
            "xanchor": "center",
            "font": {"size": 28, "color": "#002F6C", "family": "Arial Black"},
        }
    )
    fig.update_xaxes(
        title_font={"size": 22, "color": "#1F2937"},
        tickfont={"size": 18, "color": "#1F2937"},
    )
    fig.update_yaxes(
        title_font={"size": 22, "color": "#1F2937"},
        tickfont={"size": 18, "color": "#1F2937"},
    )
    fig.update_traces(
        textfont={"size": 20, "color": "#111827"},
        textposition="outside",
        cliponaxis=False,
        marker_line_width=0,
    )
    fig.update_layout(
        height=380,
        margin=dict(t=90, l=80, r=40, b=80),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        showlegend=False,
        xaxis_title="Predicted RUL Range (cycles)",
        yaxis_title="Prediction Count",
        font=dict(color="#1F2937", size=18),
    )
    fig.update_yaxes(gridcolor="#EEF2F7", zeroline=False)
    fig.update_xaxes(showgrid=False)
    with st.container(border=True, key="rul_distribution_chart_card"):
        st.plotly_chart(fig, use_container_width=True)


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

    render_section_header(
        "Fleet KPIs",
        "Snapshot-level health counts and anomaly review indicators.",
    )
    fleet_cols = st.columns(5)
    fleet_kpis = [
        ("Total Assets", metric_value(total_assets), COLOR_DEEP_NAVY),
        (
            "Normal Assets",
            metric_value(count_label(asset_summary, "health_status", "Normal")),
            COLOR_NORMAL,
        ),
        (
            "Watch Assets",
            metric_value(count_label(asset_summary, "health_status", "Watch")),
            COLOR_WARNING,
        ),
        (
            "Critical Assets",
            metric_value(count_label(asset_summary, "health_status", "Critical")),
            COLOR_PRIMARY_RED,
        ),
        ("Anomalies", metric_value(anomaly_count), COLOR_PRIMARY_RED),
    ]
    for column, (label, value, accent_color) in zip(fleet_cols, fleet_kpis):
        with column:
            render_kpi_card(label, value, accent_color)

    render_section_header(
        "Model Performance",
        "Held-out test metrics from the saved training run.",
    )
    model_cols = st.columns(4)
    model_kpis = [
        ("Average Predicted RUL", metric_value(avg_predicted_rul), COLOR_DEEP_NAVY),
        ("Model MAE", metric_value(test_metrics.get("mae"), decimals=2), COLOR_DEEP_NAVY),
        ("Model RMSE", metric_value(test_metrics.get("rmse"), decimals=2), COLOR_PRIMARY_RED),
        ("Model R2", metric_value(test_metrics.get("r2"), decimals=3), COLOR_DEEP_NAVY),
    ]
    for column, (label, value, accent_color) in zip(model_cols, model_kpis):
        with column:
            render_kpi_card(label, value, accent_color)


def render_asset_health(asset_summary: pd.DataFrame) -> None:
    """Render the asset health table and health status count chart."""
    render_section_header(
        "Asset Health Overview",
        "One representative operating point per engine unit.",
    )
    st.caption(
        "This dashboard uses a representative operating snapshot from the full "
        "run-to-failure dataset, selecting an operating point around 65% of each "
        "unit's life. At that snapshot, it is acceptable for the dashboard to show "
        "Watch/Normal assets and no Critical/Anomaly assets; later-life snapshots "
        "or a different snapshot strategy may surface Critical/Anomaly cases."
    )
    render_table_caption(
        "Current representative fleet snapshot with health, RUL, anomaly, and maintenance fields."
    )
    # Render as custom HTML table for screenshot-ready professional headers
    render_professional_table(asset_summary)

    render_section_header("Health Status Chart")
    health_counts = build_count_frame(asset_summary, "health_status", HEALTH_ORDER)
    if health_counts.empty:
        st.info("Health status data is not available in the asset summary file.")
    else:
        render_count_chart(
            health_counts,
            "health_status",
            HEALTH_ORDER,
            HEALTH_COLOR_MAP,
            "Assets",
            "Asset Health Status Distribution",
        )


def render_anomaly_overview(asset_summary: pd.DataFrame, anomaly_results: pd.DataFrame) -> None:
    """Render Normal vs Anomaly counts from optional anomaly outputs."""
    render_section_header(
        "Anomaly Overview",
        "Normal vs anomalous sensor behavior from available dashboard outputs.",
    )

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
        render_count_chart(
            anomaly_counts,
            "anomaly_label",
            ANOMALY_ORDER,
            ANOMALY_COLOR_MAP,
            "Records",
            "Normal vs Anomaly Records",
        )


def render_rul_view(asset_summary: pd.DataFrame, rul_predictions: pd.DataFrame) -> None:
    """Render predicted RUL distribution and lowest-RUL asset table."""
    render_section_header(
        "RUL Prediction View",
        "Distribution of model-predicted remaining useful life.",
    )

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
        render_rul_distribution_chart(rul_distribution)

    render_section_header("Lowest Predicted RUL Assets")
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
    render_table_caption("Assets with the lowest predicted remaining useful life in the snapshot.")
    # Render as custom HTML table for screenshot-ready professional headers
    render_professional_table(low_rul_assets)


def render_priority_table(asset_summary: pd.DataFrame) -> None:
    """Render the top 10 maintenance priorities."""
    render_section_header(
        "Priority Maintenance Table",
        "Top assets sorted for maintenance review.",
    )
    table = priority_table(asset_summary)
    if table.empty:
        st.info("No maintenance priority data is available.")
    else:
        render_table_caption("Top assets sorted by health priority, anomaly state, and RUL.")
        # Render as custom HTML table for screenshot-ready professional headers
        render_professional_table(table)


def render_engineering_interpretation() -> None:
    """Render concise engineering interpretation guidance."""
    render_section_header("Engineering Interpretation")
    st.markdown(
        """
<div class="engineering-card">
    <ul>
        <li><strong>Critical</strong> means low remaining useful life and needs priority review.</li>
        <li><strong>Watch</strong> means degradation should be monitored.</li>
        <li><strong>Normal</strong> means no urgent action based on current model output.</li>
        <li><strong>Anomaly</strong> means the sensor pattern differs from expected behavior.</li>
    </ul>
</div>
        """.strip(),
        unsafe_allow_html=True,
    )


def main() -> None:
    """Run the Streamlit dashboard."""
    st.set_page_config(
        page_title="Operations Technical Predictive Maintenance Dashboard",
        layout="wide",
    )

    apply_custom_theme()
    require_dashboard_inputs()

    asset_summary = load_csv(ASSET_SUMMARY_PATH)
    metrics = load_json(MODEL_METRICS_PATH)
    rul_predictions = load_csv(RUL_PREDICTIONS_PATH)
    anomaly_results = load_optional_anomaly_results()

    render_header()

    render_kpis(asset_summary, metrics)
    render_asset_health(asset_summary)
    render_anomaly_overview(asset_summary, anomaly_results)
    render_rul_view(asset_summary, rul_predictions)
    render_priority_table(asset_summary)
    render_engineering_interpretation()


if __name__ == "__main__":
    main()
