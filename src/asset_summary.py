"""
Asset-level summary for the Predictive Maintenance Pipeline.

Combines a representative cycle of every engine unit into a single flat table
suitable for dashboard display, maintenance planning, and recruiter demos.
"""

import os
from typing import Optional

import pandas as pd

from src.config import ASSET_SUMMARY_PATH, PREDICTIONS_PATH, ANOMALY_RESULTS_PATH
from src.health_classification import generate_maintenance_text


DEFAULT_SNAPSHOT_PROGRESS = 0.65


# ---------------------------------------------------------------------------
# Snapshot selection
# ---------------------------------------------------------------------------


def select_asset_snapshot_indices(
    features_df: pd.DataFrame,
    strategy: str = "operating_snapshot",
    target_cycle_progress: float = DEFAULT_SNAPSHOT_PROGRESS,
) -> pd.Index:
    """Return one source-row index per unit for the asset summary.

    The dashboard should simulate an active fleet view. NASA C-MAPSS training
    data is run-to-failure data, so the final row for every unit has RUL = 0.
    The default operating snapshot strategy selects a deterministic row near
    65% of each unit's life instead of the final failure cycle.

    Parameters
    ----------
    features_df : pd.DataFrame
        Feature DataFrame with ``unit_number`` and ``time_in_cycles`` columns.
    strategy : str
        ``"operating_snapshot"`` selects the row nearest
        *target_cycle_progress*. ``"final_cycle"`` selects the final row.
    target_cycle_progress : float
        Target life fraction for the operating snapshot. The default is 0.65.

    Returns
    -------
    pd.Index
        Original DataFrame index labels, one per unit.
    """
    required = {"unit_number", "time_in_cycles"}
    missing = required - set(features_df.columns)
    if missing:
        raise ValueError(
            f"select_asset_snapshot_indices requires columns: {sorted(required)}. "
            f"Missing: {sorted(missing)}"
        )

    if strategy == "final_cycle":
        return features_df.groupby("unit_number")["time_in_cycles"].idxmax()

    if strategy != "operating_snapshot":
        raise ValueError(
            "strategy must be either 'operating_snapshot' or 'final_cycle'"
        )

    work = features_df[["unit_number", "time_in_cycles"]].copy()
    work["_source_index"] = features_df.index

    max_cycle = work.groupby("unit_number")["time_in_cycles"].transform("max")
    fallback_progress = work["time_in_cycles"] / max_cycle

    if "cycle_progress" in features_df.columns:
        progress = pd.to_numeric(features_df["cycle_progress"], errors="coerce")
        progress = progress.fillna(fallback_progress)
    else:
        progress = fallback_progress

    work["_snapshot_distance"] = (progress - target_cycle_progress).abs()

    # Ties are resolved by earlier cycle, then original index. This keeps the
    # selection deterministic and easy to explain.
    ordered = work.sort_values(
        ["unit_number", "_snapshot_distance", "time_in_cycles", "_source_index"],
        kind="mergesort",
    )
    selected = ordered.groupby("unit_number", sort=False)["_source_index"].first()
    return pd.Index(selected)


# ---------------------------------------------------------------------------
# Build asset summary
# ---------------------------------------------------------------------------


def build_asset_summary(
    features_df: pd.DataFrame,
    predictions_df: Optional[pd.DataFrame] = None,
    anomaly_df: Optional[pd.DataFrame] = None,
    selection_strategy: str = "operating_snapshot",
    target_cycle_progress: float = DEFAULT_SNAPSHOT_PROGRESS,
) -> pd.DataFrame:
    """Construct a per-unit asset health summary table.

    For every engine unit, a deterministic cycle is extracted and enriched
    with health classification, anomaly flags, predicted RUL, and a
    human-readable maintenance interpretation.

    Parameters
    ----------
    features_df : pd.DataFrame
        Feature DataFrame with ``unit_number``, ``time_in_cycles``,
        ``RUL``, ``health_status``, ``health_priority``, and optional
        ``anomaly_label`` / ``anomaly_score`` columns.
    predictions_df : pd.DataFrame, optional
        Predicted RUL values (from ``outputs/rul_predictions.csv``).
        Must have same row count and order as *features_df*.
    anomaly_df : pd.DataFrame, optional
        Anomaly results (from ``outputs/anomaly_results.csv``).
        Must include ``anomaly_label`` and ``anomaly_score``.
    selection_strategy : str
        ``"operating_snapshot"`` selects a representative active-fleet cycle.
        ``"final_cycle"`` selects each unit's final failure cycle.
    target_cycle_progress : float
        Target life fraction for ``"operating_snapshot"`` selection.

    Returns
    -------
    pd.DataFrame
        One row per engine unit, sorted by priority (most urgent first).
    """
    # --- representative cycle per unit ---
    idx = select_asset_snapshot_indices(
        features_df,
        strategy=selection_strategy,
        target_cycle_progress=target_cycle_progress,
    )
    summary = features_df.loc[idx].copy()
    summary = summary.reset_index(drop=True)

    # --- core columns ---
    base_cols = [
        "unit_number", "time_in_cycles", "RUL",
        "health_status", "health_priority",
    ]

    # --- merge anomaly labels if available ---
    if anomaly_df is not None:
        anomaly_cols = ["anomaly_label", "anomaly_score"]
        available = [c for c in anomaly_cols if c in anomaly_df.columns]
        if available:
            anomaly_slice = anomaly_df.loc[idx, available].reset_index(drop=True)
            summary = pd.concat([summary[base_cols], anomaly_slice], axis=1)
        else:
            summary = summary[base_cols]
            summary["anomaly_label"] = "Unknown"
            summary["anomaly_score"] = 0.0
    elif "anomaly_label" in features_df.columns:
        summary = summary[base_cols + ["anomaly_label", "anomaly_score"]]
    else:
        summary = summary[base_cols]
        summary["anomaly_label"] = "Unknown"
        summary["anomaly_score"] = 0.0

    # --- merge predicted RUL if available ---
    if predictions_df is not None and "RUL_predicted" in predictions_df.columns:
        if len(predictions_df) == len(features_df):
            pred_slice = predictions_df.loc[idx, ["RUL_predicted"]].reset_index(drop=True)
            summary["predicted_RUL"] = pred_slice["RUL_predicted"].round(1)
        else:
            # Predictions cover only a subset (e.g. test split) - fall back
            print(f"      Note: predictions ({len(predictions_df)} rows) don't match "
                  f"features ({len(features_df)} rows). Using actual RUL as fallback.")
            summary["predicted_RUL"] = summary["RUL"]
    else:
        summary["predicted_RUL"] = summary["RUL"]  # fallback to actual

    # --- maintenance interpretation ---
    summary["maintenance_interpretation"] = summary.apply(
        lambda row: generate_maintenance_text(
            unit_number=int(row["unit_number"]),
            health_status=str(row["health_status"]),
            rul_value=row.get("predicted_RUL", row["RUL"]),
        ),
        axis=1,
    )

    # --- final column order ---
    ordered = [
        "unit_number",
        "time_in_cycles",
        "RUL",
        "predicted_RUL",
        "health_status",
        "health_priority",
        "anomaly_label",
        "anomaly_score",
        "maintenance_interpretation",
    ]
    summary = summary[[c for c in ordered if c in summary.columns]]

    # Sort by priority (1 = Critical first)
    if "health_priority" in summary.columns:
        summary = summary.sort_values("health_priority").reset_index(drop=True)

    return summary


# ---------------------------------------------------------------------------
# Load helpers
# ---------------------------------------------------------------------------


def load_predictions(path: str = PREDICTIONS_PATH) -> Optional[pd.DataFrame]:
    """Load the RUL predictions CSV if it exists, else return None."""
    if os.path.exists(path):
        return pd.read_csv(path)
    print(f"Predictions file not found: {path} - skipping.")
    return None


def load_anomaly_results(path: str = ANOMALY_RESULTS_PATH) -> Optional[pd.DataFrame]:
    """Load the anomaly results CSV if it exists, else return None."""
    if os.path.exists(path):
        return pd.read_csv(path)
    print(f"Anomaly results file not found: {path} - skipping.")
    return None


# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------


def save_asset_summary(
    summary: pd.DataFrame,
    summary_path: str = ASSET_SUMMARY_PATH,
) -> None:
    """Save the asset summary DataFrame as a CSV.

    Parameters
    ----------
    summary : pd.DataFrame
        Output from ``build_asset_summary``.
    summary_path : str
        Destination path.
    """
    os.makedirs(os.path.dirname(summary_path), exist_ok=True)
    summary.to_csv(summary_path, index=False)
    print(f"Asset summary saved to: {summary_path}")
