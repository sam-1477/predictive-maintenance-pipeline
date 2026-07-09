"""
Asset health classification for the Predictive Maintenance Pipeline.

Translates Remaining Useful Life (RUL) predictions or labels into
operationally meaningful health tiers and maintenance recommendations.
"""

from typing import Optional

import pandas as pd

from src.config import CRITICAL_THRESHOLD, WATCH_THRESHOLD


# ---------------------------------------------------------------------------
# Health classification
# ---------------------------------------------------------------------------


def classify_health(df: pd.DataFrame, rul_col: str = "RUL") -> pd.DataFrame:
    """Classify each row into a health tier based on its RUL value.

    Thresholds (configured in ``src/config.py``):
        - **Critical**: RUL <= 30 cycles - immediate action needed.
        - **Watch**:    31-80 cycles - monitor closely, plan inspection.
        - **Normal**:   RUL > 80 cycles - routine monitoring.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain the column specified by *rul_col*.
    rul_col : str
        Name of the RUL column (default ``"RUL"``).

    Returns
    -------
    pd.DataFrame
        Copy of *df* with two new columns:
        ``health_status`` (str) and ``health_priority`` (int).
    """
    df = df.copy()

    conditions = [
        df[rul_col] <= CRITICAL_THRESHOLD,
        (df[rul_col] > CRITICAL_THRESHOLD) & (df[rul_col] <= WATCH_THRESHOLD),
    ]
    choices = ["Critical", "Watch"]
    df["health_status"] = np_select_fallback(conditions, choices, default="Normal")

    # Priority: 1 = Critical (highest), 2 = Watch, 3 = Normal (lowest)
    priority_map = {"Critical": 1, "Watch": 2, "Normal": 3}
    df["health_priority"] = df["health_status"].map(priority_map).astype(int)

    return df


def np_select_fallback(
    conditions: list, choices: list, default: str = "Normal"
) -> pd.Series:
    """NumPy-friendly replacement for ``np.select`` that returns a Series.

    numpy.select(conditions, choices, default) is used to avoid ambiguity
    errors that can arise with pandas' ``.loc`` / ``.where`` chaining.
    """
    import numpy as np

    return pd.Series(np.select(conditions, choices, default=default), dtype="string")


# ---------------------------------------------------------------------------
# Maintenance interpretation
# ---------------------------------------------------------------------------


def generate_maintenance_text(
    unit_number: int,
    health_status: str,
    rul_value: float,
    rul_col: str = "RUL",
) -> str:
    """Create a human-readable maintenance interpretation for one engine row.

    Parameters
    ----------
    unit_number : int
        Engine / asset identifier.
    health_status : str
        One of ``"Critical"``, ``"Watch"``, or ``"Normal"``.
    rul_value : float
        Remaining Useful Life in operating cycles.

    Returns
    -------
    str
        A sentence describing the condition and recommended action.
    """
    action_map = {
        "Critical": (
            f"Unit {unit_number} is in CRITICAL condition with an estimated "
            f"RUL of {rul_value:.0f} cycles. Immediate maintenance inspection "
            f"is recommended - schedule work order now."
        ),
        "Watch": (
            f"Unit {unit_number} is in WATCH condition with an estimated "
            f"RUL of {rul_value:.0f} cycles. Continue monitoring sensor trends "
            f"and plan inspection if degradation accelerates."
        ),
        "Normal": (
            f"Unit {unit_number} is in NORMAL condition with an estimated "
            f"RUL of {rul_value:.0f} cycles. Continue routine monitoring "
            f"per the standard maintenance schedule."
        ),
    }
    return action_map.get(health_status, f"Unit {unit_number}: unknown status.")


# ---------------------------------------------------------------------------
# Maintenance summary (latest cycle per unit)
# ---------------------------------------------------------------------------


def create_maintenance_summary(
    df: pd.DataFrame,
    rul_col: str = "RUL",
) -> pd.DataFrame:
    """Generate a maintenance summary showing the latest cycle for each unit.

    For every engine, the most recent recorded cycle is extracted and an
    interpretation text is appended.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain ``unit_number``, ``time_in_cycles``, ``health_status``,
        and the RUL column.
    rul_col : str
        Name of the RUL column (default ``"RUL"``).

    Returns
    -------
    pd.DataFrame
        One row per engine unit with columns: ``unit_number``,
        ``time_in_cycles``, ``health_status``, ``health_priority``,
        ``{rul_col}``, and ``maintenance_text``.
    """
    required = {"unit_number", "time_in_cycles", "health_status", rul_col}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"create_maintenance_summary requires columns: {sorted(required)}. "
            f"Missing: {sorted(missing)}"
        )

    # Latest row per unit
    idx = df.groupby("unit_number")["time_in_cycles"].idxmax()
    summary = df.loc[idx, ["unit_number", "time_in_cycles", "health_status", "health_priority", rul_col]].copy()
    summary = summary.reset_index(drop=True)

    summary["maintenance_text"] = summary.apply(
        lambda row: generate_maintenance_text(
            unit_number=int(row["unit_number"]),
            health_status=str(row["health_status"]),
            rul_value=row[rul_col],
        ),
        axis=1,
    )

    return summary
