"""
Anomaly detection for the Predictive Maintenance Pipeline.

Trains an Isolation Forest model on sensor and feature data to flag
operating cycles with unusual sensor readings - an early warning for
developing faults or instrumentation issues.
"""

import os
from typing import List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd

from src.config import (
    _EXCLUDE_FEATURES,
    ANOMALY_MODEL_PATH,
    ANOMALY_RESULTS_PATH,
    ISOLATION_FOREST_PARAMS,
)


# ---------------------------------------------------------------------------
# Feature selection for anomaly detection
# ---------------------------------------------------------------------------


def select_anomaly_features(
    df: pd.DataFrame,
    exclude: Optional[List[str]] = None,
) -> List[str]:
    """Return numeric columns suitable for anomaly detection.

    Excludes identifiers, the target, health labels, and any text columns
    - same convention as RUL model training.

    Parameters
    ----------
    df : pd.DataFrame
        Feature DataFrame.
    exclude : list of str, optional
        Columns to skip.  Defaults to ``config._EXCLUDE_FEATURES``.

    Returns
    -------
    list of str
        Numeric feature column names.
    """
    if exclude is None:
        exclude = list(_EXCLUDE_FEATURES)

    feature_cols = []
    for col in df.columns:
        if col not in exclude and pd.api.types.is_numeric_dtype(df[col]):
            feature_cols.append(col)

    return feature_cols


# ---------------------------------------------------------------------------
# Isolation Forest training
# ---------------------------------------------------------------------------


def train_anomaly_model(
    X: np.ndarray,
    params: Optional[dict] = None,
) -> object:
    """Train an Isolation Forest model for anomaly detection.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix (n_samples x n_features).
    params : dict, optional
        IsolationForest parameters.  Uses ``config.ISOLATION_FOREST_PARAMS``.

    Returns
    -------
    model : IsolationForest
        Trained anomaly detector.
    """
    from sklearn.ensemble import IsolationForest

    if params is None:
        params = ISOLATION_FOREST_PARAMS

    params = dict(params)  # safe copy
    model = IsolationForest(**params)
    model.fit(X)
    return model


# ---------------------------------------------------------------------------
# Anomaly labelling
# ---------------------------------------------------------------------------


def generate_anomaly_labels(
    model: object,
    X: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate anomaly scores and human-readable labels.

    IsolationForest predicts -1 for anomalies and 1 for normal points.
    This function maps those to ``"Anomaly"`` / ``"Normal"`` and also
    returns the raw decision scores.

    Parameters
    ----------
    model : IsolationForest
        Trained anomaly model.
    X : np.ndarray
        Feature matrix.

    Returns
    -------
    labels : np.ndarray of str
        ``"Normal"`` or ``"Anomaly"`` for each row.
    scores : np.ndarray of float
        Anomaly scores (more negative = more anomalous).
    """
    raw_preds = model.predict(X)           # -1 or 1
    scores = model.decision_function(X)   # continuous score

    label_map = {-1: "Anomaly", 1: "Normal"}
    labels = np.array([label_map.get(p, "Unknown") for p in raw_preds])

    return labels, scores


# ---------------------------------------------------------------------------
# Anomaly detection pipeline
# ---------------------------------------------------------------------------


def run_anomaly_pipeline(
    df: pd.DataFrame,
    feature_cols: Optional[List[str]] = None,
    params: Optional[dict] = None,
    model_path: str = ANOMALY_MODEL_PATH,
) -> Tuple[object, pd.DataFrame]:
    """Run the full anomaly detection pipeline on a feature DataFrame.

    Steps:
        1. Select numeric feature columns (excludes IDs, target, labels).
        2. Train an Isolation Forest model.
        3. Generate anomaly labels and scores for every row.
        4. Append results to the DataFrame.
        5. Save the model.

    Parameters
    ----------
    df : pd.DataFrame
        Feature DataFrame.
    feature_cols : list of str, optional
        Columns to use.  Auto-selected if None.
    params : dict, optional
        IsolationForest parameters.
    model_path : str
        Where to save the trained model.

    Returns
    -------
    model : IsolationForest
        Trained anomaly model.
    results_df : pd.DataFrame
        Copy of *df* with ``anomaly_label`` and ``anomaly_score`` columns.
    """
    if feature_cols is None:
        feature_cols = select_anomaly_features(df)

    print(f"Anomaly features selected: {len(feature_cols)}")
    print(f"  First 5: {feature_cols[:5]}")

    X = df[feature_cols].values.astype(np.float64)

    # Train
    print("Training Isolation Forest ...")
    model = train_anomaly_model(X, params=params)

    # Predict
    labels, scores = generate_anomaly_labels(model, X)

    # Save
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump(model, model_path)
    print(f"Anomaly model saved to: {model_path}")

    # Build results
    results_df = df.copy()
    results_df["anomaly_label"] = labels
    results_df["anomaly_score"] = np.round(scores, 4)

    return model, results_df


# ---------------------------------------------------------------------------
# Save anomaly results
# ---------------------------------------------------------------------------


def save_anomaly_results(
    df: pd.DataFrame,
    results_path: str = ANOMALY_RESULTS_PATH,
) -> None:
    """Save the anomaly-labelled DataFrame as a CSV.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with ``anomaly_label`` and ``anomaly_score`` columns.
    results_path : str
        Destination path.
    """
    os.makedirs(os.path.dirname(results_path), exist_ok=True)
    df.to_csv(results_path, index=False)
    print(f"Anomaly results saved to: {results_path}")
