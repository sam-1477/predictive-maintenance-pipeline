"""
Model evaluation for the Predictive Maintenance Pipeline.

Generates predictions, computes regression metrics, and saves
evaluation results to disk for later reference.
"""

import json
import os
from typing import Optional

import numpy as np
import pandas as pd

from src.config import METRICS_PATH, PREDICTIONS_PATH


# ---------------------------------------------------------------------------
# Predictions
# ---------------------------------------------------------------------------


def generate_predictions(
    model: object,
    X: np.ndarray,
) -> np.ndarray:
    """Generate RUL predictions from a trained model.

    Parameters
    ----------
    model
        Trained regressor (sklearn / XGBoost).
    X : np.ndarray
        Feature matrix (n_samples x n_features).

    Returns
    -------
    np.ndarray
        Predicted RUL values, shape (n_samples,).
    """
    return model.predict(X)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Calculate regression evaluation metrics.

    Parameters
    ----------
    y_true : np.ndarray
        Ground-truth RUL values.
    y_pred : np.ndarray
        Predicted RUL values.

    Returns
    -------
    dict
        Keys: ``mae``, ``rmse``, ``r2``, ``n_samples``.
    """
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))

    return {
        "mae": round(mae, 3),
        "rmse": round(rmse, 3),
        "r2": round(r2, 4),
        "n_samples": len(y_true),
    }


def create_evaluation_summary(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    train_metrics: Optional[dict] = None,
    test_metrics: Optional[dict] = None,
) -> dict:
    """Build a structured evaluation summary dictionary.

    Parameters
    ----------
    y_true : np.ndarray
        Test set ground-truth RUL.
    y_pred : np.ndarray
        Test set predicted RUL.
    train_metrics : dict, optional
        Training-set metrics (from ``compute_metrics``).
    test_metrics : dict, optional
        Test-set metrics (from ``compute_metrics``).

    Returns
    -------
    dict
        Evaluation summary ready for JSON serialisation.
    """
    if test_metrics is None:
        test_metrics = compute_metrics(y_true, y_pred)

    summary = {
        "test_metrics": test_metrics,
    }
    if train_metrics is not None:
        summary["train_metrics"] = train_metrics

    # Plain-English interpretation
    summary["interpretation"] = _interpret_metrics(test_metrics)

    return summary


def save_metrics(
    summary: dict,
    metrics_path: str = METRICS_PATH,
) -> None:
    """Save the evaluation summary as a JSON file.

    Parameters
    ----------
    summary : dict
        Output from ``create_evaluation_summary``.
    metrics_path : str
        Destination path.
    """
    os.makedirs(os.path.dirname(metrics_path), exist_ok=True)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"Metrics saved to: {metrics_path}")


def save_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    predictions_path: str = PREDICTIONS_PATH,
) -> None:
    """Save true vs predicted RUL values as a CSV file.

    Parameters
    ----------
    y_true : np.ndarray
        Ground-truth RUL.
    y_pred : np.ndarray
        Predicted RUL.
    predictions_path : str
        Destination path.
    """
    os.makedirs(os.path.dirname(predictions_path), exist_ok=True)

    df = pd.DataFrame(
        {
            "RUL_true": np.round(y_true, 1),
            "RUL_predicted": np.round(y_pred, 1),
            "error": np.round(y_pred - y_true, 1),
            "abs_error": np.round(np.abs(y_pred - y_true), 1),
        }
    )
    df.to_csv(predictions_path, index=False)
    print(f"Predictions saved to: {predictions_path}")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _interpret_metrics(metrics: dict) -> str:
    """Produce a plain-English interpretation of the test metrics.

    Targeted at a mechanical engineering / operations audience.
    """
    mae = metrics["mae"]
    rmse = metrics["rmse"]
    r2 = metrics["r2"]
    n = metrics["n_samples"]

    if r2 >= 0.75:
        quality = "strong"
    elif r2 >= 0.60:
        quality = "moderate"
    else:
        quality = "limited"

    return (
        f"On {n:,} test samples, the model achieves an R² of {r2:.3f}, "
        f"indicating {quality} predictive performance. "
        f"The average prediction error (MAE) is {mae:.1f} cycles, meaning "
        f"RUL estimates are typically within +/-{mae:.0f} cycles of the true "
        f"value. The RMSE of {rmse:.1f} cycles penalises larger errors more "
        f"heavily. For this portfolio demonstration, the model provides a "
        f"simple early-warning signal for comparing units."
    )
