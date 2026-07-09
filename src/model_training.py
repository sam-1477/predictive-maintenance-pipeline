"""
RUL model training for the Predictive Maintenance Pipeline.

Selects feature columns, splits data by engine unit (no leakage),
and trains a regression model to predict Remaining Useful Life.
"""

import os
from typing import List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd

from src.config import (
    _EXCLUDE_FEATURES,
    MODEL_PATH,
    SCALER_PATH,
    TRAIN_SPLIT_RATIO,
    XGBOOST_PARAMS,
)


# ---------------------------------------------------------------------------
# Feature selection
# ---------------------------------------------------------------------------


def select_feature_columns(
    df: pd.DataFrame,
    exclude: Optional[List[str]] = None,
) -> List[str]:
    """Return the list of columns to use as model input features.

    Automatically excludes ID columns, the target (RUL), and any
    classification labels that would leak information.

    Parameters
    ----------
    df : pd.DataFrame
        Feature DataFrame (e.g. from ``build_features_fd001.py``).
    exclude : list of str, optional
        Extra column names to exclude.  Defaults to ``config._EXCLUDE_FEATURES``.

    Returns
    -------
    list of str
        Column names suitable for model training.
    """
    if exclude is None:
        exclude = _EXCLUDE_FEATURES

    feature_cols = []
    for col in df.columns:
        if col not in exclude:
            feature_cols.append(col)

    return feature_cols


# ---------------------------------------------------------------------------
# Train / test split by unit (no leakage)
# ---------------------------------------------------------------------------


def split_by_unit(
    df: pd.DataFrame,
    train_ratio: float = TRAIN_SPLIT_RATIO,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split the dataset into train and test sets by engine unit.

    Splitting by unit - rather than by row - ensures that data from a
    single engine's run-to-failure trajectory does not appear in both
    the training and test sets.  This is critical for honest evaluation.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain a ``unit_number`` column.
    train_ratio : float
        Fraction of units assigned to training (default 0.80).
    random_state : int
        Seed for reproducible splits.

    Returns
    -------
    train_df : pd.DataFrame
    test_df : pd.DataFrame
    """
    rng = np.random.default_rng(random_state)
    unique_units = sorted(df["unit_number"].unique())
    n_train = max(1, int(len(unique_units) * train_ratio))

    train_units = set(rng.choice(unique_units, size=n_train, replace=False))
    train_units_list = sorted(train_units)

    train_df = df[df["unit_number"].isin(train_units_list)].copy()
    test_df = df[~df["unit_number"].isin(train_units_list)].copy()

    return train_df, test_df


# ---------------------------------------------------------------------------
# Model training
# ---------------------------------------------------------------------------


def train_rul_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    params: Optional[dict] = None,
) -> object:
    """Train an XGBoost regressor for RUL prediction.

    Falls back to ``RandomForestRegressor`` if XGBoost is not installed.

    Parameters
    ----------
    X_train : np.ndarray
        Feature matrix (n_samples x n_features).
    y_train : np.ndarray
        RUL target values.
    params : dict, optional
        XGBoost parameters.  Uses ``config.XGBOOST_PARAMS`` by default.

    Returns
    -------
    model
        Trained regressor (XGBRegressor or RandomForestRegressor).
    """
    if params is None:
        params = XGBOOST_PARAMS

    # Wrap mutable default so caller-safety is maintained
    params = dict(params)

    try:
        import xgboost as xgb

        n_est = params.pop("n_estimators", 200)
        model = xgb.XGBRegressor(n_estimators=n_est, **params)
    except ImportError:
        print("XGBoost not found - falling back to RandomForestRegressor.")
        from sklearn.ensemble import RandomForestRegressor

        n_est = params.pop("n_estimators", 200)
        params.pop("learning_rate", None)
        params.pop("subsample", None)
        params.pop("colsample_bytree", None)
        model = RandomForestRegressor(
            n_estimators=n_est,
            max_depth=params.pop("max_depth", 6),
            random_state=params.pop("random_state", 42),
            n_jobs=-1,
        )

    model.fit(X_train, y_train)
    return model


# ---------------------------------------------------------------------------
# Save model artifacts
# ---------------------------------------------------------------------------


def save_model(
    model: object,
    model_path: str = MODEL_PATH,
) -> None:
    """Persist the trained model to disk using joblib.

    Parameters
    ----------
    model
        Trained scikit-learn or XGBoost model.
    model_path : str
        Destination path.
    """
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump(model, model_path)
    print(f"Model saved to: {model_path}")


# ---------------------------------------------------------------------------
# Full training pipeline
# ---------------------------------------------------------------------------


def run_training_pipeline(
    df: pd.DataFrame,
    feature_cols: Optional[List[str]] = None,
    train_ratio: float = TRAIN_SPLIT_RATIO,
    model_path: str = MODEL_PATH,
    params: Optional[dict] = None,
) -> Tuple[object, np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """Run the complete RUL model training pipeline.

    Steps:
        1. Select feature columns (auto or manual).
        2. Split data by engine unit.
        3. Train XGBoost (or RandomForest) regressor.
        4. Save the model to disk.

    Parameters
    ----------
    df : pd.DataFrame
        Feature DataFrame with ``unit_number`` and ``RUL`` columns.
    feature_cols : list of str, optional
        Columns to use as features.  Auto-selected if None.
    train_ratio : float
        Fraction of units for training.
    model_path : str
        Where to save the model.
    params : dict, optional
        Model hyperparameters.

    Returns
    -------
    model : trained regressor
    X_test : np.ndarray
    y_test : np.ndarray
    y_train : np.ndarray
    train_df : pd.DataFrame
    feature_cols : list of str
    """
    if feature_cols is None:
        feature_cols = select_feature_columns(df)

    print(f"Feature columns selected: {len(feature_cols)}")
    print(f"  First 5: {feature_cols[:5]}")
    print(f"  Last 5:  {feature_cols[-5:]}")

    # Split
    train_df, test_df = split_by_unit(df, train_ratio=train_ratio)
    print(f"Train units: {train_df['unit_number'].nunique()}, "
          f"rows: {len(train_df):,}")
    print(f"Test units:  {test_df['unit_number'].nunique()}, "
          f"rows: {len(test_df):,}")

    X_train = train_df[feature_cols].values.astype(np.float64)
    y_train = train_df["RUL"].values.astype(np.float64)
    X_test = test_df[feature_cols].values.astype(np.float64)
    y_test = test_df["RUL"].values.astype(np.float64)

    # Train
    print("Training RUL model ...")
    model = train_rul_model(X_train, y_train, params=params)

    # Save
    save_model(model, model_path=model_path)

    return model, X_test, y_test, y_train, train_df, feature_cols
