"""Feature engineering utilities (generic scaffold).

Once the team finalizes the ML problem in ``src/ml/config.py``, replace or
extend these helpers to build model-ready feature matrices from the cleaned
Paris 2024 DataFrames.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd

from src.ml.config import DEFAULT_ML_CONFIG, MLConfig


def build_placeholder_dataset(
    n_samples: int = 200, config: MLConfig = DEFAULT_ML_CONFIG
) -> Tuple[pd.DataFrame, pd.Series]:
    """Generate a deterministic synthetic dataset for end-to-end pipeline checks."""
    rng = np.random.default_rng(config.random_state)
    X = pd.DataFrame(
        rng.normal(size=(n_samples, len(config.feature_columns))),
        columns=config.feature_columns,
    )
    signal = X.iloc[:, 0] + 0.5 * X.iloc[:, 1]
    y = pd.Series((signal > 0).astype(int), name=config.target_column)
    return X, y


def prepare_features(
    df: pd.DataFrame, config: MLConfig = DEFAULT_ML_CONFIG
) -> Tuple[pd.DataFrame, pd.Series | None]:
    """Extract configured feature columns and optional target column from a DataFrame."""
    missing = [col for col in config.feature_columns if col not in df.columns]
    if missing:
        raise ValueError(f"Missing expected feature columns: {missing}")

    X = df[config.feature_columns].copy()
    y = df[config.target_column].copy() if config.target_column in df.columns else None
    return X, y
