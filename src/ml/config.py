"""Generic ML problem configuration for the Paris 2024 Olympics project.

The specific prediction task (target variable, feature set, and model family)
is intentionally kept configurable here so the team can finalize the problem
definition after exploratory data analysis.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"


@dataclass(frozen=True)
class MLConfig:
    """Generic configuration container for training and inference."""

    problem_name: str = "olympics_generic_prediction"
    task_type: str = "classification"  # "classification" | "regression"
    target_column: str = "target"
    feature_columns: list[str] = field(
        default_factory=lambda: ["feature_1", "feature_2", "feature_3"]
    )
    categorical_columns: list[str] = field(default_factory=list)
    numeric_columns: list[str] = field(
        default_factory=lambda: ["feature_1", "feature_2", "feature_3"]
    )
    test_size: float = 0.2
    random_state: int = 42
    model_type: str = "random_forest"
    model_params: dict[str, Any] = field(
        default_factory=lambda: {"n_estimators": 50, "max_depth": 5, "random_state": 42}
    )
    artifact_name: str = "paris2024-olympics-dataset"
    model_artifact_name: str = "paris2024-olympics-model"


DEFAULT_ML_CONFIG = MLConfig()
