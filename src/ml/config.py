"""ML problem configuration for Milestone 3B: Paris 2024 NOC x Sport medal classification.

Defines the approved binary classification task, strict pre-event feature
allow-lists, leakage exclusion rules, and reproducible experiment settings.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
DOCS_DIR = PROJECT_ROOT / "docs"

DEFAULT_MODEL_BUNDLE_PATH = MODELS_DIR / "noc_sport_model.joblib"
DEFAULT_REGRESSION_BUNDLE_PATH = MODELS_DIR / "noc_sport_regressor.joblib"
DEFAULT_DATASET_PATH = DATA_PROCESSED_DIR / "noc_sport_dataset.parquet"
DEFAULT_REPORT_PATH = DATA_PROCESSED_DIR / "ml_evaluation_report.json"
DEFAULT_REGRESSION_REPORT_PATH = DATA_PROCESSED_DIR / "ml_regression_report.json"

RANDOM_STATE: int = 42
GROUP_COLUMN: str = "country_code"
STRESS_GROUP_COLUMN: str = "discipline"
TARGET_COLUMN: str = "won_medal"
REGRESSION_TARGET_COLUMN: str = "n_medals"
ABLATION_EXTRA_FEATURE: str = "n_unique_events_entered"

PRIMARY_CATEGORICAL_FEATURES: list[str] = ["discipline", "continent"]
PRIMARY_NUMERIC_FEATURES: list[str] = [
    "is_host",
    "sport_n_events",
    "n_athletes",
    "noc_total_athletes",
    "noc_n_sports",
    "pct_female",
    "mean_age",
    "std_age",
]
PRIMARY_FEATURES: list[str] = PRIMARY_CATEGORICAL_FEATURES + PRIMARY_NUMERIC_FEATURES
ABLATION_FEATURES: list[str] = PRIMARY_FEATURES + [ABLATION_EXTRA_FEATURE]

# Columns that must NEVER enter the predictive feature matrix X
FORBIDDEN_LEAKAGE_COLUMNS: frozenset[str] = frozenset(
    {
        # Group / country identifiers (must not memorize NOC labels)
        "country_code",
        "country",
        "country_long",
        "noc_code",
        "iso3",
        # Target & post-event medal counts
        "won_medal",
        "n_medals",
        "n_gold",
        "n_silver",
        "n_bronze",
        "medal_type",
        "medal_code",
        "is_medallist",
        # Post-hoc / MNAR / administrative athlete & team columns
        "current",
        "height",
        "height_cm",
        "weight",
        "weight_kg",
        "coach",
        "birth_country",
        "residence_country",
        "hobbies",
        "reason",
        # Results CSV post-event fields
        "rank",
        "result",
        "result_type",
        "result_diff",
        "result_WLT",
        "result_IRM",
        "qualification_mark",
        "start_order",
        "bib",
    }
)

FEATURE_SPECIFICATIONS: dict[str, dict[str, str]] = {
    "discipline": {
        "dtype": "categorical",
        "definition": "Sport / discipline entered by the NOC delegation (45 Paris 2024 sports).",
        "provenance": "athletes.csv (`disciplines`, bracket-normalized on 3 rows)",
        "missingness": "0.00%",
    },
    "continent": {
        "dtype": "categorical",
        "definition": "NOC continent (6 continents + 'Unmapped' for AIN/EOR/KOS).",
        "provenance": "data/reference/noc_country_continent.csv",
        "missingness": "0.00% (23 Unmapped rows explicitly retained)",
    },
    "is_host": {
        "dtype": "binary_int",
        "definition": "1 if NOC is host France (FRA), else 0.",
        "provenance": "Derived from country_code == 'FRA' pre-Games",
        "missingness": "0.00%",
    },
    "sport_n_events": {
        "dtype": "integer",
        "definition": "Total official Olympic medal events contested in this sport at Paris 2024 (1-48).",
        "provenance": "events.csv (`sport` event count, pre-Games competition catalog)",
        "missingness": "0.00%",
    },
    "n_athletes": {
        "dtype": "integer",
        "definition": "Number of actual entered athletes for this NOC in this sport (alternates excluded).",
        "provenance": "athletes.csv (function != 'Alternate Athlete')",
        "missingness": "0.00%",
    },
    "noc_total_athletes": {
        "dtype": "integer",
        "definition": "Total actual Paris 2024 athletes entered by the NOC across all sports.",
        "provenance": "athletes.csv NOC entry roster",
        "missingness": "0.00%",
    },
    "noc_n_sports": {
        "dtype": "integer",
        "definition": "Number of distinct sports entered by the NOC at Paris 2024 (1-45).",
        "provenance": "athletes.csv NOC entry roster",
        "missingness": "0.00%",
    },
    "pct_female": {
        "dtype": "float",
        "definition": "Proportion of Female athletes in this NOC x Sport delegation [0, 1].",
        "provenance": "athletes.csv (`gender`)",
        "missingness": "0.00%",
    },
    "mean_age": {
        "dtype": "float",
        "definition": "Mean athlete age at Paris 2024 Opening Ceremony (2024-07-26, (ref - birth_date).days / 365.25) in this NOC x Sport delegation.",
        "provenance": "athletes.csv (`birth_date`, via load_athletes())",
        "missingness": "0.00%",
    },
    "std_age": {
        "dtype": "float",
        "definition": "Population standard deviation (ddof=0) of athlete age at 2024-07-26 in this delegation (0.0 when n_athletes == 1).",
        "provenance": "athletes.csv (`birth_date`, via load_athletes())",
        "missingness": "0.00%",
    },
    "n_unique_events_entered": {
        "dtype": "integer (ablation_only)",
        "definition": "Distinct event strings listed in athletes.events for this NOC x Sport; excluded from primary feature set due to 12 missing Triathlon Mixed Relay entries.",
        "provenance": "athletes.csv (`events`)",
        "missingness": "0.00% (incomplete for Mixed Relay reserves)",
    },
}

SCOPE_DISCLAIMER: str = (
    "Cross-sectional Paris 2024 estimate at the NOC x Sport delegation level "
    "(1 = won at least one event medal in medals.csv). Excluded features: country_code "
    "and n_unique_events_entered. Not an individual athlete prediction and not a "
    "forecast for future Olympic Games."
)


@dataclass(frozen=True)
class MLConfig:
    """Configuration container for NOC x Sport training, validation, and tracking."""

    problem_name: str = "paris2024_noc_sport_medal_classification"
    task_type: str = "classification"
    target_column: str = TARGET_COLUMN
    group_column: str = GROUP_COLUMN
    stress_group_column: str = STRESS_GROUP_COLUMN
    categorical_columns: list[str] = field(
        default_factory=lambda: list(PRIMARY_CATEGORICAL_FEATURES)
    )
    numeric_columns: list[str] = field(
        default_factory=lambda: list(PRIMARY_NUMERIC_FEATURES)
    )
    feature_columns: list[str] = field(default_factory=lambda: list(PRIMARY_FEATURES))
    n_holdout_splits: int = 5  # fold 0 of 5-fold StratifiedGroupKFold = ~20% holdout NOCs
    n_cv_folds: int = 5
    random_state: int = RANDOM_STATE
    selected_model_name: str = "hist_gradient_boosting"
    logreg_params: dict[str, Any] = field(
        default_factory=lambda: {
            "C": 0.5,
            "max_iter": 1000,
            "random_state": RANDOM_STATE,
        }
    )
    hgb_params: dict[str, Any] = field(
        default_factory=lambda: {
            "max_depth": 3,
            "learning_rate": 0.05,
            "max_iter": 150,
            "min_samples_leaf": 20,
            "l2_regularization": 1.0,
            "random_state": RANDOM_STATE,
        }
    )
    artifact_name: str = "paris2024-noc-sport-dataset"
    model_artifact_name: str = "paris2024-noc-sport-model"


DEFAULT_ML_CONFIG = MLConfig()
