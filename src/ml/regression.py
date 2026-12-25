"""Count regression pipeline for Paris 2024 NOC x Sport medal counts (`n_medals`)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from functools import lru_cache
import json
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import PoissonRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_poisson_deviance,
    root_mean_squared_error,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline

from src.ml.config import (
    DEFAULT_ML_CONFIG,
    DEFAULT_REGRESSION_BUNDLE_PATH,
    DEFAULT_REGRESSION_REPORT_PATH,
    GROUP_COLUMN,
    MLConfig,
    PRIMARY_FEATURES,
    REGRESSION_TARGET_COLUMN,
    SCOPE_DISCLAIMER,
    TARGET_COLUMN,
)
from src.ml.evaluate import build_linear_preprocessor, build_tree_preprocessor
from src.ml.features import (
    assert_group_isolation,
    build_noc_sport_dataset,
    make_country_grouped_holdout,
    prepare_features,
    validate_participating_delegations,
)


REGRESSION_MODELS: tuple[str, ...] = (
    "dummy_mean",
    "poisson_regressor",
    "hist_gradient_boosting_poisson",
)


@dataclass(frozen=True)
class RegressionPredictionResult:
    """Structured expected-medal-count prediction for one NOC x Sport delegation."""

    expected_medals: float
    model_name: str
    model_source: str


def build_regressor_estimator(
    model_name: str,
    feature_cols: Sequence[str] = PRIMARY_FEATURES,
    cfg: MLConfig = DEFAULT_ML_CONFIG,
) -> Any:
    """Construct one of the authorized count-regression pipelines."""
    if model_name == "dummy_mean":
        return DummyRegressor(strategy="mean")
    if model_name == "poisson_regressor":
        return Pipeline(
            [
                ("prep", build_linear_preprocessor(feature_cols)),
                ("reg", PoissonRegressor(alpha=1.0, max_iter=1000)),
            ]
        )
    if model_name == "hist_gradient_boosting_poisson":
        return Pipeline(
            [
                ("prep", build_tree_preprocessor(feature_cols)),
                (
                    "reg",
                    HistGradientBoostingRegressor(
                        loss="poisson",
                        max_depth=3,
                        learning_rate=0.05,
                        max_iter=150,
                        min_samples_leaf=20,
                        l2_regularization=1.0,
                        random_state=cfg.random_state,
                    ),
                ),
            ]
        )
    raise ValueError(f"Unsupported regression model_name: {model_name}")


def compute_regression_metrics(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | Sequence[float],
) -> dict[str, float]:
    """Compute count-aware regression metrics (MAE, Poisson deviance, RMSE, Spearman)."""
    y_arr = np.asarray(y_true, dtype=float)
    preds = np.clip(np.asarray(y_pred, dtype=float), 0.0, None)
    preds_pos = np.clip(preds, 1e-6, None)

    zero_mask = y_arr == 0.0
    pos_mask = y_arr >= 1.0
    if np.ptp(preds) == 0.0 or np.ptp(y_arr) == 0.0:
        spearman = 0.0
    else:
        rho_val = spearmanr(y_arr, preds).statistic
        spearman = 0.0 if rho_val is None or np.isnan(rho_val) else float(rho_val)

    return {
        "mae": float(mean_absolute_error(y_arr, preds)),
        "poisson_deviance": float(mean_poisson_deviance(y_arr, preds_pos)),
        "rmse": float(root_mean_squared_error(y_arr, preds)),
        "spearman_rho": spearman,
        "zero_mae": float(mean_absolute_error(y_arr[zero_mask], preds[zero_mask]))
        if zero_mask.any()
        else 0.0,
        "positive_mae": float(mean_absolute_error(y_arr[pos_mask], preds[pos_mask]))
        if pos_mask.any()
        else 0.0,
        "mean_pred": float(np.mean(preds)),
        "max_pred": float(np.max(preds)),
    }


def run_grouped_regression_cv(
    df: pd.DataFrame,
    feature_cols: Sequence[str] = PRIMARY_FEATURES,
    group_col: str = GROUP_COLUMN,
    n_splits: int = 5,
    cfg: MLConfig = DEFAULT_ML_CONFIG,
    model_names: Sequence[str] = REGRESSION_MODELS,
) -> dict[str, Any]:
    """Run leakage-free country-grouped CV for count regression."""
    X_all, _ = prepare_features(df, feature_columns=feature_cols, allow_ablation=False)
    y_count = df[REGRESSION_TARGET_COLUMN].astype(float)
    y_strat = df[TARGET_COLUMN].astype(int)
    groups = df[group_col].astype(str)

    splitter = StratifiedGroupKFold(
        n_splits=n_splits, shuffle=True, random_state=cfg.random_state
    )
    splits = list(splitter.split(X_all, y_strat, groups=groups))

    for tr_idx, va_idx in splits:
        assert_group_isolation(df.iloc[tr_idx], df.iloc[va_idx], group_col=group_col)

    results: dict[str, Any] = {}
    for model_name in model_names:
        fold_metrics: list[dict[str, Any]] = []
        oof_pred = np.zeros(len(df), dtype=float)

        for fold_idx, (tr_idx, va_idx) in enumerate(splits):
            est = build_regressor_estimator(model_name, feature_cols, cfg=cfg)
            est.fit(X_all.iloc[tr_idx], y_count.iloc[tr_idx])
            preds = np.clip(est.predict(X_all.iloc[va_idx]), 0.0, None)
            oof_pred[va_idx] = preds

            metrics = compute_regression_metrics(y_count.iloc[va_idx], preds)
            metrics["fold"] = fold_idx
            metrics["n_val_rows"] = int(len(va_idx))
            metrics["n_val_groups"] = int(groups.iloc[va_idx].nunique())
            fold_metrics.append(metrics)

        summary: dict[str, dict[str, float]] = {}
        for key in ("mae", "poisson_deviance", "rmse", "spearman_rho", "zero_mae", "positive_mae"):
            vals = [fm[key] for fm in fold_metrics]
            summary[key] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals, ddof=0)),
            }

        results[model_name] = {
            "fold_metrics": fold_metrics,
            "fold_summary": summary,
            "oof_metrics": compute_regression_metrics(y_count, oof_pred),
        }

    return {
        "group_column": group_col,
        "n_splits": n_splits,
        "feature_columns": list(feature_cols),
        "models": results,
    }


def select_best_regressor(primary_cv: dict[str, Any]) -> str:
    """Select the best non-baseline regressor by lowest CV Poisson deviance (then MAE)."""
    candidates = [
        name for name in ("poisson_regressor", "hist_gradient_boosting_poisson")
        if name in primary_cv["models"]
    ]
    return min(
        candidates,
        key=lambda name: (
            primary_cv["models"][name]["fold_summary"]["poisson_deviance"]["mean"],
            primary_cv["models"][name]["fold_summary"]["mae"]["mean"],
        ),
    )


def evaluate_regression_holdout(
    train_df: pd.DataFrame,
    holdout_df: pd.DataFrame,
    feature_cols: Sequence[str] = PRIMARY_FEATURES,
    cfg: MLConfig = DEFAULT_ML_CONFIG,
    model_names: Sequence[str] = REGRESSION_MODELS,
) -> dict[str, Any]:
    """Fit on the 80% country training partition and evaluate on the untouched 20% holdout."""
    assert_group_isolation(train_df, holdout_df, group_col=cfg.group_column)
    X_train, _ = prepare_features(train_df, feature_columns=feature_cols, allow_ablation=False)
    X_hold, _ = prepare_features(holdout_df, feature_columns=feature_cols, allow_ablation=False)
    y_train = train_df[REGRESSION_TARGET_COLUMN].astype(float)
    y_hold = holdout_df[REGRESSION_TARGET_COLUMN].astype(float)

    models_out: dict[str, Any] = {}
    for model_name in model_names:
        est = build_regressor_estimator(model_name, feature_cols, cfg=cfg)
        est.fit(X_train, y_train)
        preds = np.clip(est.predict(X_hold), 0.0, None)
        models_out[model_name] = {
            "metrics": compute_regression_metrics(y_hold, preds),
        }

    return {
        "n_train_rows": int(len(train_df)),
        "n_holdout_rows": int(len(holdout_df)),
        "n_train_groups": int(train_df[cfg.group_column].nunique()),
        "n_holdout_groups": int(holdout_df[cfg.group_column].nunique()),
        "models": models_out,
    }


def train_and_evaluate_regression(
    config: MLConfig = DEFAULT_ML_CONFIG,
    save_artifacts: bool = True,
    bundle_path: Path | None = None,
    report_path: Path | None = None,
) -> dict[str, Any]:
    """Train, evaluate, select, and persist the NOC x Sport medal-count regressor."""
    out_bundle = bundle_path or DEFAULT_REGRESSION_BUNDLE_PATH
    out_report = report_path or DEFAULT_REGRESSION_REPORT_PATH

    df = build_noc_sport_dataset(validate=True)
    validation_summary = validate_participating_delegations(df)

    train_df, holdout_df = make_country_grouped_holdout(
        df,
        n_splits=config.n_holdout_splits,
        holdout_fold=0,
        random_state=config.random_state,
        group_col=config.group_column,
    )

    primary_cv = run_grouped_regression_cv(
        train_df,
        feature_cols=PRIMARY_FEATURES,
        group_col=config.group_column,
        n_splits=config.n_cv_folds,
        cfg=config,
    )
    holdout_eval = evaluate_regression_holdout(
        train_df=train_df,
        holdout_df=holdout_df,
        feature_cols=PRIMARY_FEATURES,
        cfg=config,
    )
    selected_model_name = select_best_regressor(primary_cv)

    X_full, _ = prepare_features(df, feature_columns=PRIMARY_FEATURES, allow_ablation=False)
    y_full = df[REGRESSION_TARGET_COLUMN].astype(float)
    serving_models: dict[str, Any] = {}
    for name in REGRESSION_MODELS:
        est = build_regressor_estimator(name, PRIMARY_FEATURES, cfg=config)
        est.fit(X_full, y_full)
        serving_models[name] = est

    y_counts = df[REGRESSION_TARGET_COLUMN]
    report_payload: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "target_column": REGRESSION_TARGET_COLUMN,
        "target_unit": "Awarded event medals in medals.csv per (country_code, discipline) delegation",
        "scope_disclaimer": SCOPE_DISCLAIMER,
        "dataset_validation": asdict(validation_summary),
        "target_distribution": {
            "n_rows": int(len(y_counts)),
            "zero_fraction": float((y_counts == 0).mean()),
            "mean": float(y_counts.mean()),
            "std": float(y_counts.std(ddof=0)),
            "median": float(y_counts.median()),
            "max": int(y_counts.max()),
        },
        "distribution_notes": (
            "76.2% of NOC x Sport delegations win 0 medals while top delegations win up to 34 "
            "(USA Athletics). Consequently, zero-slice MAE is low, positive-slice MAE is higher, "
            "and RMSE penalizes large-delegation errors much more heavily than MAE."
        ),
        "primary_cv": primary_cv,
        "holdout_evaluation": holdout_eval,
        "selected_model_name": selected_model_name,
    }

    if save_artifacts:
        out_report.parent.mkdir(parents=True, exist_ok=True)
        out_report.write_text(json.dumps(report_payload, indent=2), encoding="utf-8")

        out_bundle.parent.mkdir(parents=True, exist_ok=True)
        bundle = {
            "selected_model_name": selected_model_name,
            "selected_model": serving_models[selected_model_name],
            "serving_models": serving_models,
            "feature_columns": list(PRIMARY_FEATURES),
            "report": report_payload,
        }
        joblib.dump(bundle, out_bundle)

    return report_payload


@lru_cache(maxsize=4)
def _load_regression_bundle_cached(resolved_path: str) -> dict[str, Any]:
    return joblib.load(resolved_path)


def load_regression_bundle(
    bundle_path: Path | None = None,
    auto_train_if_missing: bool = False,
) -> tuple[dict[str, Any], str]:
    """Load the serialized medal-count regression bundle, training if requested."""
    candidate = Path(bundle_path) if bundle_path is not None else DEFAULT_REGRESSION_BUNDLE_PATH
    if candidate.exists():
        return _load_regression_bundle_cached(str(candidate.resolve())), "saved_bundle"

    if not auto_train_if_missing:
        raise FileNotFoundError(
            f"Regression bundle not found at {candidate}. Run `python -m src.ml.regression` first."
        )

    train_and_evaluate_regression(save_artifacts=True, bundle_path=candidate)
    _load_regression_bundle_cached.cache_clear()
    return _load_regression_bundle_cached(str(candidate.resolve())), "trained_on_demand"


def predict_expected_medals(
    input_payload: dict[str, Any],
    model_name: str | None = None,
    bundle_path: Path | None = None,
    auto_train_if_missing: bool = True,
) -> RegressionPredictionResult:
    """Predict non-negative expected medal count for a single NOC x Sport delegation."""
    from src.ml.predict import _validate_and_frame_inputs

    bundle, source = load_regression_bundle(
        bundle_path=bundle_path,
        auto_train_if_missing=auto_train_if_missing,
    )
    chosen_name = model_name or bundle["selected_model_name"]
    serving_models = bundle.get("serving_models", {})
    if chosen_name not in serving_models:
        raise ValueError(f"Unsupported regression model: {chosen_name}")

    row_df = _validate_and_frame_inputs(input_payload)
    raw_pred = float(serving_models[chosen_name].predict(row_df[list(PRIMARY_FEATURES)])[0])
    return RegressionPredictionResult(
        expected_medals=max(0.0, raw_pred),
        model_name=chosen_name,
        model_source=source,
    )


if __name__ == "__main__":
    report = train_and_evaluate_regression(save_artifacts=True)
    print(f"Regression training completed (selected={report['selected_model_name']})")
    for name in REGRESSION_MODELS:
        cv = report["primary_cv"]["models"][name]["fold_summary"]
        ho = report["holdout_evaluation"]["models"][name]["metrics"]
        print(
            f"  {name:30s} | CV MAE={cv['mae']['mean']:.4f} | CV Deviance={cv['poisson_deviance']['mean']:.4f} "
            f"| Holdout MAE={ho['mae']:.4f} | Holdout Deviance={ho['poisson_deviance']:.4f} | RMSE={ho['rmse']:.4f}"
        )
