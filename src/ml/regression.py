"""Count regression pipeline for Paris 2024 NOC x Sport medal counts (`n_medals`)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from functools import lru_cache
import json
import os
from pathlib import Path
from typing import Any, Sequence

from dotenv import load_dotenv
import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import shap
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, PoissonRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_poisson_deviance,
    root_mean_squared_error,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
import wandb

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
from src.ml.evaluate import (
    aggregate_encoded_contributions,
    build_linear_preprocessor,
    build_tree_preprocessor,
)
from src.ml.features import (
    assert_group_isolation,
    build_noc_sport_dataset,
    get_sport_event_counts,
    make_country_grouped_holdout,
    prepare_features,
    validate_participating_delegations,
)


REGRESSION_MODELS: tuple[str, ...] = (
    "dummy_mean",
    "poisson_regressor",
    "hist_gradient_boosting_poisson",
    "hurdle_poisson",
)


@dataclass(frozen=True)
class RegressionPredictionResult:
    """Structured expected-medal-count prediction for one NOC x Sport delegation."""

    expected_medals: float
    model_name: str
    model_source: str
    explanation: dict[str, float] = field(default_factory=dict)
    explanation_unit: str = ""
    interval_low: float = 0.0
    interval_high: float = 0.0
    interval_level: float = 0.80


class HurdlePoissonRegressor(BaseEstimator, RegressorMixin):
    """Two-stage zero-inflated count model: P(medal >= 1) * E[n_medals | medal >= 1]."""

    __module__ = "src.ml.regression"

    def __init__(
        self,
        feature_cols: Sequence[str] = PRIMARY_FEATURES,
        logreg_c: float = 0.5,
        random_state: int = 42,
    ) -> None:
        self.feature_cols = list(feature_cols)
        self.logreg_c = logreg_c
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> "HurdlePoissonRegressor":
        y_arr = np.asarray(y, dtype=float)
        y_bin = (y_arr >= 1.0).astype(int)
        self.stage1_ = Pipeline(
            [
                ("prep", build_linear_preprocessor(self.feature_cols)),
                (
                    "clf",
                    LogisticRegression(
                        C=self.logreg_c,
                        max_iter=1000,
                        random_state=self.random_state,
                    ),
                ),
            ]
        )
        self.stage1_.fit(X, y_bin)

        pos_mask = y_arr >= 1.0
        self.stage2_ = Pipeline(
            [
                ("prep", build_tree_preprocessor(self.feature_cols)),
                (
                    "reg",
                    HistGradientBoostingRegressor(
                        loss="poisson",
                        max_depth=3,
                        learning_rate=0.05,
                        max_iter=150,
                        min_samples_leaf=10,
                        l2_regularization=1.0,
                        random_state=self.random_state,
                    ),
                ),
            ]
        )
        X_pos = X.iloc[pos_mask] if hasattr(X, "iloc") else X[pos_mask]
        self.stage2_.fit(X_pos, y_arr[pos_mask])
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        p_pos = self.stage1_.predict_proba(X)[:, 1]
        cond_medals = np.clip(self.stage2_.predict(X), 1.0, None)
        return np.clip(p_pos * cond_medals, 0.0, None)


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
    if model_name == "hurdle_poisson":
        return HurdlePoissonRegressor(
            feature_cols=feature_cols,
            logreg_c=float(cfg.logreg_params.get("C", 0.5)),
            random_state=cfg.random_state,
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
        name
        for name in ("poisson_regressor", "hist_gradient_boosting_poisson", "hurdle_poisson")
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


def _conformal_stratum(pred: float) -> str:
    """Bucket predicted count into Mondrian conformal strata."""
    if pred < 0.25:
        return "low"
    if pred < 1.0:
        return "mid"
    return "high"


def compute_mondrian_conformal_quantiles(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | Sequence[float],
    alpha: float = 0.20,
) -> dict[str, Any]:
    """Compute finite-sample Mondrian split-conformal residual quantiles per count stratum."""
    y_arr = np.asarray(y_true, dtype=float)
    p_arr = np.clip(np.asarray(y_pred, dtype=float), 0.0, None)
    abs_err = np.abs(y_arr - p_arr)

    def _finite_quantile(scores: np.ndarray) -> float:
        n = len(scores)
        if n == 0:
            return 0.0
        level = min(1.0, float(np.ceil((n + 1) * (1.0 - alpha)) / n))
        return float(np.quantile(scores, level, method="higher"))

    global_q = _finite_quantile(abs_err)
    strata = np.array([_conformal_stratum(float(v)) for v in p_arr])
    bin_quantiles: dict[str, float] = {}
    bin_counts: dict[str, int] = {}
    for label in ("low", "mid", "high"):
        mask = strata == label
        bin_counts[label] = int(mask.sum())
        bin_quantiles[label] = round(
            _finite_quantile(abs_err[mask]) if int(mask.sum()) >= 15 else global_q,
            4,
        )

    return {
        "alpha": float(alpha),
        "level": float(1.0 - alpha),
        "global_q": round(global_q, 4),
        "bin_quantiles": bin_quantiles,
        "bin_counts": bin_counts,
    }


def apply_conformal_interval(
    pred: float,
    conformal_cfg: dict[str, Any] | None,
) -> tuple[float, float]:
    """Compute non-negative Mondrian conformal interval [low, high] for a point count."""
    val = max(0.0, float(pred))
    if not conformal_cfg:
        return round(val, 2), round(val, 2)
    stratum = _conformal_stratum(val)
    q = float(
        conformal_cfg.get("bin_quantiles", {}).get(
            stratum, conformal_cfg.get("global_q", 0.0)
        )
    )
    return round(max(0.0, val - q), 2), round(val + q, 2)


def evaluate_conformal_coverage(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | Sequence[float],
    conformal_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Measure empirical holdout coverage and average interval width."""
    y_arr = np.asarray(y_true, dtype=float)
    p_arr = np.clip(np.asarray(y_pred, dtype=float), 0.0, None)
    covered = []
    widths = []
    for yt, yp in zip(y_arr, p_arr):
        lo, hi = apply_conformal_interval(float(yp), conformal_cfg)
        covered.append(lo <= float(yt) <= hi)
        widths.append(hi - lo)
    return {
        "target_level": float(conformal_cfg.get("level", 0.80)),
        "empirical_coverage": round(float(np.mean(covered)) if covered else 0.0, 4),
        "mean_interval_width": round(float(np.mean(widths)) if widths else 0.0, 4),
        "n_eval": int(len(y_arr)),
    }


def compute_oof_regression_audit(
    df: pd.DataFrame,
    model_name: str,
    feature_cols: Sequence[str] = PRIMARY_FEATURES,
    cfg: MLConfig = DEFAULT_ML_CONFIG,
) -> dict[str, Any]:
    """Compute country-grouped OOF expected counts & residuals across all 2,059 rows."""
    X_all, _ = prepare_features(df, feature_columns=feature_cols, allow_ablation=False)
    y_count = df[REGRESSION_TARGET_COLUMN].astype(float)
    y_strat = df[TARGET_COLUMN].astype(int)
    groups = df[cfg.group_column].astype(str)

    splitter = StratifiedGroupKFold(
        n_splits=cfg.n_cv_folds, shuffle=True, random_state=cfg.random_state
    )
    oof_pred = np.zeros(len(df), dtype=float)
    for tr_idx, va_idx in splitter.split(X_all, y_strat, groups=groups):
        assert_group_isolation(df.iloc[tr_idx], df.iloc[va_idx], group_col=cfg.group_column)
        est = build_regressor_estimator(model_name, feature_cols, cfg=cfg)
        est.fit(X_all.iloc[tr_idx], y_count.iloc[tr_idx])
        oof_pred[va_idx] = np.clip(est.predict(X_all.iloc[va_idx]), 0.0, None)

    audit_df = df[
        [
            "country_code",
            "country",
            "discipline",
            "continent",
            "n_athletes",
            "sport_n_events",
            "n_medals",
        ]
    ].copy()
    audit_df["oof_expected_medals"] = np.round(oof_pred, 2)
    audit_df["residual"] = np.round(audit_df["n_medals"] - audit_df["oof_expected_medals"], 2)

    q_oof = compute_mondrian_conformal_quantiles(
        audit_df["n_medals"].astype(float),
        audit_df["oof_expected_medals"].astype(float),
        alpha=0.20,
    )
    outside_flags = []
    for yt, yp in zip(audit_df["n_medals"].astype(float), audit_df["oof_expected_medals"].astype(float)):
        lo, hi = apply_conformal_interval(float(yp), q_oof)
        outside_flags.append(bool(float(yt) < lo - 1e-9 or float(yt) > hi + 1e-9))
    audit_df["outside_80_conformal"] = outside_flags

    def _to_records(sub: pd.DataFrame) -> list[dict[str, Any]]:
        return [
            {
                "country_code": str(r.country_code),
                "country": str(r.country),
                "discipline": str(r.discipline),
                "continent": str(r.continent),
                "n_athletes": int(r.n_athletes),
                "actual_medals": int(r.n_medals),
                "oof_expected_medals": float(r.oof_expected_medals),
                "residual": float(r.residual),
            }
            for r in sub.itertuples()
        ]

    top_over = audit_df.sort_values(["residual", "n_medals"], ascending=[False, False]).head(10)
    top_under = audit_df.sort_values(["residual", "oof_expected_medals"], ascending=[True, False]).head(10)

    noc_summary = (
        audit_df.groupby(["country_code", "country", "continent"], as_index=False)
        .agg(
            n_sports=("discipline", "nunique"),
            actual_medals=("n_medals", "sum"),
            oof_expected_medals=("oof_expected_medals", "sum"),
            net_residual=("residual", "sum"),
            surprising_sports=("outside_80_conformal", "sum"),
        )
        .assign(
            oof_expected_medals=lambda d: d["oof_expected_medals"].round(2),
            net_residual=lambda d: d["net_residual"].round(2),
            surprising_sports=lambda d: d["surprising_sports"].astype(int),
        )
    )
    all_noc_records = noc_summary.sort_values(
        ["net_residual", "actual_medals"], ascending=[False, False]
    ).to_dict("records")
    noc_over = noc_summary.sort_values("net_residual", ascending=False).head(10).to_dict("records")
    noc_under = noc_summary.sort_values("net_residual", ascending=True).head(10).to_dict("records")

    return {
        "model_name": model_name,
        "top_delegation_overperformers": _to_records(top_over),
        "top_delegation_underperformers": _to_records(top_under),
        "top_noc_overperformers": noc_over,
        "top_noc_underperformers": noc_under,
        "all_noc_residuals": all_noc_records,
    }


def train_and_evaluate_regression(
    config: MLConfig = DEFAULT_ML_CONFIG,
    offline: bool = False,
    save_artifacts: bool = True,
    bundle_path: Path | None = None,
    report_path: Path | None = None,
) -> dict[str, Any]:
    """Train, evaluate, select, and persist the NOC x Sport medal-count regressor."""
    load_dotenv()
    api_key = "" if offline else os.getenv("WANDB_API_KEY", "").strip()
    project = os.getenv("WANDB_PROJECT", "paris2024-olympics-ml")
    entity = os.getenv("WANDB_ENTITY") or None
    wandb_mode = "online" if api_key else "disabled"

    if api_key:
        wandb.login(relogin=False)

    experiment_group = f"noc-sport-reg-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}"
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

    # Calibrate 80% Mondrian conformal intervals strictly on 80% train OOF predictions,
    # then verify empirical coverage on the untouched 20% holdout NOCs.
    X_tr_ho, _ = prepare_features(train_df, feature_columns=PRIMARY_FEATURES, allow_ablation=False)
    y_tr_ho = train_df[REGRESSION_TARGET_COLUMN].astype(float)
    X_te_ho, _ = prepare_features(holdout_df, feature_columns=PRIMARY_FEATURES, allow_ablation=False)
    y_te_ho = holdout_df[REGRESSION_TARGET_COLUMN].astype(float)

    splitter = StratifiedGroupKFold(
        n_splits=config.n_cv_folds, shuffle=True, random_state=config.random_state
    )
    tr_oof_preds = np.zeros(len(train_df), dtype=float)
    for tr_i, va_i in splitter.split(
        X_tr_ho, train_df[TARGET_COLUMN].astype(int), groups=train_df[config.group_column].astype(str)
    ):
        est_fold = build_regressor_estimator(selected_model_name, PRIMARY_FEATURES, cfg=config)
        est_fold.fit(X_tr_ho.iloc[tr_i], y_tr_ho.iloc[tr_i])
        tr_oof_preds[va_i] = np.clip(est_fold.predict(X_tr_ho.iloc[va_i]), 0.0, None)

    conformal_quantiles: dict[str, dict[str, Any]] = {}
    conformal_holdout: dict[str, dict[str, Any]] = {}
    for m_name in REGRESSION_MODELS:
        if m_name == selected_model_name:
            oof_arr = tr_oof_preds
        else:
            oof_arr = np.zeros(len(train_df), dtype=float)
            for tr_i, va_i in splitter.split(
                X_tr_ho,
                train_df[TARGET_COLUMN].astype(int),
                groups=train_df[config.group_column].astype(str),
            ):
                est_f = build_regressor_estimator(m_name, PRIMARY_FEATURES, cfg=config)
                est_f.fit(X_tr_ho.iloc[tr_i], y_tr_ho.iloc[tr_i])
                oof_arr[va_i] = np.clip(est_f.predict(X_tr_ho.iloc[va_i]), 0.0, None)
        q_cfg = compute_mondrian_conformal_quantiles(y_tr_ho, oof_arr, alpha=0.20)
        est_ho = build_regressor_estimator(m_name, PRIMARY_FEATURES, cfg=config)
        est_ho.fit(X_tr_ho, y_tr_ho)
        ho_preds = np.clip(est_ho.predict(X_te_ho), 0.0, None)
        conformal_quantiles[m_name] = q_cfg
        conformal_holdout[m_name] = evaluate_conformal_coverage(y_te_ho, ho_preds, q_cfg)

    oof_residual_audit = compute_oof_regression_audit(
        df, model_name=selected_model_name, feature_cols=PRIMARY_FEATURES, cfg=config
    )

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
        "conformal_intervals": {
            "quantiles_by_model": conformal_quantiles,
            "holdout_coverage": conformal_holdout,
        },
        "oof_residual_audit": oof_residual_audit,
        "selected_model_name": selected_model_name,
        "wandb_mode": wandb_mode,
        "experiment_group": experiment_group,
    }

    if save_artifacts:
        out_report.parent.mkdir(parents=True, exist_ok=True)
        out_report.write_text(json.dumps(report_payload, indent=2), encoding="utf-8")

        out_bundle.parent.mkdir(parents=True, exist_ok=True)
        bundle = {
            "selected_model_name": selected_model_name,
            "selected_model": serving_models[selected_model_name],
            "serving_models": serving_models,
            "conformal_quantiles": conformal_quantiles,
            "feature_columns": list(PRIMARY_FEATURES),
            "sport_event_counts": get_sport_event_counts(),
            "report": report_payload,
        }
        joblib.dump(bundle, out_bundle)

    for model_name in REGRESSION_MODELS:
        run = wandb.init(
            project=project,
            entity=entity,
            group=experiment_group,
            name=f"{model_name}-reg",
            job_type="train-eval-regression",
            tags=["milestone-3b", "noc-sport", "regression", model_name],
            config={
                **asdict(config),
                "task_type": "regression",
                "target_column": REGRESSION_TARGET_COLUMN,
                "model_name": model_name,
            },
            mode=wandb_mode,
            reinit="finish_previous",
        )
        try:
            m_cv = primary_cv["models"][model_name]
            for fm in m_cv["fold_metrics"]:
                run.log(
                    {
                        "fold": fm["fold"],
                        "fold/mae": fm["mae"],
                        "fold/poisson_deviance": fm["poisson_deviance"],
                        "fold/rmse": fm["rmse"],
                        "fold/spearman_rho": fm["spearman_rho"],
                    }
                )
            ho_m = holdout_eval["models"][model_name]["metrics"]
            run.log(
                {
                    "cv/poisson_deviance_mean": m_cv["fold_summary"]["poisson_deviance"]["mean"],
                    "cv/mae_mean": m_cv["fold_summary"]["mae"]["mean"],
                    "cv/rmse_mean": m_cv["fold_summary"]["rmse"]["mean"],
                    "cv/spearman_rho_mean": m_cv["fold_summary"]["spearman_rho"]["mean"],
                    "holdout/poisson_deviance": ho_m["poisson_deviance"],
                    "holdout/mae": ho_m["mae"],
                    "holdout/rmse": ho_m["rmse"],
                    "holdout/spearman_rho": ho_m["spearman_rho"],
                }
            )
            if model_name == selected_model_name and save_artifacts and out_bundle.exists():
                reg_art = wandb.Artifact(
                    name="paris2024-noc-sport-regressor",
                    type="model",
                    description=f"Selected {selected_model_name} count regressor for Paris 2024 NOC x Sport n_medals.",
                    metadata={
                        "selected_model_name": selected_model_name,
                        "holdout_poisson_deviance": ho_m["poisson_deviance"],
                        "holdout_mae": ho_m["mae"],
                    },
                )
                reg_art.add_file(str(out_bundle))
                if out_report.exists():
                    reg_art.add_file(str(out_report))
                logged_reg = run.log_artifact(reg_art)
                run.link_artifact(
                    logged_reg or reg_art,
                    target_path="wandb-registry-model/paris2024-noc-sport-regressor",
                )
        finally:
            run.finish()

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


def _explain_regression_row(
    estimator: Any,
    model_name: str,
    X_row: pd.DataFrame,
) -> tuple[dict[str, float], str]:
    """Compute per-feature local explanations for the selected count regressor."""
    if model_name == "poisson_regressor":
        prep = estimator.named_steps["prep"]
        reg = estimator.named_steps["reg"]
        enc_names = list(prep.get_feature_names_out())
        x_enc = np.asarray(prep.transform(X_row))[0]
        contribs = x_enc * reg.coef_
        return (
            aggregate_encoded_contributions(enc_names, contribs, PRIMARY_FEATURES),
            "log-count contribution (PoissonRegressor)",
        )
    if model_name == "hist_gradient_boosting_poisson":
        prep = estimator.named_steps["prep"]
        reg = estimator.named_steps["reg"]
        enc_names = list(prep.get_feature_names_out())
        x_enc = prep.transform(X_row)
        explainer = shap.TreeExplainer(reg)
        sv = np.asarray(explainer.shap_values(x_enc), dtype=float)
        sv_row = sv[0] if sv.ndim >= 2 else sv
        return (
            aggregate_encoded_contributions(enc_names, sv_row, PRIMARY_FEATURES),
            f"TreeSHAP log-count contribution (shap {shap.__version__})",
        )
    if model_name == "hurdle_poisson":
        # Combine Stage 1 occurrence log-odds + Stage 2 conditional TreeSHAP log-count
        s1_prep = estimator.stage1_.named_steps["prep"]
        s1_clf = estimator.stage1_.named_steps["clf"]
        s1_names = list(s1_prep.get_feature_names_out())
        s1_x = np.asarray(s1_prep.transform(X_row))[0]
        s1_agg = aggregate_encoded_contributions(s1_names, s1_x * s1_clf.coef_[0], PRIMARY_FEATURES)

        s2_prep = estimator.stage2_.named_steps["prep"]
        s2_reg = estimator.stage2_.named_steps["reg"]
        s2_names = list(s2_prep.get_feature_names_out())
        s2_x = s2_prep.transform(X_row)
        sv = np.asarray(shap.TreeExplainer(s2_reg).shap_values(s2_x), dtype=float)
        sv_row = sv[0] if sv.ndim >= 2 else sv
        s2_agg = aggregate_encoded_contributions(s2_names, sv_row, PRIMARY_FEATURES)

        combined = {
            k: round(float(s1_agg.get(k, 0.0) + s2_agg.get(k, 0.0)), 5)
            for k in PRIMARY_FEATURES
        }
        return (
            combined,
            f"combined hurdle log-scale contribution (Stage 1 log-odds + Stage 2 TreeSHAP)",
        )
    return {col: 0.0 for col in PRIMARY_FEATURES}, "baseline mean (no feature effects)"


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

    row_df = _validate_and_frame_inputs(
        input_payload,
        sport_event_counts=bundle.get("sport_event_counts"),
    )
    estimator = serving_models[chosen_name]
    raw_pred = max(0.0, float(estimator.predict(row_df[list(PRIMARY_FEATURES)])[0]))
    explanation, expl_unit = _explain_regression_row(estimator, chosen_name, row_df[list(PRIMARY_FEATURES)])
    conformal_cfg = bundle.get("conformal_quantiles", {}).get(chosen_name)
    lo, hi = apply_conformal_interval(raw_pred, conformal_cfg)
    return RegressionPredictionResult(
        expected_medals=raw_pred,
        model_name=chosen_name,
        model_source=source,
        explanation=explanation,
        explanation_unit=expl_unit,
        interval_low=lo,
        interval_high=hi,
        interval_level=float((conformal_cfg or {}).get("level", 0.80)),
    )


if __name__ == "__main__":
    from src.ml.regression import train_and_evaluate_regression as _train_reg

    report = _train_reg(save_artifacts=True)
    print(f"Regression training completed (selected={report['selected_model_name']})")
    for name in REGRESSION_MODELS:
        cv = report["primary_cv"]["models"][name]["fold_summary"]
        ho = report["holdout_evaluation"]["models"][name]["metrics"]
        print(
            f"  {name:30s} | CV MAE={cv['mae']['mean']:.4f} | CV Deviance={cv['poisson_deviance']['mean']:.4f} "
            f"| Holdout MAE={ho['mae']:.4f} | Holdout Deviance={ho['poisson_deviance']:.4f} | RMSE={ho['rmse']:.4f}"
        )
