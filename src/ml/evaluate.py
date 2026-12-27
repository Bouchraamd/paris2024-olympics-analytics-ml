"""Leakage-safe model pipelines, grouped cross-validation, calibration, and explainability."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd
import shap
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.ml.config import (
    DEFAULT_ML_CONFIG,
    GROUP_COLUMN,
    MLConfig,
    PRIMARY_CATEGORICAL_FEATURES,
    PRIMARY_FEATURES,
    RANDOM_STATE,
    TARGET_COLUMN,
)
from src.ml.features import assert_group_isolation, prepare_features

COUNT_FEATURES = (
    "sport_n_events",
    "n_athletes",
    "noc_total_athletes",
    "noc_n_sports",
    "n_unique_events_entered",
)
CORRELATED_SIZE_BLOCK = ("n_athletes", "noc_total_athletes", "noc_n_sports")


def build_linear_preprocessor(feature_cols: Sequence[str]) -> ColumnTransformer:
    """Preprocessor for LogisticRegression with log1p on skewed count features."""
    cat_cols = [c for c in PRIMARY_CATEGORICAL_FEATURES if c in feature_cols]
    count_cols = [c for c in COUNT_FEATURES if c in feature_cols]
    other_num_cols = [c for c in feature_cols if c not in cat_cols and c not in count_cols]

    transformers: list[tuple[str, Any, list[str]]] = []
    if cat_cols:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="constant", fill_value="Unknown")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                cat_cols,
            )
        )
    if count_cols:
        transformers.append(
            (
                "count_num",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median")),
                        ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                        ("scale", StandardScaler()),
                    ]
                ),
                count_cols,
            )
        )
    if other_num_cols:
        transformers.append(
            (
                "other_num",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler()),
                    ]
                ),
                other_num_cols,
            )
        )
    return ColumnTransformer(transformers=transformers, verbose_feature_names_out=True)


def build_tree_preprocessor(feature_cols: Sequence[str]) -> ColumnTransformer:
    """Preprocessor for HistGradientBoosting with dense one-hot encoding (TreeSHAP-safe)."""
    cat_cols = [c for c in PRIMARY_CATEGORICAL_FEATURES if c in feature_cols]
    num_cols = [c for c in feature_cols if c not in cat_cols]

    transformers: list[tuple[str, Any, list[str]]] = []
    if cat_cols:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="constant", fill_value="Unknown")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                cat_cols,
            )
        )
    if num_cols:
        transformers.append(
            (
                "num",
                SimpleImputer(strategy="median"),
                num_cols,
            )
        )
    return ColumnTransformer(transformers=transformers, verbose_feature_names_out=True)


def build_uncalibrated_estimator(
    model_name: str,
    feature_cols: Sequence[str],
    cfg: MLConfig = DEFAULT_ML_CONFIG,
) -> Any:
    """Construct one of the three authorized uncalibrated estimator pipelines."""
    if model_name == "dummy_prior":
        return DummyClassifier(strategy="prior")
    if model_name == "logistic_regression":
        return Pipeline(
            [
                ("prep", build_linear_preprocessor(feature_cols)),
                ("clf", LogisticRegression(**cfg.logreg_params)),
            ]
        )
    if model_name == "hist_gradient_boosting":
        return Pipeline(
            [
                ("prep", build_tree_preprocessor(feature_cols)),
                ("clf", HistGradientBoostingClassifier(**cfg.hgb_params)),
            ]
        )
    raise ValueError(f"Unsupported model_name: {model_name}")


def fit_model_for_split(
    model_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    groups_train: pd.Series,
    feature_cols: Sequence[str],
    cfg: MLConfig = DEFAULT_ML_CONFIG,
    calibrate_hgb: bool = True,
) -> Any:
    """Fit a model strictly inside a training split (with group-aware Platt calibration for HGB)."""
    base = build_uncalibrated_estimator(model_name, feature_cols, cfg=cfg)
    if model_name == "hist_gradient_boosting" and calibrate_hgb:
        n_groups = int(pd.Series(groups_train).nunique())
        n_cal_splits = min(3, n_groups)
        if n_cal_splits >= 2:
            cal_splitter = StratifiedGroupKFold(n_splits=n_cal_splits)
            cal_splits = list(cal_splitter.split(X_train, y_train, groups=groups_train))
            calibrated = CalibratedClassifierCV(
                estimator=base,
                method="sigmoid",
                cv=cal_splits,
            )
            calibrated.fit(X_train, y_train)
            return calibrated
    base.fit(X_train, y_train)
    return base


def compute_classification_metrics(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute imbalance-aware discrimination, threshold, and calibration metrics."""
    y_arr = np.asarray(y_true, dtype=int)
    probs = np.clip(np.asarray(y_prob, dtype=float), 1e-7, 1.0 - 1e-7)
    preds = (probs >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_arr, preds, labels=[0, 1]).ravel()
    prob_true, prob_pred = calibration_curve(
        y_arr, probs, n_bins=min(8, max(3, len(np.unique(probs)))), strategy="quantile"
    )
    return {
        "threshold": round(float(threshold), 4),
        "pr_auc": float(average_precision_score(y_arr, probs)),
        "roc_auc": float(roc_auc_score(y_arr, probs)),
        "precision": float(precision_score(y_arr, preds, zero_division=0)),
        "recall": float(recall_score(y_arr, preds, zero_division=0)),
        "f1": float(f1_score(y_arr, preds, zero_division=0)),
        "accuracy": float(accuracy_score(y_arr, preds)),
        "brier_score": float(brier_score_loss(y_arr, probs)),
        "log_loss": float(log_loss(y_arr, probs, labels=[0, 1])),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "calibration_curve": {
            "prob_true": [round(float(x), 4) for x in prob_true],
            "prob_pred": [round(float(x), 4) for x in prob_pred],
        },
    }


def find_optimal_f1_threshold(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray,
) -> float:
    """Select the probability threshold maximizing F1 strictly on OOF CV predictions."""
    y_arr = np.asarray(y_true, dtype=int)
    probs = np.asarray(y_prob, dtype=float)
    best_thresh = 0.5
    best_f1 = -1.0
    for thresh in np.linspace(0.15, 0.75, 61):
        score = f1_score(y_arr, (probs >= thresh).astype(int), zero_division=0)
        if score > best_f1:
            best_f1 = float(score)
            best_thresh = float(thresh)
    return round(best_thresh, 3)


def run_grouped_cv(
    df: pd.DataFrame,
    feature_cols: Sequence[str] = PRIMARY_FEATURES,
    group_col: str = GROUP_COLUMN,
    n_splits: int = 5,
    cfg: MLConfig = DEFAULT_ML_CONFIG,
    allow_ablation: bool = False,
    model_names: Sequence[str] = ("dummy_prior", "logistic_regression", "hist_gradient_boosting"),
) -> dict[str, Any]:
    """Run leakage-free StratifiedGroupKFold CV and return fold + OOF metrics."""
    X_all, y_all = prepare_features(df, feature_columns=feature_cols, allow_ablation=allow_ablation)
    assert y_all is not None
    groups = df[group_col].astype(str)

    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=cfg.random_state)
    splits = list(splitter.split(X_all, y_all, groups=groups))

    fold_audit: list[dict[str, Any]] = []
    for fold_idx, (tr_idx, va_idx) in enumerate(splits):
        assert_group_isolation(df.iloc[tr_idx], df.iloc[va_idx], group_col=group_col)
        fold_audit.append(
            {
                "fold": fold_idx,
                "n_train_rows": int(len(tr_idx)),
                "n_val_rows": int(len(va_idx)),
                "n_train_groups": int(groups.iloc[tr_idx].nunique()),
                "n_val_groups": int(groups.iloc[va_idx].nunique()),
                "n_train_pos": int(y_all.iloc[tr_idx].sum()),
                "n_val_pos": int(y_all.iloc[va_idx].sum()),
                "val_pos_rate": round(float(y_all.iloc[va_idx].mean()), 4),
            }
        )

    results: dict[str, Any] = {
        "group_column": group_col,
        "n_splits": n_splits,
        "feature_columns": list(feature_cols),
        "fold_audit": fold_audit,
        "models": {},
    }

    for model_name in model_names:
        oof_probs = np.zeros(len(df), dtype=float)
        fold_metrics: list[dict[str, Any]] = []

        for fold_idx, (tr_idx, va_idx) in enumerate(splits):
            X_tr, y_tr = X_all.iloc[tr_idx], y_all.iloc[tr_idx]
            X_va, y_va = X_all.iloc[va_idx], y_all.iloc[va_idx]
            g_tr = groups.iloc[tr_idx]

            est = fit_model_for_split(
                model_name=model_name,
                X_train=X_tr,
                y_train=y_tr,
                groups_train=g_tr,
                feature_cols=feature_cols,
                cfg=cfg,
                calibrate_hgb=True,
            )
            va_prob = est.predict_proba(X_va)[:, 1]
            oof_probs[va_idx] = va_prob

            fm = compute_classification_metrics(y_va, va_prob, threshold=0.5)
            fm["fold"] = fold_idx
            fm["n_val_groups"] = fold_audit[fold_idx]["n_val_groups"]
            fm["n_val_pos"] = fold_audit[fold_idx]["n_val_pos"]
            fold_metrics.append(fm)

        oof_thresh = 0.5 if model_name == "dummy_prior" else find_optimal_f1_threshold(y_all, oof_probs)
        oof_at_05 = compute_classification_metrics(y_all, oof_probs, threshold=0.5)
        oof_at_opt = compute_classification_metrics(y_all, oof_probs, threshold=oof_thresh)

        scalar_keys = ("pr_auc", "roc_auc", "precision", "recall", "f1", "accuracy", "brier_score", "log_loss")
        fold_summary = {
            k: {
                "mean": round(float(np.mean([m[k] for m in fold_metrics])), 4),
                "std": round(float(np.std([m[k] for m in fold_metrics])), 4),
            }
            for k in scalar_keys
        }

        results["models"][model_name] = {
            "fold_metrics": fold_metrics,
            "fold_summary": fold_summary,
            "oof_metrics_at_05": oof_at_05,
            "oof_optimal_threshold": oof_thresh,
            "oof_metrics_at_opt": oof_at_opt,
        }

    return results


def evaluate_holdout(
    train_df: pd.DataFrame,
    holdout_df: pd.DataFrame,
    oof_thresholds: dict[str, float],
    feature_cols: Sequence[str] = PRIMARY_FEATURES,
    cfg: MLConfig = DEFAULT_ML_CONFIG,
    allow_ablation: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Refit models on the 80% country train partition and evaluate on untouched 20% NOCs."""
    assert_group_isolation(train_df, holdout_df, group_col=cfg.group_column)
    X_tr, y_tr = prepare_features(train_df, feature_columns=feature_cols, allow_ablation=allow_ablation)
    X_te, y_te = prepare_features(holdout_df, feature_columns=feature_cols, allow_ablation=allow_ablation)
    assert y_tr is not None and y_te is not None
    g_tr = train_df[cfg.group_column].astype(str)

    holdout_metrics: dict[str, Any] = {
        "n_train_rows": int(len(train_df)),
        "n_holdout_rows": int(len(holdout_df)),
        "n_train_groups": int(train_df[cfg.group_column].nunique()),
        "n_holdout_groups": int(holdout_df[cfg.group_column].nunique()),
        "n_train_pos": int(y_tr.sum()),
        "n_holdout_pos": int(y_te.sum()),
        "holdout_pos_rate": round(float(y_te.mean()), 4),
        "models": {},
    }
    fitted_models: dict[str, Any] = {}

    for model_name in ("dummy_prior", "logistic_regression", "hist_gradient_boosting"):
        est = fit_model_for_split(
            model_name=model_name,
            X_train=X_tr,
            y_train=y_tr,
            groups_train=g_tr,
            feature_cols=feature_cols,
            cfg=cfg,
            calibrate_hgb=True,
        )
        fitted_models[model_name] = est
        te_prob = est.predict_proba(X_te)[:, 1]
        thresh = float(oof_thresholds.get(model_name, 0.5))
        holdout_metrics["models"][model_name] = {
            "metrics_at_05": compute_classification_metrics(y_te, te_prob, threshold=0.5),
            "metrics_at_cv_threshold": compute_classification_metrics(y_te, te_prob, threshold=thresh),
            "subgroup_metrics": compute_subgroup_metrics(holdout_df, te_prob, threshold=thresh),
        }

    return holdout_metrics, fitted_models


def _classify_sport_pool(n_events: float) -> str:
    """Bucket sports by pre-Games medal pool size."""
    if n_events <= 2:
        return "Small Pool (1-2 events)"
    if n_events <= 10:
        return "Medium Pool (3-10 events)"
    return "Large Pool (>10 events)"


def compute_subgroup_metrics(
    df_eval: pd.DataFrame,
    probs: np.ndarray | Sequence[float],
    threshold: float = 0.26,
) -> dict[str, list[dict[str, Any]]]:
    """Compute imbalance-aware classification metrics sliced by continent and sport pool size."""
    y_all = df_eval[TARGET_COLUMN].to_numpy(dtype=int)
    p_all = np.clip(np.asarray(probs, dtype=float), 1e-7, 1.0 - 1e-7)

    def _slice_table(group_series: pd.Series) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for grp_name, idx in group_series.groupby(group_series, sort=True).groups.items():
            pos_idx = df_eval.index.get_indexer(idx)
            y_sub = y_all[pos_idx]
            p_sub = p_all[pos_idx]
            n_pos = int(y_sub.sum())
            has_both = 0 < n_pos < len(y_sub)
            preds = (p_sub >= threshold).astype(int)
            rows.append(
                {
                    "subgroup": str(grp_name),
                    "n_rows": int(len(y_sub)),
                    "n_pos": n_pos,
                    "pos_rate": round(float(y_sub.mean()), 4),
                    "pr_auc": round(float(average_precision_score(y_sub, p_sub)), 4) if has_both else None,
                    "roc_auc": round(float(roc_auc_score(y_sub, p_sub)), 4) if has_both else None,
                    "brier_score": round(float(brier_score_loss(y_sub, p_sub)), 4),
                    "f1": round(float(f1_score(y_sub, preds, zero_division=0)), 4),
                }
            )
        return sorted(rows, key=lambda r: r["n_rows"], reverse=True)

    work = df_eval.reset_index(drop=True)
    sport_pool = work["sport_n_events"].apply(_classify_sport_pool) if "sport_n_events" in work.columns else pd.Series(["All"] * len(work))
    return {
        "by_continent": _slice_table(work["continent"].astype(str)),
        "by_sport_pool": _slice_table(sport_pool),
    }


def compute_oof_classification_audit(
    df: pd.DataFrame,
    feature_cols: Sequence[str] = PRIMARY_FEATURES,
    oof_thresholds: dict[str, float] | None = None,
    cfg: MLConfig = DEFAULT_ML_CONFIG,
) -> dict[str, Any]:
    """Generate strict country-grouped OOF probabilities across all 2,059 delegations."""
    X_all, y_all = prepare_features(df, feature_columns=feature_cols, allow_ablation=False)
    assert y_all is not None
    groups = df[cfg.group_column].astype(str)
    splitter = StratifiedGroupKFold(
        n_splits=cfg.n_cv_folds, shuffle=True, random_state=cfg.random_state
    )
    splits = list(splitter.split(X_all, y_all, groups=groups))

    fold_estimators: dict[str, list[Any]] = {}
    oof_probs_map: dict[str, np.ndarray] = {}
    oof_subgroups: dict[str, Any] = {}

    for model_name in ("logistic_regression", "hist_gradient_boosting"):
        oof_p = np.zeros(len(df), dtype=float)
        ests: list[Any] = []
        for tr_idx, va_idx in splits:
            assert_group_isolation(df.iloc[tr_idx], df.iloc[va_idx], group_col=cfg.group_column)
            est = fit_model_for_split(
                model_name=model_name,
                X_train=X_all.iloc[tr_idx],
                y_train=y_all.iloc[tr_idx],
                groups_train=groups.iloc[tr_idx],
                feature_cols=feature_cols,
                cfg=cfg,
                calibrate_hgb=True,
            )
            oof_p[va_idx] = est.predict_proba(X_all.iloc[va_idx])[:, 1]
            ests.append(est)
        fold_estimators[model_name] = ests
        oof_probs_map[model_name] = oof_p
        thr = float((oof_thresholds or {}).get(model_name, 0.26))
        oof_subgroups[model_name] = compute_subgroup_metrics(df, oof_p, threshold=thr)

    return {
        "oof_probs": oof_probs_map,
        "oof_subgroups": oof_subgroups,
        "fold_estimators": fold_estimators,
    }


def aggregate_encoded_contributions(
    encoded_names: Sequence[str],
    encoded_values: np.ndarray,
    raw_feature_names: Sequence[str],
) -> dict[str, float]:
    """Aggregate one-hot / transformed contributions back to original human-readable columns."""
    totals: dict[str, float] = {col: 0.0 for col in raw_feature_names}
    for feat_name, val in zip(encoded_names, encoded_values):
        raw_name = str(feat_name)
        if "__" in raw_name:
            raw_name = raw_name.split("__", 1)[1]
        matched = False
        for col in sorted(raw_feature_names, key=len, reverse=True):
            if raw_name == col or raw_name.startswith(f"{col}_"):
                totals[col] += float(val)
                matched = True
                break
        if not matched:
            totals[raw_name] = totals.get(raw_name, 0.0) + float(val)
    return {k: round(float(v), 5) for k, v in totals.items()}


def _block_permutation_pr_auc(
    estimator: Any,
    X_eval: pd.DataFrame,
    y_eval: pd.Series,
    cols_to_permute: Sequence[str],
    n_repeats: int = 20,
    random_state: int = RANDOM_STATE,
) -> dict[str, float]:
    """Jointly permute a block of correlated columns to measure combined PR-AUC impact."""
    rng = np.random.default_rng(random_state)
    base_probs = estimator.predict_proba(X_eval)[:, 1]
    base_score = float(average_precision_score(y_eval, base_probs))
    drops: list[float] = []
    for _ in range(n_repeats):
        X_perm = X_eval.copy()
        perm_idx = rng.permutation(len(X_perm))
        for col in cols_to_permute:
            X_perm[col] = X_perm[col].iloc[perm_idx].to_numpy()
        perm_probs = estimator.predict_proba(X_perm)[:, 1]
        drops.append(base_score - float(average_precision_score(y_eval, perm_probs)))
    return {
        "columns": list(cols_to_permute),
        "baseline_pr_auc": round(base_score, 4),
        "mean_pr_auc_drop": round(float(np.mean(drops)), 4),
        "std_pr_auc_drop": round(float(np.std(drops)), 4),
    }


def compute_explainability_summary(
    train_df: pd.DataFrame,
    holdout_df: pd.DataFrame,
    fitted_models: dict[str, Any],
    feature_cols: Sequence[str] = PRIMARY_FEATURES,
    cfg: MLConfig = DEFAULT_ML_CONFIG,
) -> dict[str, Any]:
    """Compute LogReg odds ratios, TreeSHAP summary, and grouped permutation importance."""
    X_tr, y_tr = prepare_features(train_df, feature_columns=feature_cols, allow_ablation=False)
    X_te, y_te = prepare_features(holdout_df, feature_columns=feature_cols, allow_ablation=False)
    assert y_tr is not None and y_te is not None

    # 1. Logistic Regression standardized coefficients & odds ratios
    lr_pipe = fitted_models["logistic_regression"]
    lr_names = lr_pipe.named_steps["prep"].get_feature_names_out()
    lr_coefs = lr_pipe.named_steps["clf"].coef_[0]
    lr_table = [
        {
            "feature": str(name),
            "coef_log_odds": round(float(c), 4),
            "odds_ratio": round(float(np.exp(c)), 4),
        }
        for name, c in sorted(zip(lr_names, lr_coefs), key=lambda x: abs(x[1]), reverse=True)
    ]

    # 2. Uncalibrated HGB fitted cleanly on 80% train for exact TreeSHAP explanations
    uncal_hgb = build_uncalibrated_estimator("hist_gradient_boosting", feature_cols, cfg=cfg)
    uncal_hgb.fit(X_tr, y_tr)
    hgb_prep = uncal_hgb.named_steps["prep"]
    hgb_clf = uncal_hgb.named_steps["clf"]
    hgb_enc_names = list(hgb_prep.get_feature_names_out())
    X_te_enc = hgb_prep.transform(X_te)

    explainer = shap.TreeExplainer(hgb_clf)
    shap_vals = np.asarray(explainer.shap_values(X_te_enc), dtype=float)
    if shap_vals.ndim == 3:
        shap_vals = shap_vals[:, :, 1]

    # Aggregate local SHAP values back to original 9 columns per holdout row
    agg_rows = [
        aggregate_encoded_contributions(hgb_enc_names, row_sv, feature_cols)
        for row_sv in shap_vals
    ]
    agg_df = pd.DataFrame(agg_rows)
    shap_mean_abs = {
        col: round(float(agg_df[col].abs().mean()), 4)
        for col in sorted(agg_df.columns, key=lambda c: agg_df[c].abs().mean(), reverse=True)
    }

    # 3. Single-feature & correlated-block permutation importance on calibrated HGB holdout
    cal_hgb = fitted_models["hist_gradient_boosting"]
    perm_res = permutation_importance(
        cal_hgb,
        X_te,
        y_te,
        scoring="average_precision",
        n_repeats=20,
        random_state=cfg.random_state,
    )
    single_perm = {
        str(col): {
            "mean_pr_auc_drop": round(float(m), 4),
            "std_pr_auc_drop": round(float(s), 4),
        }
        for col, m, s in sorted(
            zip(feature_cols, perm_res.importances_mean, perm_res.importances_std),
            key=lambda x: x[1],
            reverse=True,
        )
    }

    size_block_perm = _block_permutation_pr_auc(
        cal_hgb,
        X_te,
        y_te,
        cols_to_permute=CORRELATED_SIZE_BLOCK,
        n_repeats=20,
        random_state=cfg.random_state,
    )

    return {
        "logistic_regression_top_coefficients": lr_table[:20],
        "logistic_regression_intercept": round(float(lr_pipe.named_steps["clf"].intercept_[0]), 4),
        "shap_supported": True,
        "shap_version": shap.__version__,
        "shap_base_value": round(float(np.asarray(explainer.expected_value).ravel()[0]), 5),
        "shap_mean_abs_holdout": shap_mean_abs,
        "permutation_importance_holdout_pr_auc": single_perm,
        "correlated_size_block_permutation": size_block_perm,
        "uncalibrated_hgb_for_shap": uncal_hgb,
        "hgb_encoded_feature_names": hgb_enc_names,
    }
