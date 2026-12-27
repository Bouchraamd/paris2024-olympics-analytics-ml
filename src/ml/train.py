"""Reproducible Milestone 3B training, evaluation, and W&B tracking entry point.

Implements the complete NOC x Sport medal classification workflow:
1. Validate all 2,059 participating delegations and target labels (medals.csv).
2. Split 80/20 by country_code (no country overlap across train/validation/test).
3. Run 5-fold StratifiedGroupKFold(groups=country_code) for Dummy, LogisticRegression,
   and calibrated HistGradientBoostingClassifier.
4. Evaluate untouched 20% country holdout, +n_unique_events_entered ablation,
   and discipline-grouped stress test.
5. Compute LogReg odds ratios, TreeSHAP, and grouped permutation importance.
6. Log dataset artifact, fold/aggregate metrics, and model artifact to W&B
   (degrading cleanly offline when credentials are unavailable).
"""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
import joblib
import pandas as pd
import wandb

from src.ml.config import (
    ABLATION_FEATURES,
    DATA_PROCESSED_DIR,
    DEFAULT_DATASET_PATH,
    DEFAULT_ML_CONFIG,
    DEFAULT_MODEL_BUNDLE_PATH,
    DEFAULT_REPORT_PATH,
    MODELS_DIR,
    MLConfig,
    PRIMARY_FEATURES,
    SCOPE_DISCLAIMER,
)
from src.ml.evaluate import (
    build_uncalibrated_estimator,
    compute_explainability_summary,
    compute_oof_classification_audit,
    evaluate_holdout,
    fit_model_for_split,
    run_grouped_cv,
)
from src.ml.features import (
    build_noc_sport_dataset,
    build_ui_lookup_tables,
    get_sport_event_counts,
    make_country_grouped_holdout,
    prepare_features,
    validate_participating_delegations,
)


def _select_best_model(primary_cv: dict[str, Any]) -> str:
    """Select between LogisticRegression and HistGradientBoosting by primary CV PR-AUC."""
    lr_pr = primary_cv["models"]["logistic_regression"]["fold_summary"]["pr_auc"]["mean"]
    hgb_pr = primary_cv["models"]["hist_gradient_boosting"]["fold_summary"]["pr_auc"]["mean"]
    return "hist_gradient_boosting" if hgb_pr >= lr_pr else "logistic_regression"


def train_and_evaluate(
    config: MLConfig = DEFAULT_ML_CONFIG,
    offline: bool = False,
    save_artifacts: bool = True,
    bundle_path: Path | None = None,
    report_path: Path | None = None,
    dataset_path: Path | None = None,
) -> dict[str, Any]:
    """Run the full reproducible training, validation, explainability, and W&B workflow."""
    load_dotenv()

    api_key = "" if offline else os.getenv("WANDB_API_KEY", "").strip()
    project = os.getenv("WANDB_PROJECT", "paris2024-olympics-ml")
    entity = os.getenv("WANDB_ENTITY") or None
    wandb_mode = "online" if api_key else "disabled"

    if api_key:
        wandb.login(relogin=False)

    experiment_group = f"noc-sport-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}"
    out_dataset = dataset_path or DEFAULT_DATASET_PATH
    out_bundle = bundle_path or DEFAULT_MODEL_BUNDLE_PATH
    out_report = report_path or DEFAULT_REPORT_PATH

    # 1. Build and validate dataset
    df = build_noc_sport_dataset(validate=True)
    validation_summary = validate_participating_delegations(df)

    # Save versioned processed dataset snapshot
    out_dataset.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_dataset, index=False)

    # 2. Country-grouped 80/20 holdout split (zero country overlap)
    train_df, holdout_df = make_country_grouped_holdout(
        df,
        n_splits=config.n_holdout_splits,
        holdout_fold=0,
        random_state=config.random_state,
        group_col=config.group_column,
    )

    # 3. Primary 5-fold StratifiedGroupKFold on 80% country training partition
    primary_cv = run_grouped_cv(
        train_df,
        feature_cols=PRIMARY_FEATURES,
        group_col=config.group_column,
        n_splits=config.n_cv_folds,
        cfg=config,
        allow_ablation=False,
    )
    oof_thresholds = {
        m: primary_cv["models"][m]["oof_optimal_threshold"]
        for m in ("dummy_prior", "logistic_regression", "hist_gradient_boosting")
    }

    # 4. Evaluate untouched 20% country holdout
    holdout_eval, fitted_holdout_models = evaluate_holdout(
        train_df=train_df,
        holdout_df=holdout_df,
        oof_thresholds=oof_thresholds,
        feature_cols=PRIMARY_FEATURES,
        cfg=config,
        allow_ablation=False,
    )

    # 5. Documented ablation: + n_unique_events_entered (same splits)
    ablation_cv = run_grouped_cv(
        train_df,
        feature_cols=ABLATION_FEATURES,
        group_col=config.group_column,
        n_splits=config.n_cv_folds,
        cfg=config,
        allow_ablation=True,
    )
    ablation_thresholds = {
        m: ablation_cv["models"][m]["oof_optimal_threshold"]
        for m in ("dummy_prior", "logistic_regression", "hist_gradient_boosting")
    }
    ablation_holdout, _ = evaluate_holdout(
        train_df=train_df,
        holdout_df=holdout_df,
        oof_thresholds=ablation_thresholds,
        feature_cols=ABLATION_FEATURES,
        cfg=config,
        allow_ablation=True,
    )

    # 6. Discipline-grouped stress test across all 45 sports (reported separately)
    stress_cv = run_grouped_cv(
        df,
        feature_cols=PRIMARY_FEATURES,
        group_col=config.stress_group_column,
        n_splits=config.n_cv_folds,
        cfg=config,
        allow_ablation=False,
    )

    # 7. Explainability on 80% train / 20% holdout
    explainability_full = compute_explainability_summary(
        train_df=train_df,
        holdout_df=holdout_df,
        fitted_models=fitted_holdout_models,
        feature_cols=PRIMARY_FEATURES,
        cfg=config,
    )
    uncal_hgb_holdout = explainability_full.pop("uncalibrated_hgb_for_shap")
    hgb_encoded_names = explainability_full.pop("hgb_encoded_feature_names")

    selected_model_name = _select_best_model(primary_cv)

    # 8. Fit serving models on all 2,059 rows after freezing evaluation
    X_full, y_full = prepare_features(df, feature_columns=PRIMARY_FEATURES, allow_ablation=False)
    assert y_full is not None
    g_full = df[config.group_column].astype(str)
    serving_model = fit_model_for_split(
        model_name=selected_model_name,
        X_train=X_full,
        y_train=y_full,
        groups_train=g_full,
        feature_cols=PRIMARY_FEATURES,
        cfg=config,
        calibrate_hgb=True,
    )
    serving_hgb_calibrated = (
        serving_model
        if selected_model_name == "hist_gradient_boosting"
        else fit_model_for_split(
            model_name="hist_gradient_boosting",
            X_train=X_full,
            y_train=y_full,
            groups_train=g_full,
            feature_cols=PRIMARY_FEATURES,
            cfg=config,
            calibrate_hgb=True,
        )
    )
    serving_hgb_for_shap = build_uncalibrated_estimator(
        "hist_gradient_boosting", PRIMARY_FEATURES, cfg=config
    )
    serving_hgb_for_shap.fit(X_full, y_full)
    serving_logreg = (
        serving_model
        if selected_model_name == "logistic_regression"
        else fit_model_for_split(
            model_name="logistic_regression",
            X_train=X_full,
            y_train=y_full,
            groups_train=g_full,
            feature_cols=PRIMARY_FEATURES,
            cfg=config,
            calibrate_hgb=False,
        )
    )

    noc_meta, pair_defaults = build_ui_lookup_tables(df)
    sport_event_counts = get_sport_event_counts()
    oof_audit = compute_oof_classification_audit(
        df,
        feature_cols=PRIMARY_FEATURES,
        oof_thresholds=oof_thresholds,
        cfg=config,
    )

    report_payload: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "config": asdict(config),
        "scope_disclaimer": SCOPE_DISCLAIMER,
        "dataset_validation": asdict(validation_summary),
        "primary_cv": primary_cv,
        "holdout_evaluation": holdout_eval,
        "oof_subgroup_metrics": oof_audit["oof_subgroups"],
        "ablation_n_unique_events_entered": {
            "cv": ablation_cv,
            "holdout": ablation_holdout,
        },
        "discipline_stress_test": stress_cv,
        "explainability": explainability_full,
        "selected_model_name": selected_model_name,
        "selected_threshold": oof_thresholds[selected_model_name],
        "wandb_mode": wandb_mode,
        "experiment_group": experiment_group,
    }

    if save_artifacts:
        out_report.parent.mkdir(parents=True, exist_ok=True)
        out_report.write_text(json.dumps(report_payload, indent=2), encoding="utf-8")

        out_bundle.parent.mkdir(parents=True, exist_ok=True)
        bundle = {
            "selected_model_name": selected_model_name,
            "selected_model": serving_model,
            "serving_hgb_calibrated": serving_hgb_calibrated,
            "serving_hgb_for_shap": serving_hgb_for_shap,
            "serving_logreg": serving_logreg,
            "cv_fold_models": oof_audit["fold_estimators"],
            "holdout_hgb_for_shap": uncal_hgb_holdout,
            "hgb_encoded_feature_names": hgb_encoded_names,
            "threshold": float(oof_thresholds[selected_model_name]),
            "thresholds": {k: float(v) for k, v in oof_thresholds.items()},
            "feature_columns": list(PRIMARY_FEATURES),
            "sport_event_counts": sport_event_counts,
            "noc_meta": noc_meta,
            "pair_defaults": pair_defaults,
            "report": report_payload,
        }
        joblib.dump(bundle, out_bundle)

    # 9. Log reproducible runs & artifacts to Weights & Biases (offline-safe)
    for model_name in ("dummy_prior", "logistic_regression", "hist_gradient_boosting"):
        run = wandb.init(
            project=project,
            entity=entity,
            group=experiment_group,
            name=f"{model_name}-primary",
            job_type="train-eval",
            tags=["milestone-3b", "noc-sport", model_name],
            config={
                **asdict(config),
                "model_name": model_name,
                "feature_set": "primary_10_features",
                "excluded_features": ["country_code", "n_unique_events_entered"],
            },
            mode=wandb_mode,
            reinit="finish_previous",
        )
        try:
            if model_name == "dummy_prior" and out_dataset.exists():
                ds_art = wandb.Artifact(
                    name=config.artifact_name,
                    type="dataset",
                    description=(
                        "Paris 2024 NOC x Sport delegation binary medal dataset "
                        "(2,059 rows, 490 positives, authoritative medals.csv target)."
                    ),
                    metadata={
                        "validation": asdict(validation_summary),
                        "primary_features": list(PRIMARY_FEATURES),
                        "ablation_feature": "n_unique_events_entered",
                    },
                )
                ds_art.add_file(str(out_dataset))
                logged_ds = run.log_artifact(ds_art)
                run.link_artifact(
                    logged_ds or ds_art,
                    target_path=f"wandb-registry-dataset/{config.artifact_name}",
                )

            m_cv = primary_cv["models"][model_name]
            for fm in m_cv["fold_metrics"]:
                run.log(
                    {
                        "fold": fm["fold"],
                        "fold/pr_auc": fm["pr_auc"],
                        "fold/roc_auc": fm["roc_auc"],
                        "fold/f1": fm["f1"],
                        "fold/brier_score": fm["brier_score"],
                        "fold/log_loss": fm["log_loss"],
                        "fold/n_val_groups": fm["n_val_groups"],
                        "fold/n_val_pos": fm["n_val_pos"],
                    }
                )

            ho_opt = holdout_eval["models"][model_name]["metrics_at_cv_threshold"]
            st_sum = stress_cv["models"][model_name]["fold_summary"]
            ab_sum = ablation_cv["models"][model_name]["fold_summary"]
            run.log(
                {
                    "cv/pr_auc_mean": m_cv["fold_summary"]["pr_auc"]["mean"],
                    "cv/pr_auc_std": m_cv["fold_summary"]["pr_auc"]["std"],
                    "cv/roc_auc_mean": m_cv["fold_summary"]["roc_auc"]["mean"],
                    "cv/brier_mean": m_cv["fold_summary"]["brier_score"]["mean"],
                    "cv/log_loss_mean": m_cv["fold_summary"]["log_loss"]["mean"],
                    "cv/oof_pr_auc": m_cv["oof_metrics_at_opt"]["pr_auc"],
                    "cv/oof_f1": m_cv["oof_metrics_at_opt"]["f1"],
                    "cv/oof_threshold": m_cv["oof_optimal_threshold"],
                    "holdout/pr_auc": ho_opt["pr_auc"],
                    "holdout/roc_auc": ho_opt["roc_auc"],
                    "holdout/precision": ho_opt["precision"],
                    "holdout/recall": ho_opt["recall"],
                    "holdout/f1": ho_opt["f1"],
                    "holdout/brier_score": ho_opt["brier_score"],
                    "holdout/log_loss": ho_opt["log_loss"],
                    "ablation_cv/pr_auc_mean": ab_sum["pr_auc"]["mean"],
                    "stress_discipline_cv/pr_auc_mean": st_sum["pr_auc"]["mean"],
                    "stress_discipline_cv/roc_auc_mean": st_sum["roc_auc"]["mean"],
                }
            )

            cal_tbl = wandb.Table(
                columns=["bin_mean_pred", "empirical_pos_rate"],
                data=list(
                    zip(
                        ho_opt["calibration_curve"]["prob_pred"],
                        ho_opt["calibration_curve"]["prob_true"],
                    )
                ),
            )
            run.log({"holdout/calibration_curve": cal_tbl})

            if model_name == selected_model_name and save_artifacts and out_bundle.exists():
                mod_art = wandb.Artifact(
                    name=config.model_artifact_name,
                    type="model",
                    description=(
                        f"Selected calibrated {selected_model_name} pipeline "
                        "for Paris 2024 NOC x Sport medal classification."
                    ),
                    metadata={
                        "selected_model_name": selected_model_name,
                        "holdout_pr_auc": ho_opt["pr_auc"],
                        "holdout_brier": ho_opt["brier_score"],
                        "threshold": float(oof_thresholds[selected_model_name]),
                    },
                )
                mod_art.add_file(str(out_bundle))
                if out_report.exists():
                    mod_art.add_file(str(out_report))
                logged_mod = run.log_artifact(mod_art)
                run.link_artifact(
                    logged_mod or mod_art,
                    target_path=f"wandb-registry-model/{config.model_artifact_name}",
                )
        finally:
            run.finish()

    return report_payload


if __name__ == "__main__":
    summary = train_and_evaluate()
    print(f"Training completed (W&B mode={summary['wandb_mode']}, selected={summary['selected_model_name']})")
    for name, vals in summary["primary_cv"]["models"].items():
        ho = summary["holdout_evaluation"]["models"][name]["metrics_at_cv_threshold"]
        print(
            f"  {name:24s} | CV PR-AUC={vals['fold_summary']['pr_auc']['mean']:.4f} "
            f"+/- {vals['fold_summary']['pr_auc']['std']:.4f} "
            f"| Holdout PR-AUC={ho['pr_auc']:.4f} | ROC-AUC={ho['roc_auc']:.4f} "
            f"| Brier={ho['brier_score']:.4f} | F1={ho['f1']:.4f} (thr={ho['threshold']})"
        )
