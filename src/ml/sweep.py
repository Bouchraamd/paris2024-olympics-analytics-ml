"""Weights & Biases bounded hyperparameter sweep for LogisticRegression & HGB."""

from __future__ import annotations

from dataclasses import replace
import os
from typing import Any

from dotenv import load_dotenv
import wandb

from src.ml.config import DEFAULT_ML_CONFIG, PRIMARY_FEATURES, RANDOM_STATE
from src.ml.evaluate import run_grouped_cv
from src.ml.features import build_noc_sport_dataset, make_country_grouped_holdout


SWEEP_CONFIG: dict[str, Any] = {
    "method": "grid",
    "metric": {"name": "cv/pr_auc_mean", "goal": "maximize"},
    "parameters": {
        "model_family": {"values": ["hist_gradient_boosting", "logistic_regression"]},
        "max_depth": {"values": [2, 3, 4]},
        "learning_rate": {"values": [0.03, 0.05, 0.1]},
        "min_samples_leaf": {"values": [15, 20, 30]},
        "l2_regularization": {"values": [0.5, 1.0, 2.0]},
        "logreg_c": {"values": [0.1, 0.5, 1.0, 2.0]},
    },
}


def run_sweep_trial() -> None:
    """Execute one leakage-free StratifiedGroupKFold sweep trial on the 80% train NOCs."""
    load_dotenv()
    run = wandb.init()
    try:
        cfg_dict = dict(wandb.config)
        family = cfg_dict.get("model_family", "hist_gradient_boosting")
        df = build_noc_sport_dataset(validate=True)
        train_df, _ = make_country_grouped_holdout(df, random_state=RANDOM_STATE)

        if family == "logistic_regression":
            ml_cfg = replace(
                DEFAULT_ML_CONFIG,
                logreg_params={
                    "C": float(cfg_dict.get("logreg_c", 0.5)),
                    "max_iter": 1000,
                    "random_state": RANDOM_STATE,
                },
            )
        else:
            ml_cfg = replace(
                DEFAULT_ML_CONFIG,
                hgb_params={
                    "max_depth": int(cfg_dict.get("max_depth", 3)),
                    "learning_rate": float(cfg_dict.get("learning_rate", 0.05)),
                    "max_iter": 150,
                    "min_samples_leaf": int(cfg_dict.get("min_samples_leaf", 20)),
                    "l2_regularization": float(cfg_dict.get("l2_regularization", 1.0)),
                    "random_state": RANDOM_STATE,
                },
            )

        cv_res = run_grouped_cv(
            train_df,
            feature_cols=PRIMARY_FEATURES,
            group_col=ml_cfg.group_column,
            n_splits=ml_cfg.n_cv_folds,
            cfg=ml_cfg,
            allow_ablation=False,
            model_names=(family,),
        )
        summary = cv_res["models"][family]["fold_summary"]
        wandb.log(
            {
                "cv/pr_auc_mean": summary["pr_auc"]["mean"],
                "cv/pr_auc_std": summary["pr_auc"]["std"],
                "cv/roc_auc_mean": summary["roc_auc"]["mean"],
                "cv/brier_mean": summary["brier_score"]["mean"],
                "cv/log_loss_mean": summary["log_loss"]["mean"],
            }
        )
    finally:
        run.finish()


def create_sweep() -> str:
    """Register the bounded sweep on Weights & Biases and return the sweep ID."""
    load_dotenv()
    project = os.getenv("WANDB_PROJECT", "paris2024-olympics-ml")
    entity = os.getenv("WANDB_ENTITY") or None
    return wandb.sweep(sweep=SWEEP_CONFIG, project=project, entity=entity)


if __name__ == "__main__":
    sid = create_sweep()
    print(f"Created W&B sweep: {sid}")
