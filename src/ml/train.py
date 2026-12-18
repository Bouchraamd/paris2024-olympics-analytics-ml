"""Training entry point with Weights & Biases tracking (working stub).

Runs end-to-end with a placeholder dataset and RandomForest model so the team
can verify experiment tracking, dataset artifacts, and model serialization
before finalizing the Paris 2024 ML problem definition.
"""

from __future__ import annotations

from dataclasses import asdict
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
import wandb

from src.ml.config import DATA_PROCESSED_DIR, DEFAULT_ML_CONFIG, MODELS_DIR, MLConfig
from src.ml.features import build_placeholder_dataset


def train_model(config: MLConfig = DEFAULT_ML_CONFIG) -> dict[str, Any]:
    """Train a baseline model, save artifacts, and log metrics to W&B."""
    load_dotenv()

    api_key = os.getenv("WANDB_API_KEY", "").strip()
    project = os.getenv("WANDB_PROJECT", "paris2024-olympics-ml")
    entity = os.getenv("WANDB_ENTITY") or None
    wandb_mode = "online" if api_key else "disabled"

    if api_key:
        wandb.login()

    run = wandb.init(
        project=project,
        entity=entity,
        job_type="train",
        config=asdict(config),
        mode=wandb_mode,
    )

    try:
        X, y = build_placeholder_dataset(n_samples=300, config=config)
        X_train, X_val, y_train, y_val = train_test_split(
            X,
            y,
            test_size=config.test_size,
            random_state=config.random_state,
            stratify=y,
        )

        # Save processed placeholder dataset snapshot and log as a W&B artifact
        DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        dataset_path = DATA_PROCESSED_DIR / "placeholder_dataset.parquet"
        snapshot = X.copy()
        snapshot[config.target_column] = y
        snapshot.to_parquet(dataset_path, index=False)

        dataset_artifact = wandb.Artifact(
            name=config.artifact_name,
            type="dataset",
            description="Placeholder dataset snapshot for pipeline verification.",
        )
        dataset_artifact.add_file(str(dataset_path))
        run.log_artifact(dataset_artifact)

        # Fit baseline model
        model = RandomForestClassifier(**config.model_params)
        model.fit(X_train, y_train)

        preds = model.predict(X_val)
        metrics = {
            "val_accuracy": float(accuracy_score(y_val, preds)),
            "val_f1": float(f1_score(y_val, preds, zero_division=0)),
            "train_rows": int(len(X_train)),
            "val_rows": int(len(X_val)),
        }
        run.log(metrics)

        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        model_path = MODELS_DIR / "baseline_model.joblib"
        joblib.dump(model, model_path)

        model_artifact = wandb.Artifact(
            name=config.model_artifact_name,
            type="model",
            description="Baseline RandomForest model stub.",
        )
        model_artifact.add_file(str(model_path))
        run.log_artifact(model_artifact)

        return {
            "metrics": metrics,
            "model_path": str(model_path),
            "dataset_path": str(dataset_path),
            "wandb_mode": wandb_mode,
        }
    finally:
        run.finish()


if __name__ == "__main__":
    summary = train_model()
    print(f"Training completed ({summary['wandb_mode']}): {summary['metrics']}")
