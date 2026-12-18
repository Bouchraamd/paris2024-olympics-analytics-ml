"""Weights & Biases hyperparameter sweep configuration."""

from __future__ import annotations

import os
from typing import Any

from dotenv import load_dotenv
import wandb


SWEEP_CONFIG: dict[str, Any] = {
    "method": "bayes",
    "metric": {"name": "val_f1", "goal": "maximize"},
    "parameters": {
        "model_type": {"values": ["random_forest", "xgboost"]},
        "n_estimators": {"values": [50, 100, 200]},
        "max_depth": {"values": [3, 5, 8, 12]},
        "learning_rate": {"distribution": "log_uniform_values", "min": 0.01, "max": 0.3},
        "test_size": {"value": 0.2},
        "random_state": {"value": 42},
    },
}


def create_sweep() -> str:
    """Register the sweep on Weights & Biases and return the sweep ID."""
    load_dotenv()
    project = os.getenv("WANDB_PROJECT", "paris2024-olympics-ml")
    entity = os.getenv("WANDB_ENTITY") or None
    sweep_id = wandb.sweep(sweep=SWEEP_CONFIG, project=project, entity=entity)
    return sweep_id


if __name__ == "__main__":
    sid = create_sweep()
    print(f"Created W&B sweep: {sid}")
