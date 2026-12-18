"""Inference helper returning prediction, confidence score, and explanation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.ml.config import MODELS_DIR


@dataclass
class PredictionResult:
    """Structured output returned by the inference pipeline."""

    prediction: Any
    confidence: float
    explanation: dict[str, float]
    model_source: str


def _load_saved_model(model_path: Path | None = None) -> Any | None:
    """Load a serialized scikit-learn/XGBoost model if available."""
    candidate = model_path or (MODELS_DIR / "baseline_model.joblib")
    if candidate.exists():
        return joblib.load(candidate)
    return None


def predict_with_explanation(
    inputs: dict[str, Any],
    model_path: Path | None = None,
) -> PredictionResult:
    """Run inference and return a prediction, confidence score, and feature contributions.

    Falls back to a deterministic placeholder heuristic when no trained model
    artifact is found in ``models/``.
    """
    model = _load_saved_model(model_path)
    numeric_values = [
        float(v) for v in inputs.values() if isinstance(v, (int, float))
    ]

    if model is not None and hasattr(model, "predict_proba"):
        df = pd.DataFrame([inputs])
        expected_cols = getattr(model, "feature_names_in_", None)
        if expected_cols is not None:
            for col in expected_cols:
                if col not in df.columns:
                    df[col] = 0.0
            df = df[list(expected_cols)]
        proba = model.predict_proba(df)[0]
        pred_idx = int(np.argmax(proba))
        classes = getattr(model, "classes_", [0, 1])
        pred_label = classes[pred_idx]
        confidence = float(proba[pred_idx])
        importances = getattr(model, "feature_importances_", None)
        if importances is not None and expected_cols is not None:
            explanation = {
                str(col): round(float(imp), 4)
                for col, imp in zip(expected_cols, importances)
            }
        else:
            explanation = {str(k): 0.0 for k in df.columns}
        return PredictionResult(
            prediction=str(pred_label),
            confidence=round(confidence, 4),
            explanation=explanation,
            model_source="saved_model",
        )

    # Safe placeholder heuristic until the team trains the domain model.
    score = float(np.tanh(sum(numeric_values) / max(len(numeric_values), 1)))
    confidence = round(0.5 + 0.45 * abs(score), 4)
    prediction = "Positive Outcome (Stub)" if score >= 0 else "Negative Outcome (Stub)"
    explanation = {
        str(k): round(float(v) if isinstance(v, (int, float)) else 0.1, 4)
        for k, v in inputs.items()
    }
    return PredictionResult(
        prediction=prediction,
        confidence=confidence,
        explanation=explanation,
        model_source="placeholder_stub",
    )
