"""Inference pipeline for the Milestone 3B NOC x Sport medal classifier."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap

from src.ml.config import (
    DEFAULT_MODEL_BUNDLE_PATH,
    PRIMARY_FEATURES,
    SCOPE_DISCLAIMER,
)
from src.ml.evaluate import aggregate_encoded_contributions
from src.ml.features import assert_no_leakage_columns, get_sport_event_counts


@dataclass
class PredictionResult:
    """Structured inference output with calibrated probability and local explanation."""

    prediction: str
    predicted_class: int
    probability: float
    confidence: float
    threshold: float
    explanation: dict[str, float]
    explanation_unit: str
    model_name: str
    model_source: str
    scope_disclaimer: str
    prob_low: float | None = None
    prob_high: float | None = None


@lru_cache(maxsize=4)
def _load_bundle_cached(resolved_path: str) -> dict[str, Any]:
    return joblib.load(resolved_path)


def load_model_bundle(
    bundle_path: Path | None = None,
    auto_train_if_missing: bool = False,
) -> tuple[dict[str, Any], str]:
    """Load the serialized Milestone 3B model bundle, optionally training offline if missing."""
    candidate = Path(bundle_path) if bundle_path is not None else DEFAULT_MODEL_BUNDLE_PATH
    if candidate.exists():
        return _load_bundle_cached(str(candidate.resolve())), "saved_bundle"

    if not auto_train_if_missing:
        raise FileNotFoundError(
            f"Model bundle not found at {candidate}. Run `python -m src.ml.train` first."
        )

    from src.ml.train import train_and_evaluate

    train_and_evaluate(offline=True, save_artifacts=True, bundle_path=candidate)
    _load_bundle_cached.cache_clear()
    return _load_bundle_cached(str(candidate.resolve())), "trained_on_demand_offline"


def _parse_optional_number(value: Any, name: str) -> float:
    """Parse an optional numeric feature, returning np.nan for None/NaN and rejecting bad inputs."""
    if value is None:
        return float("nan")
    if isinstance(value, bool):
        return float(int(value))
    if isinstance(value, str) and not value.strip():
        return float("nan")
    try:
        num = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid numeric value for '{name}': {value!r}") from exc
    if np.isnan(num):
        return float("nan")
    if not np.isfinite(num):
        raise ValueError(f"Non-finite numeric value for '{name}': {value!r}")
    return num


def _validate_and_frame_inputs(
    inputs: dict[str, Any],
    sport_event_counts: dict[str, int] | None = None,
) -> pd.DataFrame:
    """Validate incoming feature dictionary, enforce leakage guards, and preserve NaNs for pipeline imputation."""
    assert_no_leakage_columns(list(inputs.keys()), allow_ablation=False)
    required = [col for col in PRIMARY_FEATURES if col != "sport_n_events"]
    missing = [col for col in required if col not in inputs]
    if missing:
        raise ValueError(f"Missing required model input features: {missing}")

    disc_raw = inputs["discipline"]
    cont_raw = inputs["continent"]
    discipline = (
        np.nan
        if disc_raw is None or (isinstance(disc_raw, float) and np.isnan(disc_raw)) or not str(disc_raw).strip()
        else str(disc_raw).strip()
    )
    continent = (
        np.nan
        if cont_raw is None or (isinstance(cont_raw, float) and np.isnan(cont_raw)) or not str(cont_raw).strip()
        else str(cont_raw).strip()
    )

    is_host_num = _parse_optional_number(inputs["is_host"], "is_host")
    if not np.isnan(is_host_num) and is_host_num not in (0.0, 1.0):
        raise ValueError(f"'is_host' must be 0 or 1, got {inputs['is_host']!r}")

    if "sport_n_events" in inputs:
        sport_n_events = _parse_optional_number(inputs["sport_n_events"], "sport_n_events")
    elif isinstance(discipline, str):
        counts_lookup = sport_event_counts if sport_event_counts is not None else get_sport_event_counts()
        resolved = counts_lookup.get(discipline)
        sport_n_events = float(resolved) if resolved is not None else float("nan")
    else:
        sport_n_events = float("nan")
    if not np.isnan(sport_n_events) and not (1 <= sport_n_events <= 100):
        raise ValueError(f"'sport_n_events' must be in [1, 100], got {sport_n_events}")

    n_athletes = _parse_optional_number(inputs["n_athletes"], "n_athletes")
    if not np.isnan(n_athletes) and n_athletes < 1:
        raise ValueError(f"'n_athletes' must be >= 1, got {n_athletes}")

    noc_total = _parse_optional_number(inputs["noc_total_athletes"], "noc_total_athletes")
    if not np.isnan(noc_total) and noc_total < 1:
        raise ValueError(f"'noc_total_athletes' must be >= 1, got {noc_total}")
    if not np.isnan(n_athletes) and not np.isnan(noc_total) and n_athletes > noc_total:
        raise ValueError(
            f"'n_athletes' ({int(n_athletes)}) cannot exceed 'noc_total_athletes' ({int(noc_total)})."
        )

    noc_n_sports = _parse_optional_number(inputs["noc_n_sports"], "noc_n_sports")
    if not np.isnan(noc_n_sports) and not (1 <= noc_n_sports <= 45):
        raise ValueError(f"'noc_n_sports' must be in [1, 45], got {noc_n_sports}")

    pct_female = _parse_optional_number(inputs["pct_female"], "pct_female")
    if not np.isnan(pct_female) and not (0.0 <= pct_female <= 1.0):
        raise ValueError(f"'pct_female' must be in [0.0, 1.0], got {pct_female}")

    mean_age = _parse_optional_number(inputs["mean_age"], "mean_age")
    if not np.isnan(mean_age) and not (10.0 <= mean_age <= 80.0):
        raise ValueError(f"'mean_age' must be in [10.0, 80.0], got {mean_age}")

    std_age = _parse_optional_number(inputs["std_age"], "std_age")
    if not np.isnan(std_age) and std_age < 0.0:
        raise ValueError(f"'std_age' must be >= 0.0, got {std_age}")

    row = {
        "discipline": discipline,
        "continent": continent,
        "is_host": is_host_num,
        "sport_n_events": sport_n_events,
        "n_athletes": n_athletes,
        "noc_total_athletes": noc_total,
        "noc_n_sports": noc_n_sports,
        "pct_female": pct_female,
        "mean_age": mean_age,
        "std_age": std_age,
    }
    return pd.DataFrame([row], columns=PRIMARY_FEATURES)


def _explain_logistic_regression(lr_pipe: Any, X_row: pd.DataFrame) -> tuple[dict[str, float], str]:
    """Compute exact per-feature log-odds contributions from the linear pipeline."""
    prep = lr_pipe.named_steps["prep"]
    clf = lr_pipe.named_steps["clf"]
    enc_names = list(prep.get_feature_names_out())
    x_enc = np.asarray(prep.transform(X_row))[0]
    contribs = x_enc * clf.coef_[0]
    agg = aggregate_encoded_contributions(enc_names, contribs, PRIMARY_FEATURES)
    return agg, "log-odds contribution (LogisticRegression)"


def _explain_hgb_shap(hgb_pipe: Any, X_row: pd.DataFrame) -> tuple[dict[str, float], str]:
    """Compute exact TreeSHAP log-odds contributions aggregated back to original columns."""
    prep = hgb_pipe.named_steps["prep"]
    clf = hgb_pipe.named_steps["clf"]
    enc_names = list(prep.get_feature_names_out())
    x_enc = prep.transform(X_row)
    explainer = shap.TreeExplainer(clf)
    sv = np.asarray(explainer.shap_values(x_enc), dtype=float)
    if sv.ndim == 3:
        sv = sv[0, :, 1]
    else:
        sv = sv[0]
    agg = aggregate_encoded_contributions(enc_names, sv, PRIMARY_FEATURES)
    return agg, f"TreeSHAP log-odds contribution (shap {shap.__version__})"


def predict_with_explanation(
    inputs: dict[str, Any],
    bundle_path: Path | None = None,
    model_choice: str | None = None,
    auto_train_if_missing: bool = True,
) -> PredictionResult:
    """Run calibrated NOC x Sport inference and return probability + local explanation."""
    bundle, model_source = load_model_bundle(
        bundle_path=bundle_path,
        auto_train_if_missing=auto_train_if_missing,
    )
    X_row = _validate_and_frame_inputs(
        inputs,
        sport_event_counts=bundle.get("sport_event_counts"),
    )

    chosen = model_choice or bundle.get("selected_model_name", "logistic_regression")
    if chosen == "hist_gradient_boosting":
        # Always predict with calibrated HGB when available, and explain via TreeSHAP
        if bundle.get("serving_hgb_calibrated") is not None:
            estimator = bundle["serving_hgb_calibrated"]
        elif bundle.get("selected_model_name") == "hist_gradient_boosting":
            estimator = bundle["selected_model"]
        else:
            estimator = bundle["serving_hgb_for_shap"]
        explanation, expl_unit = _explain_hgb_shap(bundle["serving_hgb_for_shap"], X_row)
    elif chosen == "logistic_regression":
        estimator = bundle.get("serving_logreg") or bundle["selected_model"]
        explanation, expl_unit = _explain_logistic_regression(estimator, X_row)
    else:
        raise ValueError(f"Unsupported model_choice: {chosen}")

    probs = estimator.predict_proba(X_row)[0]
    p_medal = float(probs[1])
    fold_models = bundle.get("cv_fold_models", {}).get(chosen, [])
    if fold_models:
        fold_probs = [float(fm.predict_proba(X_row)[0][1]) for fm in fold_models]
        prob_low = round(min(fold_probs), 4)
        prob_high = round(max(fold_probs), 4)
    else:
        prob_low = None
        prob_high = None

    thresholds_map = bundle.get("thresholds", {})
    threshold = float(thresholds_map.get(chosen, bundle.get("threshold", 0.26)))
    pred_class = int(p_medal >= threshold)
    pred_label = "Medal Likely (>= 1)" if pred_class == 1 else "No Medal Likely (0)"
    confidence = p_medal if pred_class == 1 else (1.0 - p_medal)

    return PredictionResult(
        prediction=pred_label,
        predicted_class=pred_class,
        probability=round(p_medal, 4),
        confidence=round(confidence, 4),
        threshold=round(threshold, 3),
        explanation=explanation,
        explanation_unit=expl_unit,
        model_name=chosen,
        model_source=model_source,
        scope_disclaimer=SCOPE_DISCLAIMER,
        prob_low=prob_low,
        prob_high=prob_high,
    )
