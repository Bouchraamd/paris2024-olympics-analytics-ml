"""AI Prediction tab: interactive inference UI with confidence, explanation, and W&B logging."""

from __future__ import annotations

import time
from typing import Any

import gradio as gr

from src.ml.predict import predict_with_explanation
from src.monitoring.wandb_logger import WandbInferenceLogger


_INFERENCE_LOGGER = WandbInferenceLogger()


def _run_inference(
    feature_1: float,
    feature_2: float,
    feature_3: float,
    sport_context: str,
    noc_context: str,
    feedback: str,
) -> tuple[str, float, dict[str, float], str]:
    """Execute prediction stub, measure latency, and log safely to W&B/local JSONL."""
    inputs = {
        "feature_1": float(feature_1),
        "feature_2": float(feature_2),
        "feature_3": float(feature_3),
        "sport_context": sport_context or "All",
        "noc_context": noc_context or "All",
    }
    t0 = time.perf_counter()
    result = predict_with_explanation(
        {
            "feature_1": float(feature_1),
            "feature_2": float(feature_2),
            "feature_3": float(feature_3),
        }
    )
    latency_ms = (time.perf_counter() - t0) * 1000.0

    logged_online = _INFERENCE_LOGGER.log_query(
        inputs=inputs,
        prediction=result.prediction,
        confidence=result.confidence,
        latency_ms=latency_ms,
        feedback=feedback,
    )
    status_note = (
        f"Source: `{result.model_source}` | Latency: `{latency_ms:.2f} ms` | "
        f"W&B telemetry: `{'online' if logged_online else 'local fallback'}`"
    )
    return str(result.prediction), result.confidence, result.explanation, status_note


def build(sport_choices: list[str], noc_choices: list[str]) -> None:
    """Build the AI Prediction tab UI."""
    gr.Markdown(
        "### Interactive ML Inference (Generic Pipeline Stub)\n"
        "Inputs and predictions are logged safely via `WandbInferenceLogger`."
    )
    with gr.Row():
        with gr.Column(scale=1):
            f1 = gr.Slider(-3.0, 3.0, value=0.5, step=0.1, label="Feature 1")
            f2 = gr.Slider(-3.0, 3.0, value=0.2, step=0.1, label="Feature 2")
            f3 = gr.Slider(-3.0, 3.0, value=-0.1, step=0.1, label="Feature 3")
            sport_ctx = gr.Dropdown(
                choices=["All"] + sport_choices, value="All", label="Sport Context"
            )
            noc_ctx = gr.Dropdown(
                choices=["All"] + noc_choices, value="All", label="NOC Context"
            )
            feedback = gr.Radio(
                choices=["none", "helpful", "needs_improvement"],
                value="none",
                label="Query Feedback",
            )
            predict_btn = gr.Button("Run Prediction", variant="primary")
        with gr.Column(scale=1):
            pred_out = gr.Textbox(label="Prediction", interactive=False)
            conf_out = gr.Number(label="Confidence Score", interactive=False)
            expl_out = gr.JSON(label="Feature Explanation")
            status_out = gr.Markdown()

    predict_btn.click(
        fn=_run_inference,
        inputs=[f1, f2, f3, sport_ctx, noc_ctx, feedback],
        outputs=[pred_out, conf_out, expl_out, status_out],
    )
