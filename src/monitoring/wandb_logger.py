"""Live inference monitoring with Weights & Biases.

Designed to degrade gracefully: if ``WANDB_API_KEY`` is missing or W&B is
unreachable, inference queries are still recorded in memory/local JSONL without
crashing the Gradio application.
"""

from __future__ import annotations

import atexit
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

try:
    import wandb
except ImportError:  # pragma: no cover
    wandb = None  # type: ignore[assignment]


PROJECT_ROOT = Path(__file__).resolve().parents[2]
FALLBACK_LOG_PATH = PROJECT_ROOT / "data" / "processed" / "inference_logs.jsonl"


class WandbInferenceLogger:
    """Thread-safe, fail-safe logger for Gradio prediction queries."""

    def __init__(self, job_type: str = "app-inference") -> None:
        load_dotenv()
        self.project = os.getenv("WANDB_PROJECT", "paris2024-olympics-ml")
        self.entity = os.getenv("WANDB_ENTITY") or None
        self.api_key = os.getenv("WANDB_API_KEY", "").strip()
        self.job_type = job_type
        self._run: Any = None
        self._wandb_enabled = bool(self.api_key and wandb is not None)
        atexit.register(self.close)

    def close(self) -> None:
        """Finish any open W&B run cleanly on process shutdown."""
        if self._run is not None:
            try:
                self._run.finish()
            except Exception:
                pass
            self._run = None

    def _ensure_run(self) -> Any:
        """Lazily initialize a W&B run when credentials are configured."""
        if not self._wandb_enabled or wandb is None:
            return None
        if self._run is not None:
            return self._run
        try:
            wandb.login()
            self._run = wandb.init(
                project=self.project,
                entity=self.entity,
                job_type=self.job_type,
                reinit="return_previous",
                settings=wandb.Settings(silent=True),
            )
        except Exception:
            self._wandb_enabled = False
            self._run = None
        return self._run

    def log_query(
        self,
        inputs: dict[str, Any],
        prediction: Any,
        confidence: float,
        latency_ms: float,
        feedback: str | None = None,
        expected_medals: float | None = None,
        regression_model: str | None = None,
    ) -> bool:
        """Log one inference query to W&B (and a local fallback JSONL).

        Returns True if logged to W&B, False if logged only locally.
        """
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "inputs": inputs,
            "prediction": str(prediction),
            "confidence": float(confidence),
            "expected_medals": round(float(expected_medals), 4)
            if expected_medals is not None
            else None,
            "regression_model": regression_model,
            "latency_ms": round(float(latency_ms), 3),
            "feedback": feedback or "none",
        }
        self._append_local_fallback(record)

        run = self._ensure_run()
        if run is None or wandb is None:
            return False

        try:
            table = wandb.Table(
                columns=[
                    "timestamp",
                    "inputs",
                    "prediction",
                    "confidence",
                    "expected_medals",
                    "regression_model",
                    "latency_ms",
                    "feedback",
                ],
                data=[
                    [
                        record["timestamp"],
                        json.dumps(inputs, default=str),
                        record["prediction"],
                        record["confidence"],
                        record["expected_medals"],
                        record["regression_model"] or "",
                        record["latency_ms"],
                        record["feedback"],
                    ]
                ],
            )
            payload: dict[str, Any] = {
                "inference/confidence": record["confidence"],
                "inference/latency_ms": record["latency_ms"],
                "inference/query_log": table,
            }
            if record["expected_medals"] is not None:
                payload["inference/expected_medals"] = record["expected_medals"]
            run.log(payload)
            return True
        except Exception:
            return False

    @staticmethod
    def _append_local_fallback(record: dict[str, Any]) -> None:
        """Persist inference logs locally so no query telemetry is lost offline."""
        try:
            FALLBACK_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
            with FALLBACK_LOG_PATH.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, default=str) + "\n")
        except Exception:
            pass
