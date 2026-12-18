"""Smoke tests for data loading, filtering, Gradio tabs, ML stub, and W&B logger."""

from __future__ import annotations

from pathlib import Path

import gradio as gr
import pytest

from src.data_loader import (
    get_filter_options,
    load_athletes,
    load_events,
    load_medals,
    load_nocs,
    load_schedules,
)
from src.filters import GlobalFilters, filter_athletes, filter_medals, filter_schedules
from src.ml.predict import predict_with_explanation
from src.monitoring import wandb_logger as logger_mod
from src.tabs import athletes, competition, global_analysis, overview


def test_data_loaders_return_non_empty_dataframes() -> None:
    athletes_df = load_athletes()
    medals_df = load_medals()
    nocs_df = load_nocs()
    events_df = load_events()
    schedules_df = load_schedules()

    assert not athletes_df.empty
    assert not medals_df.empty
    assert not nocs_df.empty
    assert not events_df.empty
    assert not schedules_df.empty
    assert "age" in athletes_df.columns
    assert "sport" in medals_df.columns


def test_filter_options_and_propagation() -> None:
    options = get_filter_options()
    assert len(options["nocs"]) > 0
    assert len(options["sports"]) == 45
    assert options["medal_types"] == ["Gold Medal", "Silver Medal", "Bronze Medal"]

    filters = GlobalFilters(nocs=["FRA"], sports=["Swimming"], medal_types=["Gold Medal"])
    medals_filtered = filter_medals(load_medals(), filters)
    athletes_filtered = filter_athletes(load_athletes(), filters)
    schedules_filtered = filter_schedules(load_schedules(), filters)

    assert (medals_filtered["country_code"] == "FRA").all()
    assert (medals_filtered["medal_type"] == "Gold Medal").all()
    assert (athletes_filtered["country_code"] == "FRA").all()
    assert (schedules_filtered["sport"] == "Swimming").all()

    empty_medals = filter_medals(
        load_medals(), GlobalFilters(nocs=[], sports=[], medal_types=[])
    )
    assert empty_medals.empty


def test_analytic_tabs_update_outputs() -> None:
    filters = GlobalFilters(nocs=["USA"], sports=[], medal_types=["Gold Medal", "Silver Medal"])
    kpi_html, donut_fig, bar_fig = overview.update(filters)
    assert "Total Medals" in kpi_html
    assert donut_fig is not None
    assert bar_fig is not None

    (ga_md,) = global_analysis.update(filters)
    (ath_md,) = athletes.update(filters)
    (comp_md,) = competition.update(filters)
    assert "USA" in ga_md
    assert "Matching Athletes" in ath_md
    assert "Matching Scheduled Sessions" in comp_md


def test_prediction_stub_and_logger_without_api_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result = predict_with_explanation({"feature_1": 1.2, "feature_2": 0.4, "feature_3": -0.2})
    assert 0.0 <= result.confidence <= 1.0
    assert isinstance(result.explanation, dict)

    monkeypatch.setattr(logger_mod, "FALLBACK_LOG_PATH", tmp_path / "inference_logs.jsonl")
    monkeypatch.setattr(logger_mod, "load_dotenv", lambda *args, **kwargs: False)
    monkeypatch.setenv("WANDB_API_KEY", "")

    logger = logger_mod.WandbInferenceLogger()
    logged_online = logger.log_query(
        inputs={"feature_1": 1.0},
        prediction=result.prediction,
        confidence=result.confidence,
        latency_ms=1.5,
        feedback="helpful",
    )
    assert logged_online is False
    assert (tmp_path / "inference_logs.jsonl").exists()


def test_gradio_app_constructs() -> None:
    from app import create_app

    blocks = create_app()
    assert isinstance(blocks, gr.Blocks)
