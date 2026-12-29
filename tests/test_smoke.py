"""Unit and smoke tests for data loading, cleaning, filters, Overview, ML stub, and logger."""

from __future__ import annotations

from pathlib import Path

import gradio as gr
import pandas as pd
import pytest

from src.data_loader import (
    get_filter_options,
    get_medal_tally_discrepancies,
    load_athletes,
    load_events,
    load_medallists,
    load_medals,
    load_medals_total,
    load_nocs,
    load_schedules,
    load_venues,
    normalize_gender_value,
)
from src.filters import (
    GlobalFilters,
    filter_athletes,
    filter_events,
    filter_medals,
    filter_schedules,
)
from src.ml.predict import predict_with_explanation
from src.monitoring import wandb_logger as logger_mod
from src.tabs import athletes, competition, global_analysis, overview


def test_athletes_counts_uniqueness_and_zero_handling() -> None:
    all_athletes = load_athletes(include_alternates=True)
    actual_athletes = load_athletes(include_alternates=False)

    assert len(all_athletes) == 11113
    assert len(actual_athletes) == 10924
    assert int(all_athletes["is_alternate"].sum()) == 189
    assert all_athletes["code"].is_unique

    # 0.0 height/weight converted to NaN in analytical columns without dropping rows
    assert len(all_athletes) == 11113
    assert int((all_athletes["height"] == 0.0).sum()) == 6032
    assert int(all_athletes["height_cm"].notna().sum()) == 5078
    assert int(all_athletes["weight_kg"].notna().sum()) == 316


def test_caf_country_normalization_preserves_raw() -> None:
    all_athletes = load_athletes(include_alternates=True)
    caf = all_athletes[all_athletes["country_code"] == "CAF"]
    assert not caf.empty
    assert (caf["country_raw"] == "Centr Afric Re").all()
    assert (caf["country"] == "Centr Afric Rep").all()


def test_represented_vs_reference_nocs() -> None:
    ref_nocs = load_nocs(represented_only=False)
    rep_nocs = load_nocs(represented_only=True)
    options = get_filter_options()

    assert len(ref_nocs) == 224
    assert len(rep_nocs) == 206
    assert len(options["nocs"]) == 206
    assert len(options["sports"]) == 45
    assert options["medal_types"] == ["Gold Medal", "Silver Medal", "Bronze Medal"]


def test_medal_discrepancy_and_non_medallist_rows() -> None:
    medals_df = load_medals()
    tally_df = load_medals_total()
    discrepancies = get_medal_tally_discrepancies()

    assert len(medals_df) == 1044
    assert int(tally_df["Total"].sum()) == 1043
    assert discrepancies["country_code"].tolist() == ["INA"]

    all_medallists = load_medallists(medallists_only=False)
    only_medallists = load_medallists(medallists_only=True)
    assert len(all_medallists) == 2315
    assert len(only_medallists) == 2268
    assert int((~all_medallists["is_medallist"]).sum()) == 47


def test_schedule_deduplication_and_verified_venues() -> None:
    raw_sched = load_schedules(deduplicate=False)
    dedup_sched = load_schedules(deduplicate=True)
    venues_df = load_venues()

    assert len(raw_sched) == 3895
    assert len(dedup_sched) == 3887
    assert int(dedup_sched["is_cancelled"].sum()) == 62
    assert int(dedup_sched["is_ceremony"].sum()) == 2

    non_null_canonical = dedup_sched["venue_canonical"].dropna()
    assert non_null_canonical.isin(set(venues_df["venue"])).all()


def test_gender_normalization_preserves_x_and_o() -> None:
    assert normalize_gender_value("Male") == "Male"
    assert normalize_gender_value("Female") == "Female"
    assert normalize_gender_value("M") == "Male"
    assert normalize_gender_value("W") == "Female"
    assert normalize_gender_value("X") == "X"
    assert normalize_gender_value("O") == "O"

    medals_df = load_medals()
    assert set(medals_df["gender_normalized"].unique()) == {"Male", "Female", "X", "O"}


def test_global_filters_empty_means_no_restriction() -> None:
    medals_df = load_medals()
    athletes_df = load_athletes(include_alternates=False)
    sched_df = load_schedules(deduplicate=True)
    events_df = load_events()

    empty_filters = GlobalFilters(nocs=[], sports=[], medal_types=[])
    assert len(filter_medals(medals_df, empty_filters)) == len(medals_df)
    assert len(filter_athletes(athletes_df, empty_filters)) == len(athletes_df)
    assert len(filter_schedules(sched_df, empty_filters)) == len(sched_df)
    assert len(filter_events(events_df, empty_filters)) == len(events_df)

    # Medal filter must not exclude athletes, schedules, or events
    gold_only = GlobalFilters(nocs=["FRA"], sports=["Swimming"], medal_types=["Gold Medal"])
    m_out = filter_medals(medals_df, gold_only)
    a_out = filter_athletes(athletes_df, gold_only)
    s_out = filter_schedules(sched_df, gold_only)
    e_out = filter_events(events_df, gold_only)

    assert (m_out["country_code"] == "FRA").all()
    assert (m_out["medal_type"] == "Gold Medal").all()
    assert (a_out["country_code"] == "FRA").all()
    assert (s_out["sport"] == "Swimming").all()
    assert (e_out["sport"] == "Swimming").all()


def test_overview_kpis_and_gold_first_sorting() -> None:
    kpi_html, donut_fig, bar_fig = overview.update(
        GlobalFilters(nocs=[], sports=[], medal_types=[])
    )
    for expected in (
        "Total Athletes",
        "10,924",
        "Countries",
        "206",
        "Sports",
        "45",
        "Events",
        "329",
        "Medals",
        "1,044",
        "What to notice:",
    ):
        assert expected in kpi_html
    assert donut_fig is not None
    assert bar_fig is not None

    # Fixture verifying Gold-first, Silver second, Bronze third sorting
    fixture = pd.DataFrame(
        [
            {"country_code": "AAA", "country": "Alpha", "medal_type": "Silver Medal"},
            {"country_code": "AAA", "country": "Alpha", "medal_type": "Silver Medal"},
            {"country_code": "AAA", "country": "Alpha", "medal_type": "Gold Medal"},
            {"country_code": "BBB", "country": "Beta", "medal_type": "Gold Medal"},
            {"country_code": "BBB", "country": "Beta", "medal_type": "Gold Medal"},
            {"country_code": "CCC", "country": "Gamma", "medal_type": "Bronze Medal"},
            {"country_code": "CCC", "country": "Gamma", "medal_type": "Bronze Medal"},
            {"country_code": "CCC", "country": "Gamma", "medal_type": "Bronze Medal"},
        ]
    )
    standings = overview.get_top_nocs_standings(fixture, top_n=3)
    assert standings["country"].tolist() == ["Beta", "Alpha", "Gamma"]

    real_top = overview.get_top_nocs_standings(load_medals(), top_n=2)
    assert real_top["country"].tolist() == ["United States", "China"]


def test_all_tabs_update_and_logger_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    filters = GlobalFilters(nocs=["USA"], sports=[], medal_types=["Gold Medal"])
    ga_outs = global_analysis.update(filters)
    ath_outs = athletes.update(filters)
    comp_outs = competition.update(filters)
    assert "USA" in ga_outs[0]
    assert "Athletes Explorer" in ath_outs[0]
    assert "Competition Schedule & Venues" in comp_outs[0]

    missing_coach_row = load_athletes(include_alternates=False)
    missing_coach_row = missing_coach_row[missing_coach_row["coach"].isna()].iloc[0]
    assert "Not available in dataset" in athletes.render_profile_card_html(missing_coach_row, None)

    html_coach_row = missing_coach_row.copy()
    html_coach_row["coach"] = "<p>Coach One</p><p>Coach Two</p>"
    coach_card = athletes.render_profile_card_html(html_coach_row, None)
    assert "<p>" not in coach_card and "&lt;p&gt;" not in coach_card
    assert "Coach One; Coach Two" in coach_card

    result = predict_with_explanation(
        {
            "discipline": "Swimming",
            "continent": "Europe",
            "is_host": 1,
            "n_athletes": 20,
            "noc_total_athletes": 300,
            "noc_n_sports": 35,
            "pct_female": 0.5,
            "mean_age": 24.5,
            "std_age": 3.2,
        }
    )
    assert 0.0 <= result.probability <= 1.0
    assert 0.0 <= result.confidence <= 1.0

    monkeypatch.setattr(logger_mod, "FALLBACK_LOG_PATH", tmp_path / "inference_logs.jsonl")
    monkeypatch.setattr(logger_mod, "load_dotenv", lambda *args, **kwargs: False)
    monkeypatch.setenv("WANDB_API_KEY", "")

    logger = logger_mod.WandbInferenceLogger()
    logged_online = logger.log_query(
        inputs={"discipline": "Swimming", "n_athletes": 20},
        prediction=result.prediction,
        confidence=result.probability,
        latency_ms=1.5,
        feedback="helpful",
    )
    assert logged_online is False
    assert (tmp_path / "inference_logs.jsonl").exists()


def test_gradio_app_constructs() -> None:
    from app import create_app

    blocks = create_app()
    assert isinstance(blocks, gr.Blocks)


def test_country_flag_svgs_and_neutral_fallbacks() -> None:
    from src.tabs.visual_assets import render_country_with_flag_html, render_flag_svg

    fra_svg = render_flag_svg("FRA")
    assert fra_svg.startswith("<svg") and 'aria-hidden="true"' in fra_svg
    assert "#002395" in fra_svg

    # Special delegations and unmapped codes use neutral fallback badges, never guessed flags
    ain_svg = render_flag_svg("AIN")
    eor_svg = render_flag_svg("EOR")
    kos_svg = render_flag_svg("KOS")
    assert "AIN" in ain_svg and "#F5F3F0" in ain_svg
    assert "EOR" in eor_svg and "#F5F3F0" in eor_svg
    assert "KOS" in kos_svg and "#F5F3F0" in kos_svg

    badge = render_country_with_flag_html("France", "FRA", show_noc=True)
    assert "<svg" in badge and "France (FRA)" in badge

    ga_outs = global_analysis.update(GlobalFilters(nocs=["FRA"]))
    assert "<svg" in str(ga_outs[6]["Country"].iloc[0]) and "France" in str(ga_outs[6]["Country"].iloc[0])


def test_sport_icon_svgs_cover_all_45_sports_and_fallback() -> None:
    from src.tabs.visual_assets import (
        get_sport_icon_category,
        render_sport_icon_svg,
        render_sport_with_icon_html,
    )

    sports = get_filter_options()["sports"]
    assert len(sports) == 45
    for sport in sports:
        assert get_sport_icon_category(sport) != "default"
        svg = render_sport_icon_svg(sport)
        assert svg.startswith("<svg") and 'aria-hidden="true"' in svg

    assert get_sport_icon_category("Unknown Future Sport") == "default"
    badge = render_sport_with_icon_html("Swimming")
    assert "<svg" in badge and "Swimming" in badge


def test_dropdown_option_icon_css_covers_all_nocs_and_sports() -> None:
    from src.tabs.visual_assets import build_filter_dropdown_icon_css

    opts = get_filter_options()
    css = build_filter_dropdown_icon_css(opts["nocs"], opts["sports"])
    for code in ("FRA", "USA", "AIN", "EOR", "KOS"):
        assert f'li.item[aria-label="{code}"]::before' in css
    for sport in opts["sports"]:
        assert f'li.item[aria-label="{sport}"]::before' in css
    assert "data:image/svg+xml;base64," in css

    from src.data_loader import load_noc_reference
    from src.tabs.visual_assets import _FLAG_RECIPES, render_flag_svg

    assert "ISR" not in _FLAG_RECIPES
    assert "ISR" in render_flag_svg("ISR") and "#F5F3F0" in render_flag_svg("ISR")

    ref = load_noc_reference(represented_only=True)
    expected_iso3 = {
        str(r.iso3).strip().upper()
        for r in ref.itertuples()
        if str(r.iso3).strip() and str(r.noc_code).strip().upper() != "ISR"
    }
    assert expected_iso3.issubset(set(_FLAG_RECIPES.keys()))
    assert '.country-flag-dropdown ul.options li.item[aria-label="France (FRA)"]::before' in css

    from app import create_app

    demo = create_app()
    country_dropdown = next(
        comp
        for comp in demo.blocks.values()
        if "filter-dropdown-country" in (getattr(comp, "elem_classes", None) or [])
    )
    choice_values = [c[1] if isinstance(c, (tuple, list)) else c for c in country_dropdown.choices]
    assert "ISR" not in choice_values
