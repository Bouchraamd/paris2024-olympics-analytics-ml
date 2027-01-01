"""Tests for Milestone 2 reference data and Global Analysis, Athletes, Competition tabs."""

from __future__ import annotations

from pathlib import Path
import pandas as pd

from src.data_loader import (
    DATA_RAW_DIR,
    load_athletes,
    load_events,
    load_medals,
    load_noc_reference,
    load_preliminary_schedules,
    load_raw_table,
    load_venues_with_coordinates,
)
from src.filters import GlobalFilters, filter_medals
from src.tabs import athletes, competition, global_analysis, overview


def test_ioc_to_iso_mapping_and_unmapped_codes() -> None:
    ref_all = load_noc_reference(represented_only=False)
    ref_rep = load_noc_reference(represented_only=True)

    assert len(ref_all) == 224
    assert len(ref_rep) == 206

    mapped = ref_rep[ref_rep["iso3"] != ""]
    unmapped = ref_rep[ref_rep["iso3"] == ""]
    assert len(mapped) == 203
    assert mapped["iso3"].nunique() == 203
    assert set(unmapped["noc_code"]) == {"AIN", "EOR", "KOS"}

    # Verify diverged IOC vs ISO codes (Bahrain vs Brunei, Germany, Switzerland)
    code_map = ref_rep.set_index("noc_code")["iso3"].to_dict()
    assert code_map["BRN"] == "BHR"
    assert code_map["BRU"] == "BRN"
    assert code_map["GER"] == "DEU"
    assert code_map["SUI"] == "CHE"


def test_continent_aggregation_and_zero_medal_countries() -> None:
    medals_df = load_medals()
    noc_ref = load_noc_reference(represented_only=True)

    country_tbl = global_analysis.prepare_country_medal_table(medals_df, noc_ref)
    assert len(country_tbl) == 206
    assert int((country_tbl["Total"] == 0).sum()) == 114
    assert int(country_tbl["Total"].sum()) == 1044

    continent_df = global_analysis.prepare_continent_summary(country_tbl)
    assert int(continent_df["Total"].sum()) == 1044
    assert "Unmapped" in set(continent_df["continent"])

    # Unmapped AIN medals remain accounted for in continent summary
    ain_row = country_tbl[country_tbl["noc_code"] == "AIN"].iloc[0]
    assert int(ain_row["Total"]) == 5
    assert ain_row["iso3"] == ""


def test_athlete_search_missing_measurements_and_medals() -> None:
    # Search by name + unique code extraction
    filtered = athletes.filter_athletes_local(
        GlobalFilters(nocs=["FRA"], sports=["Swimming"]),
        search_query="MARCHAND",
        gender_choice="Male",
        include_alternates=False,
    )
    assert not filtered.empty
    marchand_row = filtered.iloc[0]
    label = athletes.format_athlete_choice(marchand_row)
    assert athletes.parse_athlete_code(label) == int(marchand_row["code"])

    medals_records = athletes.get_athlete_medal_records(int(marchand_row["code"]))
    assert len(medals_records) == 5

    # Missing height/weight must never render as 0 cm / 0 kg, and rows are retained
    all_ath = load_athletes(include_alternates=True)
    zero_weight_row = all_ath[all_ath["weight"] == 0.0].iloc[0]
    card_html = athletes.render_profile_card_html(zero_weight_row, pd.DataFrame())
    assert "0 kg" not in card_html
    assert "Not reported" in card_html
    assert "does not imply non-participation" in card_html

    # Athlete with non-medallist squad entry is explicitly labeled
    med_all = athletes.load_medallists(medallists_only=False)
    non_med_code = int(med_all[med_all["is_medallist"] == False].iloc[0]["code_athlete"])  # noqa: E712
    ath_row = all_ath[all_ath["code"] == non_med_code].iloc[0]
    card_non_med = athletes.render_profile_card_html(
        ath_row, athletes.get_athlete_medal_records(non_med_code)
    )
    assert "non-medallist squad entry" in card_non_med


def test_competition_deduplication_ceremonies_and_venue_fallback() -> None:
    prelim_raw = load_preliminary_schedules(deduplicate=False)
    prelim_dedup = load_preliminary_schedules(deduplicate=True)
    assert len(prelim_raw) == 2298
    assert len(prelim_dedup) == 2006

    no_cancel = competition.filter_competition_schedules(
        GlobalFilters(), include_cancelled=False, include_ceremonies=False
    )
    assert not no_cancel["is_cancelled"].any()
    assert not no_cancel["is_ceremony"].any()
    assert len(no_cancel) == 3823

    # All 35 venues have verified coordinates
    venues_df = load_venues_with_coordinates()
    assert len(venues_df) == 35
    assert venues_df["has_coordinates"].all()

    # Fixture testing unmapped venue fallback without inventing coordinates
    sched_fixture = pd.DataFrame(
        [
            {
                "venue_canonical": "Stade de France",
                "status": "FINISHED",
                "is_cancelled": False,
                "sport": "Athletics",
            },
            {
                "venue_canonical": "Unknown Temporary Venue",
                "status": "SCHEDULED",
                "is_cancelled": False,
                "sport": "Boxing",
            },
        ]
    )
    mapped_df, unmapped_df = competition.prepare_venue_summary(sched_fixture, venues_df)
    assert mapped_df["venue"].tolist() == ["Stade de France"]
    assert unmapped_df["venue"].tolist() == ["Unknown Temporary Venue"]
    assert bool(unmapped_df.iloc[0]["has_coordinates"]) is False


def test_empty_filter_results_and_cross_tab_consistency() -> None:
    empty_noc = GlobalFilters(nocs=["ZZZ"], sports=[], medal_types=[])
    ov_outs = overview.update(empty_noc)
    ga_outs = global_analysis.update(empty_noc)
    ath_outs = athletes.update(empty_noc)
    comp_outs = competition.update(empty_noc)

    assert "0" in ov_outs[0]
    assert "`0` matching records" in ga_outs[0]
    assert "No athlete records match" in ath_outs[0]
    assert comp_outs[0] is not None

    # Cross-tab consistency for FRA + Swimming
    fra_swim = GlobalFilters(nocs=["FRA"], sports=["Swimming"], medal_types=["Gold Medal"])
    medals_sub = filter_medals(load_medals(), fra_swim)
    ga_fra = global_analysis.update(fra_swim)
    ov_fra = overview.update(fra_swim)
    assert f"{len(medals_sub):,}" in ga_fra[0]
    assert f"Gold {len(medals_sub)}" in ov_fra[0]


def test_preliminary_whitespace_and_hardened_dashboard_views() -> None:
    prelim_raw = load_raw_table("schedules_preliminary")
    prelim_clean = load_preliminary_schedules(deduplicate=True)
    raw_ws = int((prelim_raw["sport"].astype(str) != prelim_raw["sport"].astype(str).str.strip()).sum())
    clean_ws = int((prelim_clean["sport_clean"].astype(str) != prelim_clean["sport_clean"].astype(str).str.strip()).sum())
    assert raw_ws == 77
    assert clean_ws == 0

    # Global Analysis includes country grouped chart and handles continent filter
    ga_outs = global_analysis.update(GlobalFilters(), metric_label="Gold Medals", selected_continent="Europe")
    assert "Continent=Europe" in ga_outs[0]
    assert len(ga_outs[3].data) == 3  # Gold, Silver, Bronze grouped country bars

    # Athletes profile surfaces inactive / non-current status cleanly
    all_ath = load_athletes(include_alternates=True)
    non_curr = all_ath[all_ath["current"] == False].iloc[0]  # noqa: E712
    card_non_curr = athletes.render_profile_card_html(non_curr, pd.DataFrame())
    assert "Inactive / Non-current" in card_non_curr

    # Competition map presets and preliminary table
    assert set(competition.MAP_VIEWPORTS.keys()) == {"Paris Region", "All France", "All Venues (incl. Tahiti)"}
    comp_outs = competition.update(GlobalFilters(), map_region="All France")
    assert len(comp_outs) == 8
    assert not comp_outs[7].empty


def test_results_files_inventory_schemas_and_joins() -> None:
    results_dir = DATA_RAW_DIR / "results"
    files = sorted(results_dir.glob("*.csv"))
    assert len(files) == 45

    dfs = [pd.read_csv(f, low_memory=False) for f in files]
    common_cols = set.intersection(*(set(d.columns) for d in dfs))
    assert {
        "date",
        "stage_code",
        "event_code",
        "event_name",
        "event_stage",
        "stage",
        "gender",
        "discipline_name",
        "discipline_code",
        "venue",
        "participant_code",
        "participant_name",
        "participant_type",
        "participant_country_code",
        "participant_country",
        "result",
    }.issubset(common_cols)

    all_res = pd.concat(dfs, ignore_index=True)
    assert len(all_res) == 21316
    assert int(all_res.duplicated().sum()) == 0

    athletes_codes = set(load_athletes(include_alternates=True)["code"].astype(str))
    teams_codes = set(load_raw_table("teams")["code"].astype(str))
    events_df = load_events()
    event_pairs = set(zip(events_df["sport"], events_df["event"]))
    res_pairs = set(zip(all_res["discipline_name"], all_res["event_name"]))
    assert res_pairs == event_pairs

    team_rows = all_res[all_res["participant_type"] == "Team"]
    person_rows = all_res[all_res["participant_type"] == "Person"]
    assert team_rows["participant_code"].astype(str).isin(teams_codes).all()

    orphan_persons = person_rows[~person_rows["participant_code"].astype(str).isin(athletes_codes)]
    assert set(orphan_persons["participant_code"].astype(str)) == {"1980524", "1878325", "1918038"}

    medals_codes = set(load_medals()["code"].astype(str))
    assert medals_codes.issubset(set(all_res["participant_code"].astype(str)))

    from src.data_loader import load_sport_results_summary

    res_summary = load_sport_results_summary()
    assert len(res_summary) == 45
    assert int(res_summary["events"].sum()) == 329
    assert int(res_summary["stage_entries"].sum()) == 21316

    podium_fig, podium_tbl = competition._build_podium_progression_views(["Swimming"])
    assert len(podium_tbl) == 1
    assert int(podium_tbl.iloc[0]["Events"]) == 35
    assert podium_fig is not None


def test_noc_sports_dna_and_surprise_comparator() -> None:
    global_analysis.build_noc_sports_dna_table.cache_clear()
    dna_df = global_analysis.build_noc_sports_dna_table()
    assert len(dna_df) == 206
    assert int(dna_df["Total"].sum()) == 1044

    for score_col in (
        "scale_score",
        "breadth_score",
        "gender_parity_score",
        "efficiency_score",
        "surprise_score",
    ):
        assert float(dna_df[score_col].min()) >= 0.0
        assert float(dna_df[score_col].max()) <= 100.0

    fra_row = dna_df[dna_df["noc_code"] == "FRA"].iloc[0]
    ken_row = dna_df[dna_df["noc_code"] == "KEN"].iloc[0]
    assert int(fra_row["n_athletes"]) == 592
    assert float(ken_row["oof_surprise"]) > 0.0
    assert float(fra_row["oof_surprise"]) < 0.0

    radar_fig = global_analysis.build_head_to_head_radar("FRA", "KEN", dna_df=dna_df)
    assert len(radar_fig.data) == 2
    same_fig = global_analysis.build_head_to_head_radar("FRA", "FRA", dna_df=dna_df)
    assert len(same_fig.data) == 2

    for mode in global_analysis.SURPRISE_MODES:
        bar_fig = global_analysis.build_surprise_leaderboard_chart(mode=mode, dna_df=dna_df)
        assert len(bar_fig.data) == 1
        assert len(bar_fig.data[0].x) == 12

    card_html = global_analysis.render_head_to_head_card_html("FRA", "KEN", dna_df=dna_df)
    assert "France" in card_html and "Kenya" in card_html
    assert "<svg" in card_html
    assert "OOF Surprise" in card_html


def test_unsupervised_noc_kmeans_clustering_and_pca_views() -> None:
    from src.ml.clustering import CLUSTER_FEATURE_NAMES, fit_noc_strategy_clusters

    global_analysis.build_noc_sports_dna_table.cache_clear()
    global_analysis.get_cached_noc_clusters.cache_clear()

    dna_df = global_analysis.build_noc_sports_dna_table()
    res = fit_noc_strategy_clusters(dna_df, n_clusters=4)

    assert len(res.noc_table) == 206
    assert res.selected_k == 4
    assert res.optimal_k in res.silhouette_by_k
    assert sum(res.pca_variance_ratio) > 0.85
    assert res.selected_silhouette > 0.30
    assert set(res.silhouette_by_k.keys()) == {2, 3, 4, 5, 6}
    assert int(res.summary_table["NOCs"].sum()) == 206
    assert int(res.summary_table["Total Medals"].sum()) == 1044

    # Leakage guard: clusters only rely on pre-Games structural inputs
    assert "Total" not in CLUSTER_FEATURE_NAMES
    assert "oof_surprise" not in CLUSTER_FEATURE_NAMES

    banner, pca_fig, sil_fig, tbl = global_analysis._update_cluster_views("FRA", "KEN", 4)
    assert "Silhouette Score" in banner and "France" in banner and "Kenya" in banner
    assert len(pca_fig.data) >= 4
    assert len(sil_fig.data) == 1
    assert len(tbl) == 4

