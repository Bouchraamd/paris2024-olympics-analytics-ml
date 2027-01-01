"""Global Analysis tab: Country choropleth, grouped country bars, Continent comparison, hierarchy, and sport/gender views."""

from __future__ import annotations

from functools import lru_cache
import html
import json
from typing import Any, Callable

import gradio as gr
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.data_loader import load_athletes, load_medals, load_noc_reference
from src.filters import GlobalFilters, filter_medals, normalize_filters
from src.ml.clustering import (
    DEFAULT_N_CLUSTERS,
    NocClusteringResult,
    fit_noc_strategy_clusters,
)
from src.ml.config import DEFAULT_REGRESSION_REPORT_PATH
from src.tabs.ui_theme import GENDER_COLORS, MEDAL_COLORS, PALETTE, apply_editorial_layout, empty_figure
from src.tabs.visual_assets import render_country_with_flag_html


SURPRISE_MODES: list[str] = [
    "Top Overperformers (+)",
    "Top Underperformers (-)",
    "Highest Efficiency (Medals / 100 Athletes)",
]


CHOROPLETH_METRICS: dict[str, str] = {
    "Total Medals": "Total",
    "Gold Medals": "Gold Medal",
    "Silver Medals": "Silver Medal",
    "Bronze Medals": "Bronze Medal",
}


def _empty_figure(title: str, message: str = "No data matches current filters.") -> go.Figure:
    """Return a clean empty Plotly figure with an explanatory annotation."""
    return empty_figure(title, message, height=420)


def prepare_country_medal_table(
    medals_df: pd.DataFrame,
    noc_ref_df: pd.DataFrame,
    filters: GlobalFilters | None = None,
) -> pd.DataFrame:
    """Aggregate filtered event-level medals per represented NOC with ISO-3 and continent.

    Countries with zero medals under the active filter are preserved with 0 counts
    so choropleth and summary tables distinguish zero-medal countries from unmapped NOCs.
    """
    base = noc_ref_df[noc_ref_df["is_represented_2024"]].copy()
    if filters and filters.nocs:
        base = base[base["noc_code"].isin(filters.nocs)].copy()

    if base.empty:
        return pd.DataFrame(
            columns=[
                "noc_code",
                "country",
                "iso3",
                "continent",
                "mapping_status",
                "Gold Medal",
                "Silver Medal",
                "Bronze Medal",
                "Total",
            ]
        )

    if medals_df.empty:
        for col in ("Gold Medal", "Silver Medal", "Bronze Medal", "Total"):
            base[col] = 0
        return base.reset_index(drop=True)

    counts = (
        medals_df.pivot_table(
            index="country_code",
            columns="medal_type",
            aggfunc="size",
            fill_value=0,
        )
        .reset_index()
        .rename(columns={"country_code": "noc_code"})
    )
    for col in ("Gold Medal", "Silver Medal", "Bronze Medal"):
        if col not in counts.columns:
            counts[col] = 0
    counts["Total"] = counts["Gold Medal"] + counts["Silver Medal"] + counts["Bronze Medal"]

    merged = base.merge(
        counts[["noc_code", "Gold Medal", "Silver Medal", "Bronze Medal", "Total"]],
        on="noc_code",
        how="left",
    )
    for col in ("Gold Medal", "Silver Medal", "Bronze Medal", "Total"):
        merged[col] = merged[col].fillna(0).astype(int)

    return merged.sort_values(
        by=["Gold Medal", "Silver Medal", "Bronze Medal", "Total", "country"],
        ascending=[False, False, False, False, True],
    ).reset_index(drop=True)


def prepare_continent_summary(country_table: pd.DataFrame) -> pd.DataFrame:
    """Aggregate country-level event medals by continent."""
    if country_table.empty:
        return pd.DataFrame(
            columns=["continent", "nocs_count", "medalling_nocs", "Gold Medal", "Silver Medal", "Bronze Medal", "Total"]
        )

    summary = (
        country_table.assign(has_medal=country_table["Total"] > 0)
        .groupby("continent", as_index=False)
        .agg(
            nocs_count=("noc_code", "nunique"),
            medalling_nocs=("has_medal", "sum"),
            **{
                "Gold Medal": ("Gold Medal", "sum"),
                "Silver Medal": ("Silver Medal", "sum"),
                "Bronze Medal": ("Bronze Medal", "sum"),
                "Total": ("Total", "sum"),
            },
        )
        .sort_values(
            by=["Total", "Gold Medal", "continent"],
            ascending=[False, False, True],
        )
        .reset_index(drop=True)
    )
    return summary


def prepare_hierarchy_data(
    medals_df: pd.DataFrame,
    noc_ref_df: pd.DataFrame,
) -> pd.DataFrame:
    """Build Continent -> Country -> Sport -> Medal Count table from event-level medals."""
    if medals_df.empty:
        return pd.DataFrame(columns=["continent", "country", "sport", "medal_count"])

    sport_col = "sport" if "sport" in medals_df.columns else "discipline"
    joined = medals_df.merge(
        noc_ref_df[["noc_code", "continent"]],
        left_on="country_code",
        right_on="noc_code",
        how="left",
    )
    joined["continent"] = joined["continent"].fillna("Unmapped")
    grouped = (
        joined.groupby(["continent", "country", sport_col], as_index=False)
        .size()
        .rename(columns={sport_col: "sport", "size": "medal_count"})
    )
    return grouped


def _build_choropleth(
    country_table: pd.DataFrame,
    metric_label: str = "Total Medals",
) -> go.Figure:
    """Build an interactive world map of medal results."""
    metric_col = CHOROPLETH_METRICS.get(metric_label, "Total")
    mapped = country_table[
        country_table["iso3"].astype(str).str.len() == 3
    ].copy()

    if mapped.empty:
        return _empty_figure("Global Medal Distribution")

    fig = px.choropleth(
        mapped,
        locations="iso3",
        locationmode="ISO-3",
        color=metric_col,
        hover_name="country",
        hover_data={
            "iso3": False,
            "noc_code": False,
            "continent": True,
            "Gold Medal": True,
            "Silver Medal": True,
            "Bronze Medal": True,
            "Total": True,
        },
        color_continuous_scale="YlGnBu",
        title=f"Global Distribution of {metric_label}",
        labels={
            "continent": "Continent",
            "Gold Medal": "Gold",
            "Silver Medal": "Silver",
            "Bronze Medal": "Bronze",
            "Total": "Total Medals",
        },
    )

    if len(mapped) <= 10:
        fig.update_geos(
            showframe=False,
            showcoastlines=True,
            projection_type="natural earth",
            fitbounds="locations",
        )
    else:
        fig.update_geos(
            showframe=False,
            showcoastlines=True,
            projection_type="natural earth",
            lataxis_range=[-56, 82],
            lonaxis_range=[-170, 180],
        )
    fig.update_layout(
        geo={"domain": {"x": [0.0, 0.93], "y": [0.0, 1.0]}},
        coloraxis_colorbar={
            "title": metric_label,
            "len": 0.76,
            "y": 0.44,
            "yanchor": "middle",
            "thickness": 14,
            "x": 0.96,
        },
    )
    return apply_editorial_layout(
        fig,
        height=440,
        show_legend=False,
        margin={"l": 6, "r": 56, "t": 56, "b": 6},
    )

def _build_continent_chart(continent_df: pd.DataFrame) -> go.Figure:
    """Compare medal results across continents."""
    if continent_df.empty or int(continent_df["Total"].sum()) == 0:
        return _empty_figure("Medal Distribution by Continent")

    melted = continent_df.melt(
        id_vars=["continent", "nocs_count", "medalling_nocs", "Total"],
        value_vars=["Gold Medal", "Silver Medal", "Bronze Medal"],
        var_name="medal_type",
        value_name="count",
    )

    fig = px.bar(
        melted,
        x="continent",
        y="count",
        color="medal_type",
        barmode="group",
        color_discrete_map=MEDAL_COLORS,
        hover_data={
            "nocs_count": True,
            "medalling_nocs": True,
            "Total": True,
            "count": True,
        },
        title="Medal Distribution Across Continents",
        labels={
            "continent": "Continent",
            "count": "Medal Entries",
            "medal_type": "Medal Type",
            "nocs_count": "Participating Delegations",
            "medalling_nocs": "Delegations with Medals",
            "Total": "Total Medal Entries",
        },
    )

    fig.update_layout(
        xaxis_title="Continent",
        yaxis_title="Number of Medal Entries",
    )
    return apply_editorial_layout(
        fig,
        height=420,
        legend_position="top",
        margin={"t": 96, "l": 24, "r": 28, "b": 64},
    )
def _build_country_grouped_chart(
    country_table: pd.DataFrame,
    top_n: int = 12,
) -> go.Figure:
    """Compare Gold, Silver and Bronze medals across leading countries."""
    medalling = country_table[country_table["Total"] > 0].head(top_n)

    if medalling.empty:
        return _empty_figure("Top Countries by Medal Type")

    melted = medalling.melt(
        id_vars=["country", "continent", "Total"],
        value_vars=["Gold Medal", "Silver Medal", "Bronze Medal"],
        var_name="medal_type",
        value_name="count",
    )

    fig = px.bar(
        melted,
        x="country",
        y="count",
        color="medal_type",
        barmode="group",
        category_orders={
            "country": medalling["country"].tolist(),
            "medal_type": ["Gold Medal", "Silver Medal", "Bronze Medal"],
        },
        color_discrete_map=MEDAL_COLORS,
        hover_data={
            "continent": True,
            "Total": True,
            "count": True,
        },
        title=f"Top {len(medalling)} Countries by Medal Type",
        labels={
            "country": "Country",
            "count": "Medal Entries",
            "medal_type": "Medal Type",
            "continent": "Continent",
            "Total": "Total Medal Entries",
        },
    )

    fig.update_layout(
        xaxis_title="Country",
        yaxis_title="Number of Medal Entries",
        xaxis_tickangle=-30,
    )
    return apply_editorial_layout(
        fig,
        height=440,
        legend_position="top",
        margin={"t": 96, "l": 24, "r": 28, "b": 92},
    )

def _build_hierarchy_chart(hierarchy_df: pd.DataFrame) -> go.Figure:
    """Explore medal distribution by continent, country and sport."""
    if hierarchy_df.empty:
        return _empty_figure("Medal Distribution by Continent, Country and Sport")

    fig = px.treemap(
        hierarchy_df,
        path=["continent", "country", "sport"],
        values="medal_count",
        color="continent",
        color_discrete_sequence=[
            PALETTE["navy"],
            PALETTE["teal"],
            PALETTE["gold"],
            PALETTE["bronze"],
            PALETTE["silver"],
            "#2E6F95",
            "#6B46C1",
        ],
        custom_data=["medal_count"],
        title="Medals by Continent, Country & Sport",
    )

    fig.update_traces(
        root_color=PALETTE["surface_low"],
        textinfo="label+value",
        texttemplate="<b>%{label}</b><br>%{value:,} medals",
        hovertemplate=(
            "<b>%{label}</b><br>"
            "Medal entries: %{value:,}<br>"
            "<extra></extra>"
        ),
        marker={"line": {"width": 1, "color": "white"}},
    )

    fig.update_layout(uniformtext={"minsize": 10, "mode": "hide"})
    return apply_editorial_layout(
        fig,
        height=460,
        show_legend=False,
        margin={"l": 10, "r": 15, "t": 65, "b": 10},
    )

def _build_sport_gender_chart(medals_df: pd.DataFrame) -> go.Figure:
    """Compare medal entries across sports and participation categories."""
    if medals_df.empty:
        return _empty_figure("Medal Distribution by Sport and Category")

    sport_col = "sport" if "sport" in medals_df.columns else "discipline"

    top_sports = medals_df[sport_col].value_counts().head(15).index.tolist()
    subset = medals_df[medals_df[sport_col].isin(top_sports)]

    grouped = (
        subset.groupby([sport_col, "gender_normalized"], as_index=False)
        .size()
        .rename(columns={sport_col: "sport", "size": "medals"})
    )

    fig = px.bar(
        grouped,
        x="medals",
        y="sport",
        color="gender_normalized",
        orientation="h",
        barmode="stack",
        category_orders={"sport": top_sports[::-1]},
        color_discrete_map=GENDER_COLORS,
        hover_data={
            "sport": True,
            "gender_normalized": True,
            "medals": True,
        },
        title="Top 15 Sports by Participation Category",
        labels={
            "sport": "Sport",
            "medals": "Medal Entries",
            "gender_normalized": "Participation Category",
        },
    )

    fig.update_layout(
        xaxis_title="Number of Medal Entries",
        yaxis_title="Sport",
    )
    return apply_editorial_layout(
        fig,
        height=460,
        legend_position="top",
        margin={"t": 96, "l": 24, "r": 28, "b": 52},
    )
def _render_methodology_summary(
    country_table: pd.DataFrame,
    medals_df: pd.DataFrame,
    filters: GlobalFilters,
    selected_continent: str = "All",
) -> str:
    """Summarize the current medal view in user-friendly language."""
    total_medals = len(medals_df)
    represented_nocs = len(country_table)

    zero_medal_nocs = (
        int((country_table["Total"] == 0).sum())
        if not country_table.empty
        else 0
    )

    unmapped_count = (
        int((country_table["iso3"].astype(str).str.len() != 3).sum())
        if not country_table.empty
        else 0
    )

    scope_parts = []

    if selected_continent and selected_continent != "All":
        scope_parts.append(f"Continent={selected_continent}")

    if filters.nocs:
        selected_delegations = []

        for code in filters.nocs:
            matches = country_table.loc[
                country_table["noc_code"] == code, "country"
            ]

            if not matches.empty:
                selected_delegations.append(
                    f"{matches.iloc[0]} ({code})"
                )
            else:
                selected_delegations.append(code)

        scope_parts.append(
            f"Selected delegations: {', '.join(selected_delegations)}"
        )

    if filters.sports:
        scope_parts.append(
            f"Selected sports: {', '.join(filters.sports)}"
        )

    if filters.medal_types:
        friendly_medals = [
            medal.replace(" Medal", "")
            for medal in filters.medal_types
        ]
        scope_parts.append(
            f"Medal types: {', '.join(friendly_medals)}"
        )

    scope_text = (
        " · ".join(scope_parts)
        if scope_parts
        else "All represented delegations"
    )

    if total_medals == 0:
        medal_summary = (
            "No medals match the current selection "
            "(`0` matching records)."
        )
    else:
        medal_summary = (
            f"The current view covers **{total_medals:,} medal entries**."
        )

    map_note = ""
    if unmapped_count:
        map_note = (
            f"\n\n**Map coverage:** {unmapped_count} delegations "
            "are not displayed on the map but remain included "
            "in the totals and comparisons."
        )

    return (
        "### Global medal overview\n\n"
        f"{medal_summary} "
        f"It includes **{represented_nocs} delegations**.\n\n"
        f"**Selected view:** {scope_text}.\n\n"
        f"**Delegations without medals:** {zero_medal_nocs} "
        "delegations have no medals within the current selection. "
        "They remain included in the comparison."
        f"{map_note}\n\n"
        "Explore the charts below to compare medal results by "
        "medal type, continent, country, sport and participation category. "
        "Next, open **Athletes** to inspect the individual competitors and medallists behind these totals."
    )

def _load_oof_noc_residuals() -> dict[str, dict[str, Any]]:
    """Load cached out-of-fold per-NOC residual stats from regression evaluation report."""
    if not DEFAULT_REGRESSION_REPORT_PATH.exists():
        return {}
    try:
        report = json.loads(DEFAULT_REGRESSION_REPORT_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}

    audit = report.get("oof_residual_audit", {})
    rows = audit.get("all_noc_residuals") or (
        audit.get("top_noc_overperformers", []) + audit.get("top_noc_underperformers", [])
    )
    return {str(r["country_code"]): dict(r) for r in rows if r.get("country_code")}


@lru_cache(maxsize=1)
def build_noc_sports_dna_table() -> pd.DataFrame:
    """Build per-NOC Sports DNA & out-of-fold Conformal Surprise metrics across all 206 NOCs."""
    noc_ref = load_noc_reference(represented_only=True).copy()
    athletes = load_athletes(include_alternates=False).copy()
    medals = load_medals().copy()
    oof_map = _load_oof_noc_residuals()

    if noc_ref.empty:
        return pd.DataFrame()

    if not athletes.empty:
        ath_summary = (
            athletes.groupby("country_code", sort=True)
            .agg(
                n_athletes=("code", "nunique"),
                n_sports=("disciplines_list", lambda s: len({str(d).strip() for lst in s for d in lst if str(d).strip()})),
                pct_female=("gender", lambda s: float((s == "Female").mean()) if len(s) else 0.0),
            )
            .reset_index()
            .rename(columns={"country_code": "noc_code"})
        )
    else:
        ath_summary = pd.DataFrame(columns=["noc_code", "n_athletes", "n_sports", "pct_female"])

    medal_table = prepare_country_medal_table(medals, noc_ref, GlobalFilters())
    merged = medal_table.merge(ath_summary, on="noc_code", how="left")
    merged["n_athletes"] = merged["n_athletes"].fillna(0).astype(int)
    merged["n_sports"] = merged["n_sports"].fillna(0).astype(int)
    merged["pct_female"] = merged["pct_female"].fillna(0.0).astype(float)

    merged["medals_per_100_athletes"] = [
        round(float(tot) / max(int(na), 1) * 100.0, 2) if int(na) > 0 else 0.0
        for tot, na in zip(merged["Total"], merged["n_athletes"])
    ]
    merged["oof_expected_medals"] = [
        round(float(oof_map.get(str(code), {}).get("oof_expected_medals", float(tot))), 2)
        for code, tot in zip(merged["noc_code"], merged["Total"])
    ]
    merged["oof_surprise"] = [
        round(float(oof_map[str(code)]["net_residual"]), 2)
        if str(code) in oof_map
        else round(float(tot) - float(exp), 2)
        for code, tot, exp in zip(merged["noc_code"], merged["Total"], merged["oof_expected_medals"])
    ]
    merged["surprising_sports"] = [
        int(oof_map.get(str(code), {}).get("surprising_sports", 0))
        for code in merged["noc_code"]
    ]

    max_ath = max(int(merged["n_athletes"].max()), 1)
    max_sports = max(int(merged["n_sports"].max()), 1)
    max_eff = max(float(merged["medals_per_100_athletes"].max()), 1.0)

    merged["scale_score"] = np.round(np.log1p(merged["n_athletes"]) / np.log1p(max_ath) * 100.0, 1)
    merged["breadth_score"] = np.round(merged["n_sports"] / float(max_sports) * 100.0, 1)
    merged["gender_parity_score"] = np.round(
        np.clip((1.0 - 2.0 * np.abs(merged["pct_female"] - 0.5)) * 100.0, 0.0, 100.0), 1
    )
    merged["efficiency_score"] = np.round(
        np.log1p(merged["medals_per_100_athletes"]) / np.log1p(max_eff) * 100.0, 1
    )
    merged["surprise_score"] = np.round(
        50.0 + 50.0 * np.tanh(merged["oof_surprise"].to_numpy(dtype=float) / 15.0), 1
    )

    return merged.sort_values(
        by=["oof_surprise", "Total", "Gold Medal", "country"],
        ascending=[False, False, False, True],
    ).reset_index(drop=True)


def build_head_to_head_radar(
    noc_a: str,
    noc_b: str,
    dna_df: pd.DataFrame | None = None,
) -> go.Figure:
    """Build a 5-axis normalized Sports DNA radar comparing two NOCs."""
    df = dna_df if dna_df is not None else build_noc_sports_dna_table()
    if df.empty:
        return _empty_figure("Head-to-Head NOC Sports DNA")

    axes = [
        "Delegation Scale",
        "Sport Breadth",
        "Gender Balance",
        "Medal Efficiency",
        "Model Surprise",
    ]
    closed_axes = axes + [axes[0]]

    fig = go.Figure()
    selections = [
        (noc_a, PALETTE["teal"], "rgba(0, 106, 99, 0.22)"),
        (noc_b, PALETTE["gold"], "rgba(181, 133, 22, 0.22)"),
    ]
    for idx, (code, color, fill_rgba) in enumerate(selections):
        match = df[df["noc_code"] == code]
        if match.empty:
            continue
        row = match.iloc[0]
        vals = [
            float(row["scale_score"]),
            float(row["breadth_score"]),
            float(row["gender_parity_score"]),
            float(row["efficiency_score"]),
            float(row["surprise_score"]),
        ]
        hover_labels = [
            f"Athletes: {int(row['n_athletes']):,} (Score {vals[0]:.1f}/100)",
            f"Sports Entered: {int(row['n_sports'])} (Score {vals[1]:.1f}/100)",
            f"Female Share: {row['pct_female']:.1%} (Parity {vals[2]:.1f}/100)",
            f"Medals / 100 Athletes: {row['medals_per_100_athletes']:.2f} (Score {vals[3]:.1f}/100)",
            f"OOF Surprise: {row['oof_surprise']:+.2f} medals (Score {vals[4]:.1f}/100)",
        ]
        suffix = " (B)" if idx == 1 and noc_a == noc_b else ""
        fig.add_trace(
            go.Scatterpolar(
                r=vals + [vals[0]],
                theta=closed_axes,
                fill="toself",
                fillcolor=fill_rgba,
                line={"color": color, "width": 2.4},
                name=f"{row['country']} ({row['noc_code']}){suffix}",
                text=hover_labels + [hover_labels[0]],
                hovertemplate="<b>%{fullData.name}</b><br>%{theta}: %{text}<extra></extra>",
            )
        )

    if not fig.data:
        return _empty_figure("Head-to-Head NOC Sports DNA", "Select valid countries to compare.")

    fig.update_layout(
        title="Head-to-Head Sports DNA Fingerprint (0–100 Normalized)",
        polar={
            "bgcolor": PALETTE["surface"],
            "radialaxis": {
                "visible": True,
                "range": [0, 108],
                "tickvals": [25, 50, 75, 100],
                "angle": 36,
                "tickangle": 36,
                "gridcolor": PALETTE["grid"],
                "tickfont": {"size": 10, "color": PALETTE["muted"]},
            },
            "angularaxis": {
                "gridcolor": PALETTE["grid"],
                "tickfont": {"size": 11, "color": PALETTE["navy"]},
            },
        },
    )
    return apply_editorial_layout(
        fig,
        height=430,
        legend_position="top",
        margin={"t": 92, "l": 56, "r": 56, "b": 40},
    )


def build_surprise_leaderboard_chart(
    mode: str = "Top Overperformers (+)",
    dna_df: pd.DataFrame | None = None,
) -> go.Figure:
    """Plot the top overperforming, underperforming, or highest-efficiency NOCs."""
    df = dna_df if dna_df is not None else build_noc_sports_dna_table()
    if df.empty:
        return _empty_figure("NOC Conformal Surprise Index")

    if mode == "Top Underperformers (-)":
        sub = df.sort_values(["oof_surprise", "oof_expected_medals"], ascending=[True, False]).head(12)
        x_col = "oof_surprise"
        bar_color = PALETTE["error"]
        title = "Top 12 OOF Underperformers (Actual − Model Expected)"
        x_title = "Net OOF Medal Residual"
        text_vals = [f"{v:+.2f}" for v in sub[x_col]]
    elif mode == "Highest Efficiency (Medals / 100 Athletes)":
        sub = (
            df[df["Total"] > 0]
            .sort_values(["medals_per_100_athletes", "Total"], ascending=[False, False])
            .head(12)
        )
        x_col = "medals_per_100_athletes"
        bar_color = PALETTE["gold"]
        title = "Top 12 Delegations by Medal Efficiency (Medals / 100 Athletes)"
        x_title = "Medals per 100 Athletes"
        text_vals = [f"{v:.1f} ({int(t)}/{int(a)})" for v, t, a in zip(sub[x_col], sub["Total"], sub["n_athletes"])]
    else:
        sub = df.sort_values(["oof_surprise", "Total"], ascending=[False, False]).head(12)
        x_col = "oof_surprise"
        bar_color = PALETTE["teal"]
        title = "Top 12 OOF Overperformers (Actual − Model Expected)"
        x_title = "Net OOF Medal Residual"
        text_vals = [f"{v:+.2f}" for v in sub[x_col]]

    if sub.empty:
        return _empty_figure(title)

    sub_rev = sub.iloc[::-1].copy()
    text_rev = list(reversed(text_vals))
    labels = [f"{r.country} ({r.noc_code})" for r in sub_rev.itertuples()]

    fig = go.Figure(
        go.Bar(
            x=sub_rev[x_col],
            y=labels,
            orientation="h",
            marker_color=bar_color,
            text=text_rev,
            textposition="outside",
            cliponaxis=False,
            customdata=np.column_stack(
                [
                    sub_rev["Total"],
                    sub_rev["oof_expected_medals"],
                    sub_rev["n_athletes"],
                    sub_rev["medals_per_100_athletes"],
                    sub_rev["surprising_sports"],
                ]
            ),
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Actual Medals: %{customdata[0]}<br>"
                "OOF Expected: %{customdata[1]:.2f}<br>"
                "Athletes: %{customdata[2]} (%{customdata[3]:.2f} medals/100)<br>"
                "Sports Outside 80% CI: %{customdata[4]}<extra></extra>"
            ),
        )
    )
    if x_col == "oof_surprise":
        fig.add_vline(x=0.0, line_width=1, line_color=PALETTE["subtle"])
    fig.update_layout(title=title, xaxis_title=x_title, yaxis_title="")

    x_vals = [float(v) for v in sub_rev[x_col]]
    span = max(max([0.0, *x_vals]) - min([0.0, *x_vals]), 5.0)
    min_x = min([0.0, *x_vals]) - (0.28 * span if min(x_vals) < 0 else 0.04 * span)
    max_x = max([0.0, *x_vals]) + (0.28 * span if max(x_vals) > 0 else 0.04 * span)
    fig.update_xaxes(range=[min_x, max_x])
    return apply_editorial_layout(
        fig,
        height=430,
        show_legend=False,
        margin={"t": 72, "l": 24, "r": 54, "b": 52},
    )


def render_head_to_head_card_html(
    noc_a: str,
    noc_b: str,
    dna_df: pd.DataFrame | None = None,
) -> str:
    """Render side-by-side HTML comparison cards for two selected NOCs."""
    df = dna_df if dna_df is not None else build_noc_sports_dna_table()
    if df.empty:
        return "<p>No NOC Sports DNA records available.</p>"

    cards: list[str] = []
    for role_label, code, accent in (
        ("Delegation A", noc_a, PALETTE["teal"]),
        ("Delegation B", noc_b, PALETTE["gold"]),
    ):
        match = df[df["noc_code"] == code]
        if match.empty:
            cards.append(
                f'<div style="flex:1;min-width:260px;padding:14px 16px;background:#FFFFFF;'
                f'border:1px solid #C4C6CF;border-radius:8px;">No data for {html.escape(str(code))}</div>'
            )
            continue
        r = match.iloc[0]
        header = render_country_with_flag_html(str(r["country"]), str(r["noc_code"]), str(r["iso3"]))
        surprise = float(r["oof_surprise"])
        surp_color = "#166534" if surprise >= 0 else "#BA1A1A"
        cards.append(
            f'<div style="flex:1;min-width:280px;padding:14px 16px;background:#FFFFFF;'
            f'border:1px solid #C4C6CF;border-top:4px solid {accent};border-radius:8px;">'
            f'<div style="font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:0.05em;'
            f'color:{accent};margin-bottom:4px;">{role_label} · {html.escape(str(r["continent"]))}</div>'
            f'<div style="font-size:16px;font-weight:700;color:#001432;margin-bottom:8px;">{header}</div>'
            f'<div style="display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px;font-size:12.5px;color:#1B1C1A;">'
            f'<div><span style="color:#44474E;">Athletes</span><br><strong>{int(r["n_athletes"]):,}</strong></div>'
            f'<div><span style="color:#44474E;">Sports</span><br><strong>{int(r["n_sports"])}</strong></div>'
            f'<div><span style="color:#44474E;">Female %</span><br><strong>{float(r["pct_female"]):.1%}</strong></div>'
            f'<div><span style="color:#44474E;">Actual Medals</span><br><strong>{int(r["Total"])}</strong> '
            f'<span style="color:#44474E;">({int(r["Gold Medal"])}G/{int(r["Silver Medal"])}S/{int(r["Bronze Medal"])}B)</span></div>'
            f'<div><span style="color:#44474E;">Medals / 100 Ath</span><br><strong>{float(r["medals_per_100_athletes"]):.2f}</strong></div>'
            f'<div><span style="color:#44474E;">OOF Surprise</span><br>'
            f'<strong style="color:{surp_color};">{surprise:+.2f}</strong> '
            f'<span style="color:#44474E;">(exp {float(r["oof_expected_medals"]):.1f})</span></div>'
            f'</div>'
            f'<div style="margin-top:8px;font-size:11.5px;color:#44474E;">'
            f'Sports outside 80% Mondrian conformal interval: <strong>{int(r["surprising_sports"])}</strong> of {int(r["n_sports"])}'
            f'</div></div>'
        )

    return f'<div style="display:flex;flex-wrap:wrap;gap:14px;margin:4px 0 8px 0;">{"".join(cards)}</div>'


def _format_dna_league_table(dna_df: pd.DataFrame) -> pd.DataFrame:
    """Format the 206-NOC Sports DNA & Conformal Surprise league table."""
    if dna_df.empty:
        return pd.DataFrame()
    return pd.DataFrame(
        {
            "NOC": [f"{r.country} ({r.noc_code})" for r in dna_df.itertuples()],
            "Continent": dna_df["continent"],
            "Athletes": dna_df["n_athletes"],
            "Sports": dna_df["n_sports"],
            "Female %": [f"{v:.1%}" for v in dna_df["pct_female"]],
            "Gold": dna_df["Gold Medal"],
            "Total Medals": dna_df["Total"],
            "Medals / 100 Ath": dna_df["medals_per_100_athletes"],
            "OOF Expected": dna_df["oof_expected_medals"],
            "OOF Surprise (+/-)": [f"{v:+.2f}" for v in dna_df["oof_surprise"]],
            "Sports Outside 80% CI": dna_df["surprising_sports"],
        }
    )


def _update_sports_dna_views(
    noc_a: str,
    noc_b: str,
    surprise_mode: str,
) -> tuple[str, go.Figure, go.Figure, pd.DataFrame]:
    """Refresh Head-to-Head Sports DNA card, radar, surprise leaderboard, and table."""
    dna_df = build_noc_sports_dna_table()
    return (
        render_head_to_head_card_html(noc_a, noc_b, dna_df=dna_df),
        build_head_to_head_radar(noc_a, noc_b, dna_df=dna_df),
        build_surprise_leaderboard_chart(mode=surprise_mode, dna_df=dna_df),
        _format_dna_league_table(dna_df),
    )


@lru_cache(maxsize=6)
def get_cached_noc_clusters(n_clusters: int = DEFAULT_N_CLUSTERS) -> NocClusteringResult:
    """Compute and cache KMeans + 2D PCA strategy clusters across all 206 NOCs."""
    dna_df = build_noc_sports_dna_table()
    return fit_noc_strategy_clusters(dna_df, n_clusters=int(n_clusters))


def render_cluster_summary_html(
    cluster_res: NocClusteringResult,
    noc_a: str,
    noc_b: str,
) -> str:
    """Render concise HTML telemetry banner summarizing KMeans + PCA fit and A/B assignments."""
    if cluster_res.noc_table.empty:
        return "<p>No NOC clustering records available.</p>"

    pc1, pc2 = cluster_res.pca_variance_ratio
    total_var = (pc1 + pc2) * 100.0
    noc_tbl = cluster_res.noc_table

    badges: list[str] = []
    for role, code, border_color in (
        ("Delegation A", noc_a, PALETTE["teal"]),
        ("Delegation B", noc_b, PALETTE["gold"]),
    ):
        row = noc_tbl[noc_tbl["noc_code"] == code]
        if row.empty:
            continue
        r = row.iloc[0]
        header = render_country_with_flag_html(str(r["country"]), str(r["noc_code"]), str(r["iso3"]))
        arch = html.escape(str(r["cluster_label"]))
        badges.append(
            f'<div style="flex:1;min-width:250px;padding:10px 14px;background:#FFFFFF;'
            f'border:1px solid #C4C6CF;border-left:4px solid {border_color};border-radius:8px;">'
            f'<div style="font-size:11px;font-weight:700;text-transform:uppercase;color:{border_color};">{role}</div>'
            f'<div style="font-size:14.5px;font-weight:700;color:#001432;margin:2px 0;">{header}</div>'
            f'<div style="font-size:12.5px;color:#44474E;">Archetype: <strong style="color:#001432;">{arch}</strong> '
            f'({int(r["n_athletes"]):,} athletes · {int(r["n_sports"])} sports · {int(r["Total"])} medals)</div>'
            f"</div>"
        )

    return (
        '<div style="display:flex;flex-direction:column;gap:10px;margin:4px 0 8px 0;">'
        '<div style="padding:10px 14px;background:#F5F3F0;border:1px solid #E1E2EB;border-radius:8px;'
        'font-size:13px;color:#1B1C1A;">'
        f'<strong>Standardized KMeans (k={cluster_res.selected_k})</strong> across '
        f'<strong>{len(noc_tbl)}</strong> NOCs using strictly pre-Games delegation structure '
        f'(<code>log_n_athletes</code>, <code>n_sports</code>, <code>log_athletes_per_sport</code>, '
        f'<code>gender_balance</code>) · Silhouette Score: <strong>{cluster_res.selected_silhouette:.4f}</strong> '
        f'(peak at k={cluster_res.optimal_k}: {cluster_res.silhouette_by_k.get(cluster_res.optimal_k, 0.0):.4f}) · '
        f'2D PCA Variance Retained: <strong>{total_var:.1f}%</strong> '
        f'(PC1 {pc1 * 100.0:.1f}% + PC2 {pc2 * 100.0:.1f}%).'
        "</div>"
        f'<div style="display:flex;flex-wrap:wrap;gap:12px;">{"".join(badges)}</div>'
        "</div>"
    )


def build_noc_cluster_pca_chart(
    cluster_res: NocClusteringResult,
    noc_a: str = "FRA",
    noc_b: str = "KEN",
) -> go.Figure:
    """Plot 2D PCA projection of KMeans NOC strategy clusters with A/B callouts."""
    df = cluster_res.noc_table
    if df.empty:
        return _empty_figure("Unsupervised NOC Strategy Clusters (2D PCA)")

    pc1, pc2 = cluster_res.pca_variance_ratio
    fig = go.Figure()

    for label, color in cluster_res.cluster_colors.items():
        sub = df[df["cluster_label"] == label]
        if sub.empty:
            continue
        marker_sizes = np.clip(7.0 + 3.2 * np.log1p(sub["Total"].to_numpy(dtype=float)), 7.0, 22.0)
        fig.add_trace(
            go.Scatter(
                x=sub["pca_1"],
                y=sub["pca_2"],
                mode="markers",
                name=f"{label} ({len(sub)})",
                marker={
                    "color": color,
                    "size": marker_sizes,
                    "opacity": 0.84,
                    "line": {"width": 1.0, "color": "#FFFFFF"},
                },
                customdata=np.column_stack(
                    [
                        sub["country"],
                        sub["noc_code"],
                        sub["continent"],
                        sub["n_athletes"],
                        sub["n_sports"],
                        sub["Total"],
                        sub["oof_surprise"],
                    ]
                ),
                hovertemplate=(
                    "<b>%{customdata[0]} (%{customdata[1]})</b> · %{customdata[2]}<br>"
                    f"Cluster: {label}<br>"
                    "Athletes: %{customdata[3]:,} · Sports: %{customdata[4]}<br>"
                    "Actual Medals: %{customdata[5]} · OOF Surprise: %{customdata[6]:+.2f}<extra></extra>"
                ),
            )
        )

    for role, code, sym, ring_color in (
        ("A", noc_a, "diamond", PALETTE["teal"]),
        ("B", noc_b, "star", PALETTE["gold"]),
    ):
        match = df[df["noc_code"] == code]
        if match.empty:
            continue
        r = match.iloc[0]
        fig.add_trace(
            go.Scatter(
                x=[float(r["pca_1"])],
                y=[float(r["pca_2"])],
                mode="markers+text",
                name=f"{role}: {r['noc_code']}",
                text=[f"{r['noc_code']} ({role})"],
                textposition="top center",
                textfont={"size": 11, "color": PALETTE["navy"], "family": "Commissioner, sans-serif"},
                marker={
                    "symbol": sym,
                    "size": 15,
                    "color": "#FFFFFF",
                    "line": {"width": 2.6, "color": ring_color},
                },
                hoverinfo="skip",
                showlegend=False,
            )
        )

    fig.update_layout(
        title=(
            f"Unsupervised KMeans (k={cluster_res.selected_k}) in 2D PCA Space "
            f"({(pc1 + pc2) * 100.0:.1f}% Variance Explained)"
        ),
        xaxis_title=f"PC1 — Delegation Scale & Sport Breadth ({pc1 * 100.0:.1f}%)",
        yaxis_title=f"PC2 — Gender Balance & Density ({pc2 * 100.0:.1f}%)",
    )
    return apply_editorial_layout(
        fig,
        height=440,
        legend_position="top",
        margin={"t": 96, "l": 56, "r": 24, "b": 56},
    )


def build_cluster_silhouette_chart(cluster_res: NocClusteringResult) -> go.Figure:
    """Plot Silhouette Score across candidate k values highlighting selected k."""
    if not cluster_res.silhouette_by_k:
        return _empty_figure("Silhouette Validation Across k")

    ks = sorted(cluster_res.silhouette_by_k.keys())
    scores = [cluster_res.silhouette_by_k[k] for k in ks]
    colors = [
        PALETTE["teal"] if k == cluster_res.selected_k else "#94A3B8"
        for k in ks
    ]
    labels = [f"{s:.3f}" for s in scores]

    fig = go.Figure(
        go.Bar(
            x=[f"k = {k}" for k in ks],
            y=scores,
            marker_color=colors,
            text=labels,
            textposition="outside",
            cliponaxis=False,
            hovertemplate="<b>%{x}</b><br>Silhouette Score: %{y:.4f}<extra></extra>",
        )
    )
    fig.update_layout(
        title="Cluster Separation Quality (Silhouette Score by k)",
        xaxis_title="Number of Clusters (k)",
        yaxis_title="Silhouette Score",
        yaxis_range=[0.0, max(scores) * 1.24],
    )
    return apply_editorial_layout(
        fig,
        height=440,
        show_legend=False,
        margin={"t": 72, "l": 56, "r": 24, "b": 56},
    )


def _update_cluster_views(
    noc_a: str,
    noc_b: str,
    n_clusters: int | str,
) -> tuple[str, go.Figure, go.Figure, pd.DataFrame]:
    """Refresh KMeans cluster summary, 2D PCA plot, silhouette plot, and archetype table."""
    k_val = int(n_clusters) if n_clusters is not None else DEFAULT_N_CLUSTERS
    cluster_res = get_cached_noc_clusters(k_val)
    return (
        render_cluster_summary_html(cluster_res, noc_a=noc_a, noc_b=noc_b),
        build_noc_cluster_pca_chart(cluster_res, noc_a=noc_a, noc_b=noc_b),
        build_cluster_silhouette_chart(cluster_res),
        cluster_res.summary_table,
    )


def _compute_views(
    filters: GlobalFilters,
    metric_label: str,
    selected_continent: str,
) -> tuple[str, go.Figure, go.Figure, go.Figure, go.Figure, go.Figure, pd.DataFrame]:
    """Compute all Global Analysis outputs cleanly from cached loaders."""
    medals_df = filter_medals(load_medals(), filters)
    noc_ref_df = load_noc_reference(represented_only=True)

    country_table = prepare_country_medal_table(medals_df, noc_ref_df, filters)
    if selected_continent and selected_continent != "All":
        country_view = country_table[country_table["continent"] == selected_continent].copy()
        allowed_nocs = set(country_view["noc_code"])
        medals_view = medals_df[medals_df["country_code"].isin(allowed_nocs)].copy()
    else:
        country_view = country_table
        medals_view = medals_df

    continent_summary = prepare_continent_summary(country_table)
    hierarchy_df = prepare_hierarchy_data(medals_view, noc_ref_df)

    summary_md = _render_methodology_summary(
        country_view, medals_view, filters, selected_continent=selected_continent
    )
    choropleth_fig = _build_choropleth(country_view, metric_label=metric_label)
    continent_fig = _build_continent_chart(continent_summary)
    country_grouped_fig = _build_country_grouped_chart(country_view, top_n=12)
    hierarchy_fig = _build_hierarchy_chart(hierarchy_df)
    sport_gender_fig = _build_sport_gender_chart(medals_view)

    table_df = country_view[
        [
            "noc_code",
            "country",
            "iso3",
            "continent",
            "Gold Medal",
            "Silver Medal",
            "Bronze Medal",
            "Total",
        ]
    ].head(30).copy()
    table_df["country"] = [
        render_country_with_flag_html(str(row.country), str(row.noc_code), str(row.iso3))
        for row in table_df.itertuples()
    ]
    table_display = (
        table_df[
            [
                "country",
                "continent",
                "Gold Medal",
                "Silver Medal",
                "Bronze Medal",
                "Total",
            ]
        ]
        .rename(
            columns={
                "country": "Country",
                "continent": "Continent",
                "Gold Medal": "Gold",
                "Silver Medal": "Silver",
                "Bronze Medal": "Bronze",
            }
        )
    )
    return (
        summary_md,
        choropleth_fig,
        continent_fig,
        country_grouped_fig,
        hierarchy_fig,
        sport_gender_fig,
        table_display,
    )


def update(
    filters: GlobalFilters,
    metric_label: str = "Total Medals",
    selected_continent: str = "All",
) -> tuple[Any, ...]:
    """Pure update entry point (also used directly in automated tests)."""
    return _compute_views(
        filters=filters,
        metric_label=metric_label,
        selected_continent=selected_continent,
    )


def _on_controls_or_global_change(
    metric_label: str,
    selected_continent: str,
    nocs: list[str] | None,
    sports: list[str] | None,
    medal_types: list[str] | None,
) -> tuple[Any, ...]:
    """Unified callback keeping local and global controls synchronized."""
    filters = normalize_filters(nocs, sports, medal_types)
    return _compute_views(
        filters=filters,
        metric_label=metric_label,
        selected_continent=selected_continent,
    )


def build(
    filter_inputs: list[Any] | None = None,
    demo: gr.Blocks | None = None,
) -> tuple[list[Any], Callable[[GlobalFilters], tuple[Any, ...]]]:
    """Build the Global Analysis tab and wire synchronized local + global controls."""
    noc_ref = load_noc_reference(represented_only=True)
    continent_choices = ["All"] + sorted(noc_ref["continent"].unique().tolist())

    summary_md = gr.Markdown()

    with gr.Row():
        metric_radio = gr.Radio(
            choices=list(CHOROPLETH_METRICS.keys()),
            value="Total Medals",
            label="Map Metric",
        )
        continent_dropdown = gr.Dropdown(
            choices=continent_choices,
            value="All",
            label="Focus Continent",
        )

    choropleth_plot = gr.Plot(label="World Medal Map", show_label=False)
    with gr.Row():
        continent_plot = gr.Plot(label="Continental Comparison", show_label=False)
        country_grouped_plot = gr.Plot(label="Top 12 Countries (Side-by-Side)", show_label=False)

    with gr.Row():
        hierarchy_plot = gr.Plot(label="Continent → Country → Sport", show_label=False)
        sport_gender_plot = gr.Plot(label="Sport & Gender Distribution", show_label=False)

    with gr.Accordion("Country Medal Standings Table (Top 30 in Active View)", open=False):
        country_table_out = gr.Dataframe(
            interactive=False,
            wrap=True,
            datatype=["html", "str", "number", "number", "number", "number"],
        )

    dna_df = build_noc_sports_dna_table()
    dna_choices = [
        (f"{r.country} ({r.noc_code})", str(r.noc_code))
        for r in dna_df.sort_values("country").itertuples()
        if str(r.noc_code) != "ISR"
    ]
    default_a = "FRA" if any(c == "FRA" for _, c in dna_choices) else (dna_choices[0][1] if dna_choices else "")
    default_b = "KEN" if any(c == "KEN" for _, c in dna_choices) else (dna_choices[min(1, len(dna_choices) - 1)][1] if dna_choices else "")

    gr.Markdown(
        "### Head-to-Head NOC \"Sports DNA\" & Conformal Surprise Index\n"
        "*Compare any two delegations across 5 structural dimensions—Scale, Sport Breadth, Gender Balance, "
        "Efficiency (medals per 100 athletes), and out-of-fold **Model Surprise** (`actual − OOF expected`) "
        "from our leak-free count regressor (`Surprise Score 50 = matches model expectation`).*"
    )
    with gr.Row():
        noc_a_dropdown = gr.Dropdown(
            choices=dna_choices,
            value=default_a,
            label="Delegation A",
            elem_classes=["country-flag-dropdown"],
        )
        noc_b_dropdown = gr.Dropdown(
            choices=dna_choices,
            value=default_b,
            label="Delegation B",
            elem_classes=["country-flag-dropdown"],
        )
        surprise_mode_radio = gr.Radio(
            choices=SURPRISE_MODES,
            value=SURPRISE_MODES[0],
            label="Surprise Leaderboard Lens",
        )

    h2h_card_out = gr.HTML(value=render_head_to_head_card_html(default_a, default_b, dna_df=dna_df))
    with gr.Row():
        dna_radar_plot = gr.Plot(
            value=build_head_to_head_radar(default_a, default_b, dna_df=dna_df),
            label="Head-to-Head Sports DNA Radar",
            show_label=False,
        )
        surprise_bar_plot = gr.Plot(
            value=build_surprise_leaderboard_chart(SURPRISE_MODES[0], dna_df=dna_df),
            label="Conformal Surprise Leaderboard",
            show_label=False,
        )
    with gr.Accordion("Full 206-NOC Sports DNA & Conformal Surprise League Table", open=False):
        dna_table_out = gr.Dataframe(
            value=_format_dna_league_table(dna_df),
            interactive=False,
            wrap=False,
            column_widths=[
                "190px",
                "115px",
                "75px",
                "65px",
                "80px",
                "60px",
                "95px",
                "120px",
                "105px",
                "120px",
                "145px",
            ],
        )

    dna_inputs = [noc_a_dropdown, noc_b_dropdown, surprise_mode_radio]
    dna_outputs = [h2h_card_out, dna_radar_plot, surprise_bar_plot, dna_table_out]
    for dna_ctrl in dna_inputs:
        dna_ctrl.change(fn=_update_sports_dna_views, inputs=dna_inputs, outputs=dna_outputs)
    if demo is not None:
        demo.load(fn=_update_sports_dna_views, inputs=dna_inputs, outputs=dna_outputs)

    init_clusters = get_cached_noc_clusters(DEFAULT_N_CLUSTERS)
    gr.Markdown(
        "### Unsupervised NOC Delegation Strategy Clusters (KMeans + 2D PCA)\n"
        "*Groups all 206 delegations strictly by pre-Games roster structure (`log_n_athletes`, `n_sports`, "
        "`log_athletes_per_sport`, `gender_balance`), then profiles each tier post-hoc against medal conversion. "
        "Your selected **Delegation A** and **Delegation B** above are highlighted directly inside the PCA map.*"
    )
    cluster_k_radio = gr.Radio(
        choices=[3, 4, 5],
        value=DEFAULT_N_CLUSTERS,
        label="Number of Strategy Archetypes (k)",
    )
    cluster_summary_html = gr.HTML(
        value=render_cluster_summary_html(init_clusters, noc_a=default_a, noc_b=default_b)
    )
    with gr.Row():
        cluster_pca_plot = gr.Plot(
            value=build_noc_cluster_pca_chart(init_clusters, noc_a=default_a, noc_b=default_b),
            label="NOC Strategy Clusters (2D PCA)",
            show_label=False,
        )
        cluster_sil_plot = gr.Plot(
            value=build_cluster_silhouette_chart(init_clusters),
            label="Cluster Silhouette Quality",
            show_label=False,
        )
    cluster_summary_table = gr.Dataframe(
        value=init_clusters.summary_table,
        interactive=False,
        wrap=True,
        label="Strategy Archetype Profiles (Pre-Games Clusters → Post-Hoc Outcomes)",
    )

    cluster_inputs = [noc_a_dropdown, noc_b_dropdown, cluster_k_radio]
    cluster_outputs = [
        cluster_summary_html,
        cluster_pca_plot,
        cluster_sil_plot,
        cluster_summary_table,
    ]
    for c_ctrl in cluster_inputs:
        c_ctrl.change(fn=_update_cluster_views, inputs=cluster_inputs, outputs=cluster_outputs)
    if demo is not None:
        demo.load(fn=_update_cluster_views, inputs=cluster_inputs, outputs=cluster_outputs)

    local_controls = [metric_radio, continent_dropdown]
    local_outputs = [
        summary_md,
        choropleth_plot,
        continent_plot,
        country_grouped_plot,
        hierarchy_plot,
        sport_gender_plot,
        country_table_out,
    ]

    if filter_inputs is not None:
        all_inputs = local_controls + list(filter_inputs)
        for ctrl in all_inputs:
            ctrl.change(
                fn=_on_controls_or_global_change,
                inputs=all_inputs,
                outputs=local_outputs,
            )
        if demo is not None:
            demo.load(
                fn=_on_controls_or_global_change,
                inputs=all_inputs,
                outputs=local_outputs,
            )
    else:
        for ctrl in local_controls:
            ctrl.change(
                fn=lambda m, c: _compute_views(GlobalFilters(), m, c),
                inputs=local_controls,
                outputs=local_outputs,
            )

    return local_outputs, update
