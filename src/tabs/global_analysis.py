"""Global Analysis tab: Country choropleth, grouped country bars, Continent comparison, hierarchy, and sport/gender views."""

from __future__ import annotations

from typing import Any, Callable

import gradio as gr
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.data_loader import load_medals, load_noc_reference
from src.filters import GlobalFilters, filter_medals, normalize_filters
from src.tabs.ui_theme import GENDER_COLORS, MEDAL_COLORS, PALETTE, apply_editorial_layout, empty_figure
from src.tabs.visual_assets import render_country_with_flag_html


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

    fig.update_geos(
        showframe=False,
        showcoastlines=True,
        projection_type="natural earth",
    )
    fig.update_layout(
        coloraxis_colorbar={
            "title": metric_label,
            "len": 0.76,
            "y": 0.44,
            "yanchor": "middle",
            "thickness": 14,
            "x": 1.01,
        }
    )
    return apply_editorial_layout(
        fig,
        height=440,
        show_legend=False,
        margin={"l": 10, "r": 80, "t": 58, "b": 10},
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
