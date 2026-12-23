"""Global Analysis tab: Country choropleth, grouped country bars, Continent comparison, hierarchy, and sport/gender views."""

from __future__ import annotations

from typing import Any, Callable

import gradio as gr
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.data_loader import load_medals, load_noc_reference
from src.filters import GlobalFilters, filter_medals, normalize_filters


MEDAL_COLORS = {
    "Gold Medal": "#D4AF37",
    "Silver Medal": "#A9B0B7",
    "Bronze Medal": "#B87333",
}

GENDER_COLORS = {
    "Male": "#2B6CB0",
    "Female": "#C53030",
    "X": "#6B46C1",
    "O": "#2F855A",
}

CHOROPLETH_METRICS: dict[str, str] = {
    "Total Medals": "Total",
    "Gold Medals": "Gold Medal",
    "Silver Medals": "Silver Medal",
    "Bronze Medals": "Bronze Medal",
}


def _empty_figure(title: str, message: str = "No data matches current filters.") -> go.Figure:
    """Return a clean empty Plotly figure with an explanatory annotation."""
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
        font={"size": 14},
    )
    fig.update_layout(
        title=title,
        xaxis={"visible": False},
        yaxis={"visible": False},
        template="plotly_white",
        height=420,
    )
    return fig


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
    """Build an interactive ISO-3 world choropleth for represented NOCs."""
    metric_col = CHOROPLETH_METRICS.get(metric_label, "Total")
    mapped = country_table[country_table["iso3"].astype(str).str.len() == 3].copy()
    if mapped.empty:
        return _empty_figure("Global Medal Map (ISO-3 Choropleth)")

    fig = px.choropleth(
        mapped,
        locations="iso3",
        locationmode="ISO-3",
        color=metric_col,
        hover_name="country",
        hover_data={
            "iso3": True,
            "noc_code": True,
            "continent": True,
            "Gold Medal": True,
            "Silver Medal": True,
            "Bronze Medal": True,
            "Total": True,
        },
        color_continuous_scale="YlGnBu",
        title=f"Global Distribution — {metric_label} (Event-Level Medals, Zero-Medal NOCs Included)",
    )
    fig.update_geos(showframe=False, showcoastlines=True, projection_type="natural earth")
    fig.update_layout(
        template="plotly_white",
        height=440,
        margin={"l": 10, "r": 50, "t": 55, "b": 10},
        coloraxis_colorbar_title=metric_label,
    )
    return fig


def _build_continent_chart(continent_df: pd.DataFrame) -> go.Figure:
    """Build grouped bar chart comparing medal totals by continent."""
    if continent_df.empty or int(continent_df["Total"].sum()) == 0:
        return _empty_figure("Medals by Continent")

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
        hover_data=["nocs_count", "medalling_nocs", "Total"],
        title="Continental Medal Comparison",
        labels={"continent": "Continent", "count": "Medals", "medal_type": "Medal"},
    )
    fig.update_layout(
        template="plotly_white",
        height=420,
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.01,
            "xanchor": "center",
            "x": 0.5,
            "title_text": "",
        },
        margin={"t": 75, "l": 20, "r": 20, "b": 60},
    )
    return fig


def _build_country_grouped_chart(country_table: pd.DataFrame, top_n: int = 12) -> go.Figure:
    """Build side-by-side grouped Gold/Silver/Bronze bar chart for Top N countries."""
    medalling = country_table[country_table["Total"] > 0].head(top_n)
    if medalling.empty:
        return _empty_figure("Top Countries Side-by-Side (Gold / Silver / Bronze)")

    melted = medalling.melt(
        id_vars=["noc_code", "country", "continent", "Total"],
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
        hover_data=["noc_code", "continent", "Total"],
        title=f"Top {len(medalling)} Countries (Gold / Silver / Bronze)",
        labels={"country": "Country", "count": "Event Medals", "medal_type": "Medal"},
    )
    fig.update_layout(
        template="plotly_white",
        height=420,
        xaxis_tickangle=-30,
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.01,
            "xanchor": "center",
            "x": 0.5,
            "title_text": "",
        },
        margin={"t": 75, "l": 20, "r": 20, "b": 70},
    )
    return fig


def _build_hierarchy_chart(hierarchy_df: pd.DataFrame) -> go.Figure:
    """Build interactive Continent -> Country -> Sport treemap."""
    if hierarchy_df.empty:
        return _empty_figure("Medal Hierarchy: Continent → Country → Sport")

    fig = px.treemap(
        hierarchy_df,
        path=["continent", "country", "sport"],
        values="medal_count",
        color="continent",
        title="Medal Hierarchy (Click to Drill Down)",
    )
    fig.update_traces(root_color="lightgrey")
    fig.update_layout(
        template="plotly_white",
        height=440,
        margin={"l": 10, "r": 15, "t": 50, "b": 10},
    )
    return fig


def _build_sport_gender_chart(medals_df: pd.DataFrame) -> go.Figure:
    """Build top-sports medal breakdown by normalized gender (Male, Female, X, O)."""
    if medals_df.empty:
        return _empty_figure("Top Sports by Event Medal Gender Category")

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
        title="Top 15 Sports by Medal Gender (X=Mixed, O=Open)",
        labels={"sport": "Sport", "medals": "Event Medals", "gender_normalized": "Gender"},
    )
    fig.update_layout(
        template="plotly_white",
        height=440,
        legend={
            "orientation": "h",
            "yanchor": "top",
            "y": -0.15,
            "xanchor": "center",
            "x": 0.5,
            "title_text": "",
        },
        margin={"t": 50, "l": 20, "r": 20, "b": 65},
    )
    return fig


def _render_methodology_summary(
    country_table: pd.DataFrame,
    medals_df: pd.DataFrame,
    filters: GlobalFilters,
    selected_continent: str = "All",
) -> str:
    """Summarize active scope, zero-medal countries, and unmapped ISO-3 delegations."""
    total_medals = len(medals_df)
    represented_nocs = len(country_table)
    zero_medal_nocs = int((country_table["Total"] == 0).sum()) if not country_table.empty else 0

    unmapped = country_table[country_table["iso3"].astype(str).str.len() != 3]
    if unmapped.empty:
        unmapped_text = "None in active filter"
    else:
        parts = [
            f"`{row['noc_code']}` ({row['country']}, {int(row['Total'])} medals, continent: {row['continent']})"
            for _, row in unmapped.iterrows()
        ]
        unmapped_text = "; ".join(parts)

    scope_parts = []
    if filters.nocs:
        scope_parts.append(f"NOCs={', '.join(filters.nocs)}")
    if filters.sports:
        scope_parts.append(f"Sports={', '.join(filters.sports)}")
    if filters.medal_types:
        scope_parts.append(f"Medals={', '.join(filters.medal_types)}")
    if selected_continent and selected_continent != "All":
        scope_parts.append(f"Continent={selected_continent}")
    scope_label = " | ".join(scope_parts) if scope_parts else "All 206 represented NOCs, 45 sports, 3 medal types"

    return (
        f"### Global & Continental Medal Analysis\n"
        f"- **Active scope:** {scope_label}\n"
        f"- **Aggregation methodology:** Event-level medals from `medals.csv` (`{total_medals:,}` matching records, "
        f"including `INA` Badminton Bronze; see `docs/decisions.md`), joined on IOC `country_code` via `data/reference/noc_country_continent.csv`.\n"
        f"- **Zero-medal countries:** `{zero_medal_nocs}` of `{represented_nocs}` represented NOCs in view have `0` matching medals and remain plotted at `0`.\n"
        f"- **Unmapped from ISO-3 choropleth:** {unmapped_text}."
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

    table_display = country_view[
        ["noc_code", "country", "continent", "iso3", "Gold Medal", "Silver Medal", "Bronze Medal", "Total"]
    ].head(30)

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
            label="Choropleth Metric",
        )
        continent_dropdown = gr.Dropdown(
            choices=continent_choices,
            value="All",
            label="Focus Continent (Local View)",
        )

    choropleth_plot = gr.Plot(label="World Medal Map")
    with gr.Row():
        continent_plot = gr.Plot(label="Continental Comparison")
        country_grouped_plot = gr.Plot(label="Top 12 Countries (Side-by-Side)")

    with gr.Row():
        hierarchy_plot = gr.Plot(label="Continent → Country → Sport")
        sport_gender_plot = gr.Plot(label="Sport & Gender Distribution")

    with gr.Accordion("Country Medal Standings Table (Top 30 in Active View)", open=False):
        country_table_out = gr.Dataframe(interactive=False, wrap=True)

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
