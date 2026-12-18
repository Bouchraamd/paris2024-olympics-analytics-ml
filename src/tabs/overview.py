"""Overview tab: KPIs, medal distribution donut chart, and Top 10 NOCs bar chart."""

from __future__ import annotations

from typing import Any, Callable

import gradio as gr
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.data_loader import load_athletes, load_medals
from src.filters import GlobalFilters, filter_athletes, filter_medals


MEDAL_COLORS = {
    "Gold Medal": "#D4AF37",
    "Silver Medal": "#A9B0B7",
    "Bronze Medal": "#B87333",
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
        height=380,
    )
    return fig


def _render_kpis_html(
    medals_df: pd.DataFrame,
    athletes_df: pd.DataFrame,
) -> str:
    """Render responsive HTML KPI cards from filtered DataFrames."""
    total_medals = len(medals_df)
    gold_count = int((medals_df["medal_type"] == "Gold Medal").sum()) if total_medals else 0
    silver_count = int((medals_df["medal_type"] == "Silver Medal").sum()) if total_medals else 0
    bronze_count = int((medals_df["medal_type"] == "Bronze Medal").sum()) if total_medals else 0
    athletes_count = len(athletes_df)
    nocs_count = int(athletes_df["country_code"].nunique()) if not athletes_df.empty else 0
    sports_count = int(medals_df["sport"].nunique()) if not medals_df.empty else 0

    cards = [
        ("Total Medals", f"{total_medals:,}", f"G {gold_count} · S {silver_count} · B {bronze_count}"),
        ("Athletes", f"{athletes_count:,}", "Filtered athlete entries"),
        ("Active NOCs", f"{nocs_count:,}", "Countries / delegations"),
        ("Medal Sports", f"{sports_count:,}", "Disciplines with medals"),
    ]
    items_html = "".join(
        f"""
        <div style="flex:1;min-width:180px;padding:14px 16px;border-radius:10px;
                    border:1px solid rgba(128,128,128,0.22);background:rgba(128,128,128,0.06);">
          <div style="font-size:12px;opacity:0.75;text-transform:uppercase;letter-spacing:0.04em;">{label}</div>
          <div style="font-size:26px;font-weight:700;margin:4px 0;">{value}</div>
          <div style="font-size:12px;opacity:0.75;">{sub}</div>
        </div>
        """
        for label, value, sub in cards
    )
    return f'<div style="display:flex;gap:12px;flex-wrap:wrap;">{items_html}</div>'


def _build_donut_chart(medals_df: pd.DataFrame) -> go.Figure:
    """Create a donut chart of medal counts by medal type."""
    if medals_df.empty:
        return _empty_figure("Medal Distribution by Type")

    counts = (
        medals_df["medal_type"]
        .value_counts()
        .rename_axis("medal_type")
        .reset_index(name="count")
    )
    fig = px.pie(
        counts,
        names="medal_type",
        values="count",
        hole=0.55,
        color="medal_type",
        color_discrete_map=MEDAL_COLORS,
        title="Medal Distribution by Type",
    )
    fig.update_traces(textposition="inside", textinfo="percent+value")
    fig.update_layout(template="plotly_white", height=380, legend_title_text="Medal")
    return fig


def _build_top10_bar_chart(medals_df: pd.DataFrame) -> go.Figure:
    """Create a Top 10 NOCs stacked horizontal bar chart."""
    if medals_df.empty:
        return _empty_figure("Top 10 NOCs by Medals")

    top_codes = (
        medals_df.groupby("country_code")
        .size()
        .sort_values(ascending=False)
        .head(10)
        .index.tolist()
    )
    subset = medals_df[medals_df["country_code"].isin(top_codes)]
    grouped = (
        subset.groupby(["country_code", "country", "medal_type"])
        .size()
        .reset_index(name="count")
    )
    order = (
        grouped.groupby("country_code")["count"]
        .sum()
        .sort_values(ascending=True)
        .index.tolist()
    )
    fig = px.bar(
        grouped,
        x="count",
        y="country_code",
        color="medal_type",
        orientation="h",
        category_orders={
            "country_code": order,
            "medal_type": ["Gold Medal", "Silver Medal", "Bronze Medal"],
        },
        color_discrete_map=MEDAL_COLORS,
        hover_data=["country"],
        title="Top 10 NOCs by Medal Count",
    )
    fig.update_layout(
        template="plotly_white",
        height=380,
        xaxis_title="Medals",
        yaxis_title="NOC",
        legend_title_text="Medal",
    )
    return fig


def update(filters: GlobalFilters) -> tuple[str, go.Figure, go.Figure]:
    """Compute updated Overview KPIs and charts for the given global filters."""
    medals_df = filter_medals(load_medals(), filters)
    athletes_df = filter_athletes(load_athletes(), filters)
    return (
        _render_kpis_html(medals_df, athletes_df),
        _build_donut_chart(medals_df),
        _build_top10_bar_chart(medals_df),
    )


def build() -> tuple[list[Any], Callable[[GlobalFilters], tuple[Any, ...]]]:
    """Build the Overview tab components and return (outputs, update_fn)."""
    gr.Markdown("### Paris 2024 Executive Summary")
    kpi_html = gr.HTML()
    with gr.Row():
        donut_plot = gr.Plot(label="Medal Share")
        top10_plot = gr.Plot(label="Top 10 NOCs")
    return [kpi_html, donut_plot, top10_plot], update
