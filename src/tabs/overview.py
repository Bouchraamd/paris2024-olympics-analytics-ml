"""Overview tab: 5 KPIs, medal distribution donut chart, and Top 10 NOCs bar chart."""

from __future__ import annotations

from typing import Any, Callable

import gradio as gr
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.data_loader import load_athletes, load_events, load_medals
from src.filters import GlobalFilters, filter_athletes, filter_events, filter_medals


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


def _count_sports(
    athletes_df: pd.DataFrame,
    events_df: pd.DataFrame,
    filters: GlobalFilters,
) -> int:
    """Count active competition sports consistent with the active filters."""
    if not filters.nocs:
        return int(events_df["sport"].nunique()) if not events_df.empty else 0

    if athletes_df.empty:
        return 0
    if "disciplines_list" in athletes_df.columns:
        sports = {
            sport
            for items in athletes_df["disciplines_list"]
            for sport in items
        }
        if filters.sports:
            sports &= set(filters.sports)
        return len(sports)
    return int(athletes_df["primary_sport"].nunique())


def _render_kpis_html(
    medals_df: pd.DataFrame,
    athletes_df: pd.DataFrame,
    events_df: pd.DataFrame,
    filters: GlobalFilters,
) -> str:
    """Render 5 responsive KPI cards aligned with proposed definitions in docs/decisions.md."""
    total_medals = len(medals_df)
    gold_count = int((medals_df["medal_type"] == "Gold Medal").sum()) if total_medals else 0
    silver_count = int((medals_df["medal_type"] == "Silver Medal").sum()) if total_medals else 0
    bronze_count = int((medals_df["medal_type"] == "Bronze Medal").sum()) if total_medals else 0

    athletes_count = len(athletes_df)
    nocs_count = int(athletes_df["country_code"].nunique()) if not athletes_df.empty else 0
    sports_count = _count_sports(athletes_df, events_df, filters)
    events_count = len(events_df)

    cards = [
        ("Total Athletes", f"{athletes_count:,}", "Actual athletes (excl. alternates; proposed)"),
        ("Countries", f"{nocs_count:,}", "Represented NOCs (proposed)"),
        ("Sports", f"{sports_count:,}", "Competition sports"),
        ("Events", f"{events_count:,}", "Event catalogue entries"),
        ("Medals", f"{total_medals:,}", f"G {gold_count} · S {silver_count} · B {bronze_count} (medals.csv)"),
    ]
    items_html = "".join(
        f"""
        <div style="flex:1;min-width:165px;padding:14px 16px;border-radius:10px;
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
    fig.update_layout(
        template="plotly_white",
        height=390,
        legend={
            "orientation": "h",
            "yanchor": "top",
            "y": -0.10,
            "xanchor": "center",
            "x": 0.5,
            "title_text": "",
        },
        margin={"t": 50, "l": 15, "r": 15, "b": 50},
    )
    return fig


def get_top_nocs_standings(
    medals_df: pd.DataFrame,
    top_n: int = 10,
) -> pd.DataFrame:
    """Compute Olympic medal standings sorted by Gold, then Silver, then Bronze."""
    if medals_df.empty:
        return pd.DataFrame(
            columns=["country_code", "country", "Gold Medal", "Silver Medal", "Bronze Medal", "Total"]
        )

    pivot = (
        medals_df.pivot_table(
            index=["country_code", "country"],
            columns="medal_type",
            aggfunc="size",
            fill_value=0,
        )
        .reset_index()
    )
    for col in ("Gold Medal", "Silver Medal", "Bronze Medal"):
        if col not in pivot.columns:
            pivot[col] = 0

    pivot["Total"] = pivot["Gold Medal"] + pivot["Silver Medal"] + pivot["Bronze Medal"]
    standings = pivot.sort_values(
        by=["Gold Medal", "Silver Medal", "Bronze Medal", "Total", "country"],
        ascending=[False, False, False, False, True],
    ).head(top_n)
    return standings.reset_index(drop=True)


def _build_top10_bar_chart(medals_df: pd.DataFrame) -> go.Figure:
    """Create a Top 10 NOCs stacked horizontal bar chart sorted Gold-first."""
    standings = get_top_nocs_standings(medals_df, top_n=10)
    if standings.empty:
        return _empty_figure("Top 10 Countries by Medal Standings")

    melted = standings.melt(
        id_vars=["country_code", "country", "Total"],
        value_vars=["Gold Medal", "Silver Medal", "Bronze Medal"],
        var_name="medal_type",
        value_name="count",
    )
    # Reverse order for horizontal bar chart so #1 rank appears at the top.
    display_order = standings["country"].tolist()[::-1]

    fig = px.bar(
        melted,
        x="count",
        y="country",
        color="medal_type",
        orientation="h",
        category_orders={
            "country": display_order,
            "medal_type": ["Gold Medal", "Silver Medal", "Bronze Medal"],
        },
        color_discrete_map=MEDAL_COLORS,
        hover_data=["country_code", "Total"],
        title="Top 10 Countries by Medal Standings (Gold-First)",
    )
    fig.update_layout(
        template="plotly_white",
        height=390,
        xaxis_title="Medals",
        yaxis_title="Country",
        legend={
            "orientation": "h",
            "yanchor": "top",
            "y": -0.18,
            "xanchor": "center",
            "x": 0.5,
            "title_text": "",
        },
        margin={"t": 50, "l": 20, "r": 20, "b": 65},
    )
    return fig


def update(filters: GlobalFilters) -> tuple[str, go.Figure, go.Figure]:
    """Compute updated Overview KPIs and charts for the given global filters."""
    medals_df = filter_medals(load_medals(), filters)
    athletes_df = filter_athletes(load_athletes(include_alternates=False), filters)
    events_df = filter_events(load_events(), filters)
    return (
        _render_kpis_html(medals_df, athletes_df, events_df, filters),
        _build_donut_chart(medals_df),
        _build_top10_bar_chart(medals_df),
    )


def build() -> tuple[list[Any], Callable[[GlobalFilters], tuple[Any, ...]]]:
    """Build the Overview tab components and return (outputs, update_fn)."""
    gr.Markdown(
        "### Paris 2024 Executive Summary\n"
        "*KPI definitions follow proposed rules in `docs/decisions.md` (1,044 event medals in `medals.csv` vs. 1,043 in `medals_total.csv` due to 1 INA Bronze record).*"
    )
    kpi_html = gr.HTML()
    with gr.Row():
        donut_plot = gr.Plot(label="Medal Share")
        top10_plot = gr.Plot(label="Top 10 Standings")
    return [kpi_html, donut_plot, top10_plot], update
