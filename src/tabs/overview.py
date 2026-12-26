"""Overview tab: 5 KPIs, medal distribution donut chart, and Top 10 NOCs bar chart."""

from __future__ import annotations

from typing import Any, Callable

import gradio as gr
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.data_loader import load_athletes, load_events, load_medals
from src.filters import GlobalFilters, filter_athletes, filter_events, filter_medals
from src.tabs.ui_theme import MEDAL_COLORS, PALETTE, apply_editorial_layout, empty_figure
from src.tabs.visual_assets import render_flag_svg


def _empty_figure(title: str, message: str = "No data matches current filters.") -> go.Figure:
    """Return a clean empty Plotly figure with an explanatory annotation."""
    return empty_figure(title, message, height=390)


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


def _build_what_to_notice(
    medals_df: pd.DataFrame,
    athletes_df: pd.DataFrame,
    events_df: pd.DataFrame,
) -> str:
    """Generate a concise data-driven insight from the active filters."""
    if medals_df.empty and athletes_df.empty:
        return "No athletes or event medals match the selected filters. Try clearing one or more filters."

    parts: list[str] = []

    if not medals_df.empty:
        standings = get_top_nocs_standings(medals_df, top_n=1)
        if not standings.empty:
            top = standings.iloc[0]
            top_flag = render_flag_svg(str(top["country_code"]))
            parts.append(
                f"{top_flag} <strong>{top['country']}</strong> ({top['country_code']}) leads the selected view with "
                f"<span class='tabular-nums'>{int(top['Total']):,}</span> medals "
                f"(Gold {int(top['Gold Medal'])}, Silver {int(top['Silver Medal'])}, "
                f"Bronze {int(top['Bronze Medal'])})."
            )
    else:
        parts.append("No medals match the selected filters.")

    if not athletes_df.empty:
        nocs_n = int(athletes_df["country_code"].nunique())
        parts.append(
            f"The selected view includes "
            f"<span class='tabular-nums'>{len(athletes_df):,}</span> athletes across "
            f"<span class='tabular-nums'>{nocs_n:,}</span> delegations and "
            f"<span class='tabular-nums'>{len(events_df):,}</span> competition events."
        )

    return " ".join(parts)


def _render_kpis_html(
    medals_df: pd.DataFrame,
    athletes_df: pd.DataFrame,
    events_df: pd.DataFrame,
    filters: GlobalFilters,
) -> str:
    """Render five responsive KPI cards and a 'What to notice' insight banner."""
    total_medals = len(medals_df)
    gold_count = int((medals_df["medal_type"] == "Gold Medal").sum()) if total_medals else 0
    silver_count = int((medals_df["medal_type"] == "Silver Medal").sum()) if total_medals else 0
    bronze_count = int((medals_df["medal_type"] == "Bronze Medal").sum()) if total_medals else 0

    athletes_count = len(athletes_df)
    nocs_count = int(athletes_df["country_code"].nunique()) if not athletes_df.empty else 0
    sports_count = _count_sports(athletes_df, events_df, filters)
    events_count = len(events_df)

    cards = [
        ("Total Athletes", f"{athletes_count:,}", "Athletes who competed at Paris 2024"),
        ("Countries", f"{nocs_count:,}", "Represented delegations"),
        ("Sports", f"{sports_count:,}", "Sports represented at the Games"),
        ("Events", f"{events_count:,}", "Events across all competitions"),
        (
            "Medals",
            f"{total_medals:,}",
            f"Gold {gold_count} · Silver {silver_count} · Bronze {bronze_count}",
        ),
    ]

    items_html = "".join(
        f"""
        <div style="padding:14px 16px;border-radius:8px;
                    border:1px solid {PALETTE['border_subtle']};
                    border-top:2px solid {PALETTE['navy']};
                    background:{PALETTE['surface']};">
          <div style="font-size:11px;color:{PALETTE['muted']};
                      font-weight:600;text-transform:uppercase;
                      letter-spacing:0.05em;">{label}</div>
          <div class="tabular-nums"
               style="font-size:28px;font-weight:700;
                      color:{PALETTE['navy']};margin:6px 0 4px 0;
                      line-height:1.15;">{value}</div>
          <div style="font-size:12px;color:{PALETTE['muted']};
                      line-height:1.35;">{sub}</div>
        </div>
        """
        for label, value, sub in cards
    )

    notice_text = _build_what_to_notice(medals_df, athletes_df, events_df)

    notice_icon = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" width="15" height="15" '
        'fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" '
        'aria-hidden="true" style="display:inline-block;vertical-align:-2px;margin-right:5px;">'
        '<circle cx="12" cy="12" r="9"/><path d="M12 16v-4"/><path d="M12 8h.01"/></svg>'
    )
    notice_html = (
        f'<div style="margin-top:12px;padding:10px 14px;border-radius:6px;'
        f'background:{PALETTE["surface_low"]};'
        f'border:1px solid {PALETTE["border_subtle"]};'
        f'border-left:3px solid {PALETTE["teal"]};'
        f'font-size:13px;line-height:1.5;color:{PALETTE["text"]};">'
        f'<span style="font-weight:700;color:{PALETTE["teal"]};'
        f'margin-right:6px;">{notice_icon}What to notice:</span>'
        f"{notice_text}"
        "</div>"
    )

    return (
        f'<div style="display:grid;'
        f'grid-template-columns:repeat(auto-fit,minmax(180px,1fr));'
        f'gap:12px;">{items_html}</div>{notice_html}'
    )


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

    return apply_editorial_layout(
        fig,
        height=390,
        legend_position="bottom",
        margin={"t": 55, "l": 16, "r": 16, "b": 55},
    )


def get_top_nocs_standings(
    medals_df: pd.DataFrame,
    top_n: int = 10,
) -> pd.DataFrame:
    """Compute Olympic medal standings sorted by Gold, then Silver, then Bronze."""
    if medals_df.empty:
        return pd.DataFrame(
            columns=[
                "country_code",
                "country",
                "Gold Medal",
                "Silver Medal",
                "Bronze Medal",
                "Total",
            ]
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

    pivot["Total"] = (
        pivot["Gold Medal"] + pivot["Silver Medal"] + pivot["Bronze Medal"]
    )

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

    # Reverse order so the highest-ranked country appears at the top.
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
        title="Top 10 Countries (Gold-First)",
    )

    fig.update_layout(
        xaxis_title="Event Medals",
        yaxis_title="",
    )

    return apply_editorial_layout(
        fig,
        height=390,
        legend_position="top",
        margin={"t": 92, "l": 20, "r": 20, "b": 48},
    )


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
        "*Explore headline participation and medal totals for Paris 2024. "
        "Use the top filter bar to narrow by country, sport, or medal type — "
        "then open **Global Analysis** to compare continents, sports, and countries on the world map.*"
    )

    kpi_html = gr.HTML()

    with gr.Row():
        donut_plot = gr.Plot(label="Medal Share", show_label=False)
        top10_plot = gr.Plot(label="Top 10 Standings", show_label=False)

    return [kpi_html, donut_plot, top10_plot], update
