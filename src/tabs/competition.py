"""Competition tab: activity & medal timelines, session statuses, Gantt, prelim schedules, and Paris venue map."""

from __future__ import annotations

from typing import Any, Callable

import gradio as gr
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.data_loader import (
    load_medals,
    load_preliminary_schedules,
    load_schedules,
    load_venues_with_coordinates,
)
from src.filters import GlobalFilters, filter_medals, filter_schedules, normalize_filters


MEDAL_COLORS = {
    "Gold Medal": "#D4AF37",
    "Silver Medal": "#A9B0B7",
    "Bronze Medal": "#B87333",
}

STATUS_COLORS = {
    "FINISHED": "#2B6CB0",
    "CANCELLED": "#C53030",
    "SCHEDULED": "#D69E2E",
}

MAP_VIEWPORTS: dict[str, tuple[dict[str, float], float]] = {
    "Paris Region": ({"lat": 48.86, "lon": 2.28}, 10.3),
    "All France": ({"lat": 46.80, "lon": 2.50}, 5.0),
    "All Venues (incl. Tahiti)": ({"lat": 20.00, "lon": -40.00}, 1.3),
}

MAX_GANTT_ROWS = 60


def _empty_figure(title: str, message: str = "No schedule or medal records match current filters.") -> go.Figure:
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
        height=390,
    )
    return fig


def filter_competition_schedules(
    filters: GlobalFilters,
    date_start: str | None = None,
    date_end: str | None = None,
    include_cancelled: bool = True,
    include_ceremonies: bool = True,
    venue_choice: str = "All",
) -> pd.DataFrame:
    """Load deduplicated schedules and apply global sport + local timeline filters."""
    df = filter_schedules(
        load_schedules(
            deduplicate=True,
            include_cancelled=include_cancelled,
            include_ceremonies=include_ceremonies,
        ),
        filters,
    )
    if date_start:
        df = df[df["day"] >= date_start]
    if date_end:
        df = df[df["day"] <= date_end]
    if venue_choice and venue_choice != "All":
        df = df[df["venue_canonical"] == venue_choice]
    return df.sort_values(["start_date_dt", "sport", "event"], kind="stable").reset_index(drop=True)


def prepare_venue_summary(
    sched_df: pd.DataFrame,
    venues_coords_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aggregate session counts per canonical venue and split mapped vs unmapped venues.

    Never invents coordinates; venues without verified coordinates are returned
    in ``unmapped_df`` for explicit fallback display.
    """
    empty_cols = [
        "venue",
        "sessions",
        "finished",
        "cancelled",
        "disciplines",
        "latitude",
        "longitude",
        "cluster_zone",
        "city",
        "has_coordinates",
    ]
    if sched_df.empty:
        return pd.DataFrame(columns=empty_cols), pd.DataFrame(columns=empty_cols)

    valid_sched = sched_df.dropna(subset=["venue_canonical"]).copy()
    if valid_sched.empty:
        return pd.DataFrame(columns=empty_cols), pd.DataFrame(columns=empty_cols)

    agg = (
        valid_sched.assign(
            is_finished=(valid_sched["status"] == "FINISHED").astype(int),
            is_cancelled_int=valid_sched["is_cancelled"].astype(int),
        )
        .groupby("venue_canonical", as_index=False)
        .agg(
            sessions=("status", "size"),
            finished=("is_finished", "sum"),
            cancelled=("is_cancelled_int", "sum"),
            disciplines=("sport", lambda s: ", ".join(sorted(set(s))[:4])),
        )
        .rename(columns={"venue_canonical": "venue"})
    )

    merged = agg.merge(
        venues_coords_df[
            ["venue", "latitude", "longitude", "cluster_zone", "city", "has_coordinates"]
        ],
        on="venue",
        how="left",
    )
    merged["has_coordinates"] = (
        merged["has_coordinates"].astype("boolean").fillna(False).astype(bool)
    )

    mapped_df = merged[merged["has_coordinates"]].sort_values("sessions", ascending=False).reset_index(drop=True)
    unmapped_df = merged[~merged["has_coordinates"]].sort_values("sessions", ascending=False).reset_index(drop=True)
    return mapped_df, unmapped_df


def _build_activity_timeline(sched_df: pd.DataFrame) -> go.Figure:
    """Build daily competition sessions stacked by session status."""
    if sched_df.empty:
        return _empty_figure("Daily Competition Activity by Status")

    daily = (
        sched_df.groupby(["day", "status"], as_index=False)
        .size()
        .rename(columns={"size": "sessions"})
        .sort_values("day")
    )
    fig = px.bar(
        daily,
        x="day",
        y="sessions",
        color="status",
        color_discrete_map=STATUS_COLORS,
        title="Daily Sessions by Status (Deduplicated)",
        labels={"day": "Date", "sessions": "Sessions", "status": "Status"},
    )
    fig.update_layout(
        template="plotly_white",
        height=390,
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.01,
            "xanchor": "center",
            "x": 0.5,
            "title_text": "",
        },
        margin={"t": 75, "l": 20, "r": 20, "b": 55},
    )
    return fig


def _build_medals_timeline(
    filters: GlobalFilters,
    date_start: str | None,
    date_end: str | None,
) -> go.Figure:
    """Build daily event medals awarded stacked by medal type."""
    medals_df = filter_medals(load_medals(), filters)
    if date_start:
        medals_df = medals_df[medals_df["medal_date"] >= date_start]
    if date_end:
        medals_df = medals_df[medals_df["medal_date"] <= date_end]

    if medals_df.empty:
        return _empty_figure("Daily Event Medals Awarded")

    daily = (
        medals_df.groupby(["medal_date", "medal_type"], as_index=False)
        .size()
        .rename(columns={"size": "medals"})
        .sort_values("medal_date")
    )
    fig = px.bar(
        daily,
        x="medal_date",
        y="medals",
        color="medal_type",
        color_discrete_map=MEDAL_COLORS,
        title="Daily Event Medals (medals.csv)",
        labels={"medal_date": "Date", "medals": "Event Medals", "medal_type": "Medal"},
    )
    fig.update_layout(
        template="plotly_white",
        height=390,
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.01,
            "xanchor": "center",
            "x": 0.5,
            "title_text": "",
        },
        margin={"t": 75, "l": 20, "r": 20, "b": 55},
    )
    return fig


def _build_gantt_chart(sched_df: pd.DataFrame) -> go.Figure:
    """Build interactive Gantt timeline for sessions with valid start and end timestamps."""
    valid = sched_df.dropna(subset=["start_date_dt", "end_date_dt"]).copy()
    valid = valid[valid["end_date_dt"] > valid["start_date_dt"]]
    if valid.empty:
        return _empty_figure("Session Schedule Timeline (Gantt)", "No sessions with valid start/end range in current view.")

    total_valid = len(valid)
    sample = valid.head(MAX_GANTT_ROWS).copy()
    sample["start_paris"] = sample["start_date_dt"].dt.tz_convert("Europe/Paris").dt.tz_localize(None)
    sample["end_paris"] = sample["end_date_dt"].dt.tz_convert("Europe/Paris").dt.tz_localize(None)
    sample["session_label"] = (
        sample["sport"].astype(str) + " — " + sample["phase"].fillna(sample["event"]).astype(str)
    )

    subtitle = (
        f"First {len(sample)} of {total_valid:,} sessions"
        if total_valid > MAX_GANTT_ROWS
        else f"All {total_valid:,} sessions"
    )
    fig = px.timeline(
        sample,
        x_start="start_paris",
        x_end="end_paris",
        y="session_label",
        color="status",
        color_discrete_map=STATUS_COLORS,
        hover_data=["day", "event", "venue_canonical", "event_medal"],
        title=f"Session Gantt (Paris Time) — {subtitle}",
    )
    fig.update_yaxes(autorange="reversed", title="")
    fig.update_layout(
        template="plotly_white",
        height=440,
        xaxis_title="Paris Time (CEST)",
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.01,
            "xanchor": "center",
            "x": 0.5,
            "title_text": "",
        },
        margin={"t": 75, "l": 20, "r": 20, "b": 55},
    )
    return fig


def _build_venue_map(
    mapped_venues: pd.DataFrame,
    map_region: str = "Paris Region",
) -> go.Figure:
    """Build interactive Paris & regional venue map with selectable viewport presets."""
    if mapped_venues.empty:
        return _empty_figure("Paris 2024 Venue Map", "No mapped venues match current filters.")

    center, zoom = MAP_VIEWPORTS.get(map_region, MAP_VIEWPORTS["Paris Region"])
    fig = px.scatter_map(
        mapped_venues,
        lat="latitude",
        lon="longitude",
        size="sessions",
        color="cluster_zone",
        hover_name="venue",
        hover_data={
            "city": True,
            "sessions": True,
            "finished": True,
            "cancelled": True,
            "disciplines": True,
            "latitude": ":.4f",
            "longitude": ":.4f",
        },
        zoom=zoom,
        center=center,
        map_style="open-street-map",
        title=f"Competition Venues Map — {map_region} (Verified Coordinates)",
    )
    fig.update_layout(
        template="plotly_white",
        height=440,
        margin={"l": 10, "r": 10, "t": 50, "b": 10},
    )
    return fig


def _filter_preliminary_view(
    prelim_df: pd.DataFrame,
    filters: GlobalFilters,
    date_start: str | None,
    date_end: str | None,
) -> pd.DataFrame:
    """Filter deduplicated preliminary UTC schedules by sport and UTC date range."""
    df = prelim_df
    if filters.sports:
        df = df[df["sport_clean"].isin(filters.sports)]
    if date_start:
        df = df[df["date_start_utc_dt"].dt.strftime("%Y-%m-%d") >= date_start]
    if date_end:
        df = df[df["date_start_utc_dt"].dt.strftime("%Y-%m-%d") <= date_end]
    cols = [
        "date_start_utc",
        "sport_clean",
        "description",
        "venue_code",
        "team_1",
        "team_2",
        "estimated",
    ]
    return df[cols].head(100).reset_index(drop=True)


def _render_competition_summary(
    sched_df: pd.DataFrame,
    prelim_filtered_count: int,
    unmapped_venues: pd.DataFrame,
    filters: GlobalFilters,
    map_region: str,
) -> str:
    """Render status counts, ceremony/duplicate notes, and unmapped venue fallback info."""
    total = len(sched_df)
    finished = int((sched_df["status"] == "FINISHED").sum()) if total else 0
    cancelled = int(sched_df["is_cancelled"].sum()) if total else 0
    scheduled = int((sched_df["status"] == "SCHEDULED").sum()) if total else 0
    ceremonies = int(sched_df["is_ceremony"].sum()) if total else 0
    null_venue = int(sched_df["venue_canonical"].isna().sum()) if total else 0

    unmapped_note = (
        f"`{len(unmapped_venues)}` unmapped venues in fallback table"
        if not unmapped_venues.empty
        else "All active session venues matched verified coordinates"
    )
    noc_note = (
        " *(Note: Global NOC/Medal filters do not restrict session schedules; they filter daily medals.)*"
        if filters.nocs
        else ""
    )
    region_note = (
        " Switch Map Region to `All France` or `All Venues (incl. Tahiti)` to inspect regional sites and Teahupo'o."
        if map_region == "Paris Region"
        else ""
    )

    return (
        f"### Competition Arena & Schedule{noc_note}\n"
        f"- **Deduplicated sessions (`schedules.csv`):** `{total:,}` (`8` exact duplicate cancelled Sailing rows removed from `3,895` raw) — "
        f"`{finished:,}` FINISHED · `{cancelled:,}` CANCELLED · `{scheduled}` SCHEDULED · `{ceremonies}` Ceremonies (`{null_venue}` null end/venue rows).\n"
        f"- **Preliminary UTC schedule (`schedules_preliminary.csv`):** `{prelim_filtered_count:,}` representative deduplicated rows shown "
        f"(from `2,006` unique / `2,298` raw; `sport` whitespace stripped into `sport_clean`).\n"
        f"- **Venue mapping:** `17` sub-venue/abbreviation mismatches normalized via verified `location_description` mapping; {unmapped_note}.{region_note}"
    )


def _compute_views(
    filters: GlobalFilters,
    date_start: str,
    date_end: str,
    include_cancelled: bool,
    include_ceremonies: bool,
    venue_choice: str,
    map_region: str = "Paris Region",
) -> tuple[str, go.Figure, go.Figure, go.Figure, go.Figure, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute all Competition tab visualizations and tables."""
    sched_df = filter_competition_schedules(
        filters=filters,
        date_start=date_start,
        date_end=date_end,
        include_cancelled=include_cancelled,
        include_ceremonies=include_ceremonies,
        venue_choice=venue_choice,
    )
    prelim_df = load_preliminary_schedules(deduplicate=True)
    prelim_table = _filter_preliminary_view(prelim_df, filters, date_start, date_end)

    venues_coords_df = load_venues_with_coordinates()
    mapped_venues, unmapped_venues = prepare_venue_summary(sched_df, venues_coords_df)

    summary_md = _render_competition_summary(
        sched_df, len(prelim_table), unmapped_venues, filters, map_region
    )
    activity_fig = _build_activity_timeline(sched_df)
    medals_fig = _build_medals_timeline(filters, date_start, date_end)
    gantt_fig = _build_gantt_chart(sched_df)
    venue_map_fig = _build_venue_map(mapped_venues, map_region=map_region)

    sessions_table = sched_df[
        ["day", "sport", "event", "phase", "status", "venue_canonical", "event_medal"]
    ].head(100)

    fallback_table = (
        unmapped_venues[["venue", "sessions", "finished", "cancelled", "disciplines"]]
        if not unmapped_venues.empty
        else mapped_venues[["venue", "city", "cluster_zone", "sessions", "finished", "cancelled"]]
    )

    return (
        summary_md,
        activity_fig,
        medals_fig,
        gantt_fig,
        venue_map_fig,
        sessions_table,
        fallback_table,
        prelim_table,
    )


def update(
    filters: GlobalFilters,
    date_start: str | None = None,
    date_end: str | None = None,
    include_cancelled: bool = True,
    include_ceremonies: bool = True,
    venue_choice: str = "All",
    map_region: str = "Paris Region",
) -> tuple[Any, ...]:
    """Pure update entry point (also used directly in automated tests)."""
    days = sorted(load_schedules(deduplicate=True)["day"].dropna().unique().tolist())
    d_start = date_start or (days[0] if days else "")
    d_end = date_end or (days[-1] if days else "")
    return _compute_views(
        filters=filters,
        date_start=d_start,
        date_end=d_end,
        include_cancelled=include_cancelled,
        include_ceremonies=include_ceremonies,
        venue_choice=venue_choice,
        map_region=map_region,
    )


def _on_controls_or_global_change(
    date_start: str,
    date_end: str,
    include_cancelled: bool,
    include_ceremonies: bool,
    venue_choice: str,
    map_region: str,
    nocs: list[str] | None,
    sports: list[str] | None,
    medal_types: list[str] | None,
) -> tuple[Any, ...]:
    """Unified callback keeping local competition controls and global filters synchronized."""
    filters = normalize_filters(nocs, sports, medal_types)
    return _compute_views(
        filters=filters,
        date_start=date_start,
        date_end=date_end,
        include_cancelled=include_cancelled,
        include_ceremonies=include_ceremonies,
        venue_choice=venue_choice,
        map_region=map_region,
    )


def build(
    filter_inputs: list[Any] | None = None,
    demo: gr.Blocks | None = None,
) -> tuple[list[Any], Callable[[GlobalFilters], tuple[Any, ...]]]:
    """Build the Competition tab and wire synchronized local + global controls."""
    sched_base = load_schedules(deduplicate=True)
    days = sorted(sched_base["day"].dropna().unique().tolist())
    venue_choices = ["All"] + sorted(
        load_venues_with_coordinates()["venue"].dropna().unique().tolist()
    )

    summary_md = gr.Markdown()

    with gr.Row():
        date_from = gr.Dropdown(
            choices=days,
            value=days[0] if days else None,
            label="From Date",
        )
        date_to = gr.Dropdown(
            choices=days,
            value=days[-1] if days else None,
            label="To Date",
        )
        venue_dropdown = gr.Dropdown(
            choices=venue_choices,
            value="All",
            label="Venue",
        )
        include_cancelled_cb = gr.Checkbox(value=True, label="Include Cancelled")
        include_ceremonies_cb = gr.Checkbox(value=True, label="Include Ceremonies")

    with gr.Row():
        activity_plot = gr.Plot(label="Daily Activity")
        medals_timeline_plot = gr.Plot(label="Daily Medals")

    gantt_plot = gr.Plot(label="Session Gantt Timeline")
    map_region_radio = gr.Radio(
        choices=list(MAP_VIEWPORTS.keys()),
        value="Paris Region",
        label="Map Region / Zoom",
    )
    venue_map_plot = gr.Plot(label="Venue Map")

    with gr.Row():
        with gr.Accordion("Sessions Table (Top 100 Matching)", open=False):
            sessions_table_out = gr.Dataframe(interactive=False, wrap=True)
        with gr.Accordion("Venue Summary / Unmapped Fallback", open=False):
            venue_table_out = gr.Dataframe(interactive=False, wrap=True)

    with gr.Accordion("Preliminary Schedule Sample (schedules_preliminary.csv — Deduplicated)", open=False):
        prelim_table_out = gr.Dataframe(interactive=False, wrap=True)

    local_controls = [
        date_from,
        date_to,
        include_cancelled_cb,
        include_ceremonies_cb,
        venue_dropdown,
        map_region_radio,
    ]
    local_outputs = [
        summary_md,
        activity_plot,
        medals_timeline_plot,
        gantt_plot,
        venue_map_plot,
        sessions_table_out,
        venue_table_out,
        prelim_table_out,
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
                fn=lambda ds, de, ic, icer, v, mr: _compute_views(
                    GlobalFilters(), ds, de, ic, icer, v, mr
                ),
                inputs=local_controls,
                outputs=local_outputs,
            )

    return local_outputs, update
