"""Competition tab (filter-aware placeholder for schedule Gantt and venue map)."""

from __future__ import annotations

from typing import Any, Callable

import gradio as gr

from src.data_loader import load_schedules
from src.filters import GlobalFilters, filter_schedules


def update(filters: GlobalFilters) -> tuple[str]:
    """Update the Competition placeholder summary from current filters."""
    sched_df = filter_schedules(load_schedules(), filters)
    venues_count = (
        sched_df["venue"].dropna().nunique() if not sched_df.empty else 0
    )
    sports_count = (
        sched_df["sport"].dropna().nunique() if not sched_df.empty else 0
    )

    summary = (
        f"### Competition Schedule & Venues (Placeholder)\n"
        f"- **Matching Scheduled Sessions:** {len(sched_df):,}\n"
        f"- **Unique Venues:** {venues_count}\n"
        f"- **Disciplines Covered:** {sports_count}\n\n"
        "Planned visualizations: Competition Timeline / Gantt Chart and Interactive Venue Map."
    )
    return (summary,)


def build() -> tuple[list[Any], Callable[[GlobalFilters], tuple[Any, ...]]]:
    """Build the Competition tab components and return (outputs, update_fn)."""
    status_md = gr.Markdown()
    return [status_md], update
