"""Athletes tab (filter-aware placeholder for profile card, age plot, gender split)."""

from __future__ import annotations

from typing import Any, Callable

import gradio as gr

from src.data_loader import load_athletes
from src.filters import GlobalFilters, filter_athletes


def update(filters: GlobalFilters) -> tuple[str]:
    """Update the Athletes placeholder summary from current filters."""
    athletes_df = filter_athletes(load_athletes(), filters)
    gender_counts = (
        athletes_df["gender"].value_counts().to_dict() if not athletes_df.empty else {}
    )
    avg_age = (
        f"{athletes_df['age'].mean():.1f} yrs"
        if not athletes_df.empty and athletes_df["age"].notna().any()
        else "N/A"
    )

    summary = (
        f"### Athletes Explorer (Placeholder)\n"
        f"- **Matching Athletes:** {len(athletes_df):,}\n"
        f"- **Average Age (at Opening Ceremony):** {avg_age}\n"
        f"- **Gender Breakdown:** {gender_counts}\n\n"
        "Planned visualizations: Interactive Athlete Profile Card, Age Violin/Box Plot, "
        "and Gender Distribution by Sport/NOC."
    )
    return (summary,)


def build() -> tuple[list[Any], Callable[[GlobalFilters], tuple[Any, ...]]]:
    """Build the Athletes tab components and return (outputs, update_fn)."""
    status_md = gr.Markdown()
    return [status_md], update
