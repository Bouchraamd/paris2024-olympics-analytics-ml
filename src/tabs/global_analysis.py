"""Global Analysis tab (filter-aware placeholder for choropleth, hierarchy, grouped bars)."""

from __future__ import annotations

from typing import Any, Callable

import gradio as gr

from src.data_loader import load_medals
from src.filters import GlobalFilters, filter_medals


def update(filters: GlobalFilters) -> tuple[str]:
    """Update the Global Analysis placeholder summary from current filters."""
    medals_df = filter_medals(load_medals(), filters)
    nocs_label = ", ".join(filters.nocs) if filters.nocs else "All"
    sports_label = ", ".join(filters.sports) if filters.sports else "All"
    medals_label = ", ".join(filters.medal_types) if filters.medal_types else "None"

    summary = (
        f"### Global Analysis (Placeholder)\n"
        f"- **Active NOCs:** {nocs_label}\n"
        f"- **Active Sports:** {sports_label}\n"
        f"- **Active Medal Types:** {medals_label}\n"
        f"- **Matching Medal Rows:** {len(medals_df):,} across "
        f"{medals_df['country_code'].nunique() if not medals_df.empty else 0} NOCs\n\n"
        "Planned visualizations: World Choropleth map, Sport/NOC Sunburst or Treemap, "
        "and Grouped Medal Comparison Bars."
    )
    return (summary,)


def build() -> tuple[list[Any], Callable[[GlobalFilters], tuple[Any, ...]]]:
    """Build the Global Analysis tab components and return (outputs, update_fn)."""
    status_md = gr.Markdown()
    return [status_md], update
