"""Shared editorial Plotly theme, palette tokens, and figure helpers."""

from __future__ import annotations

import base64
from pathlib import Path

import plotly.graph_objects as go


ASSETS_DIR = Path(__file__).resolve().parents[2] / "assets"


def load_svg_data_uri(filename: str) -> str:
    """Load a local SVG asset from assets/ as a base64 data URI."""
    svg_path = ASSETS_DIR / filename
    if not svg_path.exists():
        return ""
    encoded = base64.b64encode(svg_path.read_bytes()).decode("ascii")
    return f"data:image/svg+xml;base64,{encoded}"


PALETTE = {
    "bg": "#FBF9F6",
    "surface": "#FFFFFF",
    "surface_low": "#F5F3F0",
    "grid": "#EAE8E5",
    "border": "#C4C6CF",
    "border_subtle": "#E1E2EB",
    "navy": "#001432",
    "navy_soft": "#13294B",
    "teal": "#006A63",
    "text": "#1B1C1A",
    "muted": "#44474E",
    "subtle": "#74777F",
    "gold": "#B58516",
    "silver": "#5B6573",
    "bronze": "#9B5A2E",
    "success": "#166534",
    "warning": "#92400E",
    "error": "#BA1A1A",
}

MEDAL_COLORS: dict[str, str] = {
    "Gold Medal": PALETTE["gold"],
    "Silver Medal": PALETTE["silver"],
    "Bronze Medal": PALETTE["bronze"],
}

GENDER_COLORS: dict[str, str] = {
    "Male": PALETTE["navy"],
    "Female": PALETTE["teal"],
    "X": "#6B46C1",
    "O": PALETTE["bronze"],
}

STATUS_COLORS: dict[str, str] = {
    "FINISHED": PALETTE["success"],
    "CANCELLED": PALETTE["error"],
    "SCHEDULED": PALETTE["warning"],
}

_FONT_STACK = "Commissioner, system-ui, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif"
_TITLE_FONT_STACK = "Atkinson Hyperlegible, Commissioner, system-ui, sans-serif"


def apply_editorial_layout(
    fig: go.Figure,
    *,
    height: int = 400,
    margin: dict[str, int] | None = None,
    show_legend: bool | None = None,
    legend_position: str = "top",
) -> go.Figure:
    """Apply consistent editorial typography, surfaces, gridlines, and hover styling."""
    layout_updates: dict[str, object] = {
        "template": "plotly_white",
        "autosize": True,
        "height": height,
        "paper_bgcolor": PALETTE["surface"],
        "plot_bgcolor": PALETTE["surface"],
        "font": {
            "family": _FONT_STACK,
            "size": 12,
            "color": PALETTE["text"],
        },
        "title": {
            "font": {
                "family": _TITLE_FONT_STACK,
                "size": 16,
                "color": PALETTE["navy"],
            },
            "x": 0.01,
            "xanchor": "left",
            "y": 0.96,
            "yanchor": "top",
        },
        "hoverlabel": {
            "bgcolor": PALETTE["surface"],
            "bordercolor": PALETTE["navy"],
            "font": {
                "family": _FONT_STACK,
                "size": 12,
                "color": PALETTE["navy"],
            },
        },
        "margin": margin or {"t": 96, "l": 24, "r": 24, "b": 56},
    }
    if show_legend is not None:
        layout_updates["showlegend"] = show_legend
    elif legend_position == "top":
        layout_updates["legend"] = {
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "left",
            "x": 0.0,
            "title_text": "",
            "font": {"size": 11, "color": PALETTE["muted"]},
        }
    elif legend_position == "bottom":
        layout_updates["legend"] = {
            "orientation": "h",
            "yanchor": "top",
            "y": -0.15,
            "xanchor": "center",
            "x": 0.5,
            "title_text": "",
            "font": {"size": 12, "color": PALETTE["muted"]},
        }

    fig.update_layout(**layout_updates)
    fig.update_xaxes(
        automargin=True,
        showgrid=True,
        gridcolor=PALETTE["grid"],
        gridwidth=1,
        zeroline=False,
        linecolor=PALETTE["border_subtle"],
        tickfont={"size": 11, "color": PALETTE["muted"]},
        title_font={"size": 12, "color": PALETTE["muted"]},
    )
    fig.update_yaxes(
        automargin=True,
        showgrid=True,
        gridcolor=PALETTE["grid"],
        gridwidth=1,
        zeroline=False,
        linecolor=PALETTE["border_subtle"],
        tickfont={"size": 11, "color": PALETTE["muted"]},
        title_font={"size": 12, "color": PALETTE["muted"]},
    )
    return fig


def empty_figure(
    title: str,
    message: str = "No data matches current filters.",
    height: int = 390,
) -> go.Figure:
    """Return a clean empty Plotly figure styled to match the editorial theme."""
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
        font={"size": 13, "color": PALETTE["muted"], "family": _FONT_STACK},
    )
    fig.update_layout(title=title)
    apply_editorial_layout(fig, height=height, show_legend=False)
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return fig
