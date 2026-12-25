"""Gradio entry point for the Paris 2024 Olympics Analytics & ML app."""

from __future__ import annotations

from typing import Any

from dotenv import load_dotenv
import gradio as gr

from src.data_loader import get_filter_options
from src.filters import normalize_filters
from src.tabs import athletes, competition, global_analysis, ml_tab, overview
from src.tabs.ui_theme import load_svg_data_uri


load_dotenv()


STITCH_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Atkinson+Hyperlegible:wght@400;700&family=Commissioner:wght@400;500;600;700&family=Spline+Sans+Mono:wght@500;600&display=swap');

:root,
:root.dark,
.dark,
.gradio-container,
.dark .gradio-container {
    --body-background-fill: #FBF9F6 !important;
    --background-fill-primary: #FBF9F6 !important;
    --background-fill-secondary: #FFFFFF !important;
    --block-background-fill: #FFFFFF !important;
    --block-border-color: #C4C6CF !important;
    --border-color-primary: #C4C6CF !important;
    --border-color-accent: #006A63 !important;
    --panel-background-fill: #FFFFFF !important;
    --panel-border-color: #C4C6CF !important;
    --block-label-background-fill: #FFFFFF !important;
    --block-label-text-color: #001432 !important;
    --block-title-text-color: #001432 !important;
    --block-info-text-color: #44474E !important;
    --body-text-color: #1B1C1A !important;
    --body-text-color-subdued: #44474E !important;
    --input-background-fill: #FFFFFF !important;
    --input-background-fill-focus: #FFFFFF !important;
    --input-border-color: #C4C6CF !important;
    --input-border-color-focus: #006A63 !important;
    --input-placeholder-color: #5B6573 !important;
    --checkbox-background-color: #FFFFFF !important;
    --checkbox-background-color-selected: #006A63 !important;
    --checkbox-border-color: #74777F !important;
    --checkbox-border-color-selected: #006A63 !important;
    --checkbox-label-text-color: #001432 !important;
    --checkbox-label-text-color-selected: #001432 !important;
    --checkbox-label-background-fill: #F5F3F0 !important;
    --checkbox-label-background-fill-selected: #E6F4F2 !important;
    --table-even-background-fill: #FFFFFF !important;
    --table-odd-background-fill: #FBF9F6 !important;
    --table-border-color: #E1E2EB !important;
    --table-row-focus: #E6F4F2 !important;
    --color-accent: #006A63 !important;
    --block-radius: 8px !important;
    color-scheme: light !important;
    font-family: 'Commissioner', system-ui, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
}

html,
body,
body.dark,
gradio-app {
    background: #FBF9F6 !important;
    background-color: #FBF9F6 !important;
    color: #1B1C1A !important;
    color-scheme: light !important;
}

.gradio-container {
    max-width: 1392px !important;
    margin: 0 auto !important;
    padding: 18px 24px 40px 24px !important;
    background-color: #FBF9F6 !important;
    color: #1B1C1A !important;
}

/* Editorial Hero Banner */
.beyond-podium-hero {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 24px;
    padding: 16px 24px;
    background: #FFFFFF;
    border: 1px solid #C4C6CF;
    border-top: 4px solid #001432;
    border-radius: 10px;
    margin-bottom: 14px;
}

.beyond-podium-hero-left {
    display: flex;
    align-items: center;
    gap: 16px;
    min-width: 0;
}

.beyond-podium-logo {
    width: 54px;
    height: 54px;
    flex-shrink: 0;
}

.beyond-podium-kicker {
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #006A63;
    margin-bottom: 3px;
}

.beyond-podium-hero h1 {
    font-family: 'Atkinson Hyperlegible', system-ui, sans-serif !important;
    color: #001432 !important;
    font-size: 28px !important;
    font-weight: 700 !important;
    line-height: 1.15 !important;
    margin: 0 0 4px 0 !important;
    letter-spacing: -0.4px;
}

.beyond-podium-hero p {
    color: #44474E !important;
    font-size: 14px !important;
    line-height: 1.45 !important;
    margin: 0 !important;
}

.beyond-podium-skyline {
    width: 380px;
    max-width: 38%;
    height: auto;
    flex-shrink: 0;
    border-radius: 6px;
    border: 1px solid #EAE8E5;
}

/* Section Headings & Prose across all 5 tabs */
.gradio-container .prose h3,
.gradio-container h3 {
    font-family: 'Atkinson Hyperlegible', system-ui, sans-serif !important;
    color: #001432 !important;
    font-size: 20px !important;
    font-weight: 700 !important;
    line-height: 1.25 !important;
    margin: 4px 0 6px 0 !important;
    letter-spacing: -0.15px;
}

.gradio-container .prose p,
.gradio-container .prose li,
.gradio-container .prose em,
.gradio-container .prose strong {
    color: #1B1C1A !important;
    font-size: 13.5px !important;
    line-height: 1.55 !important;
}

.gradio-container .prose code {
    color: #001432 !important;
    background: #F5F3F0 !important;
    padding: 1px 5px;
    border-radius: 4px;
    border: 1px solid #E1E2EB;
    font-family: 'Spline Sans Mono', ui-monospace, monospace !important;
    font-size: 12px !important;
}

/* Global filter bar */
.global-filter-bar {
    background: #FFFFFF !important;
    border: 1px solid #C4C6CF !important;
    border-radius: 8px !important;
    padding: 12px 16px !important;
    margin-bottom: 14px !important;
    align-items: end !important;
}

.gradio-container .form {
    background: #FFFFFF !important;
    border-color: #C4C6CF !important;
}

/* Tab navigation */
.gradio-container [role="tablist"] {
    border-bottom: 1px solid #C4C6CF !important;
    gap: 6px !important;
    margin-bottom: 16px !important;
    background: transparent !important;
}

.gradio-container [role="tab"] {
    font-family: 'Commissioner', system-ui, sans-serif !important;
    font-size: 14px !important;
    font-weight: 600 !important;
    color: #44474E !important;
    padding: 10px 16px !important;
    border-radius: 6px 6px 0 0 !important;
    border: 1px solid transparent !important;
    border-bottom: 2px solid transparent !important;
    background: transparent !important;
    transition: color 120ms ease-out, background-color 120ms ease-out, border-color 120ms ease-out;
}

.gradio-container [role="tab"]:hover {
    color: #001432 !important;
    background-color: #F5F3F0 !important;
}

.gradio-container [role="tab"][aria-selected="true"] {
    color: #001432 !important;
    background-color: #FFFFFF !important;
    border-color: #E1E2EB !important;
    border-bottom: 2px solid #006A63 !important;
}

/* High-contrast Controls: Dropdowns, Inputs, Checkboxes, Radios, Sliders, Accordions */
.gradio-container label > span,
.gradio-container .wrap > label > span,
.gradio-container [data-testid="block-label"],
.gradio-container fieldset > span,
.gradio-container legend {
    font-size: 12px !important;
    font-weight: 600 !important;
    color: #001432 !important;
    background: transparent !important;
    background-color: transparent !important;
    letter-spacing: 0.02em;
}

.gradio-container input:not([type="checkbox"]):not([type="radio"]),
.gradio-container textarea,
.gradio-container select,
.gradio-container .wrap-inner,
.gradio-container .secondary-wrap {
    background-color: #FFFFFF !important;
    color: #001432 !important;
    border-color: #C4C6CF !important;
    border-radius: 6px !important;
}

.gradio-container input[type="checkbox"],
.gradio-container input[type="radio"] {
    accent-color: #006A63 !important;
}

.gradio-container input::placeholder,
.gradio-container textarea::placeholder {
    color: #5B6573 !important;
    opacity: 1 !important;
}

.gradio-container input:focus,
.gradio-container textarea:focus,
.gradio-container select:focus {
    outline: 2px solid rgba(0, 106, 99, 0.25) !important;
    border-color: #006A63 !important;
}

/* Dropdown menu options & selected multiselect tokens */
.gradio-container ul.options,
.gradio-container .options {
    background-color: #FFFFFF !important;
    border: 1px solid #C4C6CF !important;
    color: #001432 !important;
    box-shadow: 0 6px 18px rgba(0, 20, 50, 0.08) !important;
}

.gradio-container ul.options li.item {
    color: #001432 !important;
    background-color: #FFFFFF !important;
}

.gradio-container ul.options li.item:hover,
.gradio-container ul.options li.item.active {
    background-color: #E6F4F2 !important;
    color: #001432 !important;
}

.gradio-container .token {
    background-color: #E6F4F2 !important;
    color: #001432 !important;
    border: 1px solid #99CFC9 !important;
    font-weight: 600 !important;
}

.gradio-container .token span,
.gradio-container .token button {
    color: #001432 !important;
}

/* Checkbox & Radio labels */
.gradio-container input[type="checkbox"] + span,
.gradio-container input[type="radio"] + span,
.gradio-container .gr-check-radio + span {
    color: #001432 !important;
    font-weight: 500 !important;
}

/* Accordions (including AI Prediction expandable sections) */
.gradio-container .accordion {
    border: 1px solid #C4C6CF !important;
    border-radius: 8px !important;
    background: #FFFFFF !important;
}

.gradio-container .accordion > button.label-wrap,
.gradio-container .accordion .label-wrap {
    background: #F5F3F0 !important;
    color: #001432 !important;
    padding: 10px 14px !important;
    border-radius: 6px !important;
}

.gradio-container .accordion > button.label-wrap span,
.gradio-container .accordion .label-wrap span,
.gradio-container .accordion > button.label-wrap,
.gradio-container .accordion .icon {
    color: #001432 !important;
    font-weight: 700 !important;
    opacity: 1 !important;
}

/* Buttons */
.gradio-container button.secondary {
    background: #F5F3F0 !important;
    color: #001432 !important;
    border: 1px solid #C4C6CF !important;
    border-radius: 6px !important;
    font-weight: 600 !important;
    font-size: 13px !important;
    transition: background-color 120ms ease-out, border-color 120ms ease-out;
}

.gradio-container button.secondary:hover {
    background: #EAE8E5 !important;
    border-color: #006A63 !important;
}

.gradio-container button.primary {
    background: #006A63 !important;
    color: #FFFFFF !important;
    border: 1px solid #006A63 !important;
    border-radius: 6px !important;
    font-weight: 600 !important;
    font-size: 13px !important;
    transition: background-color 120ms ease-out;
}

.gradio-container button.primary:hover {
    background: #00524C !important;
}

/* Tables & JSON */
.gradio-container table,
.gradio-container .table-wrap,
.gradio-container [data-testid="dataframe"] {
    font-variant-numeric: tabular-nums;
    font-size: 13px !important;
    color: #1B1C1A !important;
    background: #FFFFFF !important;
    background-color: #FFFFFF !important;
}

.gradio-container th,
.gradio-container thead th {
    background: #F5F3F0 !important;
    background-color: #F5F3F0 !important;
    color: #001432 !important;
    font-weight: 700 !important;
    border-bottom: 1px solid #C4C6CF !important;
}

.gradio-container td,
.gradio-container tbody tr,
.gradio-container tbody td {
    background: #FFFFFF !important;
    background-color: #FFFFFF !important;
    color: #1B1C1A !important;
    border-color: #EAE8E5 !important;
}

.gradio-container tbody tr:nth-child(even) td {
    background: #FBF9F6 !important;
    background-color: #FBF9F6 !important;
}

.tabular-nums {
    font-family: 'Spline Sans Mono', ui-monospace, SFMono-Regular, Menlo, monospace !important;
    font-variant-numeric: tabular-nums;
}

/* Subtle purposeful animations & loading states */
@keyframes fadeInSlide {
    from {
        opacity: 0;
        transform: translateY(4px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}

.gradio-container .tabitem,
.gradio-container .plot-container,
.kpi-card {
    animation: fadeInSlide 220ms cubic-bezier(0.2, 0, 0, 1);
}

.kpi-card {
    transition: border-color 150ms ease-out, transform 150ms ease-out;
}

.kpi-card:hover {
    border-color: #006A63 !important;
    transform: translateY(-1px);
}

.gradio-container .generating {
    border-color: #006A63 !important;
    box-shadow: 0 0 0 2px rgba(0, 106, 99, 0.14) !important;
}

@media (max-width: 960px) {
    .beyond-podium-skyline {
        display: none;
    }
    .gradio-container {
        padding: 12px 12px 28px 12px !important;
        overflow-x: hidden !important;
    }
    .gradio-container .row {
        flex-direction: column !important;
    }
    .gradio-container .row > * {
        width: 100% !important;
        min-width: 0 !important;
    }
    .beyond-podium-hero {
        padding: 14px 16px;
    }
    .beyond-podium-hero h1 {
        font-size: 22px !important;
    }
    .gradio-container [role="tab"] {
        padding: 8px 10px !important;
        font-size: 13px !important;
    }
}

@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after {
        transition-duration: 0.01ms !important;
        animation-duration: 0.01ms !important;
    }
}
"""


def create_app() -> gr.Blocks:
    """Build and wire the Gradio Blocks application."""
    options = get_filter_options()
    logo_uri = load_svg_data_uri("beyond_podium_logo.svg")
    skyline_uri = load_svg_data_uri("paris_skyline_hero.svg")
    logo_html = (
        f'<img src="{logo_uri}" alt="Beyond the Podium Emblem" class="beyond-podium-logo" />'
        if logo_uri
        else ""
    )
    skyline_html = (
        f'<img src="{skyline_uri}" alt="Paris Skyline and Seine" class="beyond-podium-skyline" />'
        if skyline_uri
        else ""
    )

    theme = gr.themes.Soft(
        primary_hue=gr.themes.colors.teal,
        neutral_hue=gr.themes.colors.slate,
    ).set(
        body_background_fill="#FBF9F6",
        background_fill_primary="#FBF9F6",
        background_fill_secondary="#FFFFFF",
        block_background_fill="#FFFFFF",
        block_border_color="#C4C6CF",
        block_label_background_fill="#FFFFFF",
        block_label_text_color="#001432",
        block_title_text_color="#001432",
        block_info_text_color="#44474E",
        body_text_color="#1B1C1A",
        body_text_color_subdued="#44474E",
        input_background_fill="#FFFFFF",
        input_background_fill_focus="#FFFFFF",
        input_border_color="#C4C6CF",
        input_border_color_focus="#006A63",
        input_placeholder_color="#5B6573",
        checkbox_background_color="#FFFFFF",
        checkbox_background_color_selected="#006A63",
        checkbox_border_color="#74777F",
        checkbox_border_color_selected="#006A63",
        checkbox_label_text_color="#001432",
        checkbox_label_text_color_selected="#001432",
        checkbox_label_background_fill="#F5F3F0",
        checkbox_label_background_fill_selected="#E6F4F2",
        button_primary_background_fill="#006A63",
        button_primary_background_fill_hover="#00524C",
        button_primary_text_color="#FFFFFF",
        button_secondary_background_fill="#F5F3F0",
        button_secondary_background_fill_hover="#EAE8E5",
        button_secondary_text_color="#001432",
        button_secondary_border_color="#C4C6CF",
        table_even_background_fill="#FFFFFF",
        table_odd_background_fill="#FBF9F6",
        table_border_color="#E1E2EB",
    )

    with gr.Blocks(
        title="Paris 2024 — Beyond the Podium",
        theme=theme,
        css=STITCH_CSS,
    ) as demo:
        gr.HTML(
            f'<div class="beyond-podium-hero">'
            f'<div class="beyond-podium-hero-left">'
            f"{logo_html}"
            f"<div>"
            f'<div class="beyond-podium-kicker">Summer Games Analytics · Paris 2024</div>'
            f"<h1>Paris 2024 — Beyond the Podium</h1>"
            f"<p>Explore the countries, athletes, sports, and events behind the Games.</p>"
            f"</div>"
            f"</div>"
            f"{skyline_html}"
            f"</div>"
        )

        # Global filter bar shared across all analytic tabs
        with gr.Row(elem_classes=["global-filter-bar"]):
            noc_filter = gr.Dropdown(
                choices=options["nocs"],
                multiselect=True,
                label="Country / NOC",
                scale=3,
            )
            sport_filter = gr.Dropdown(
                choices=options["sports"],
                multiselect=True,
                label="Sport / Discipline",
                scale=3,
            )
            medal_filter = gr.CheckboxGroup(
                choices=options["medal_types"],
                value=options["medal_types"],
                label="Medal Type",
                scale=2,
            )
            reset_filters_btn = gr.Button(
                "Reset Filters",
                variant="secondary",
                scale=1,
            )

        filter_inputs = [noc_filter, sport_filter, medal_filter]
        overview_outputs: list[Any] = []
        overview_updater: Any = None

        with gr.Tabs():
            with gr.Tab("Overview"):
                overview_outputs, overview_updater = overview.build()

            with gr.Tab("Global Analysis"):
                global_analysis.build(filter_inputs=filter_inputs, demo=demo)

            with gr.Tab("Athletes"):
                athletes.build(filter_inputs=filter_inputs, demo=demo)

            with gr.Tab("Competition"):
                competition.build(filter_inputs=filter_inputs, demo=demo)

            with gr.Tab("AI Prediction"):
                ml_tab.build(
                    sport_choices=options["sports"],
                    noc_choices=options["nocs"],
                )

        def _reset_filters() -> tuple[list[str], list[str], list[str]]:
            return [], [], list(options["medal_types"])

        reset_filters_btn.click(
            fn=_reset_filters,
            inputs=None,
            outputs=filter_inputs,
        )

        def _update_overview(
            nocs: list[str] | None,
            sports: list[str] | None,
            medal_types: list[str] | None,
        ) -> tuple[Any, ...]:
            filters = normalize_filters(nocs, sports, medal_types)
            return overview_updater(filters)

        for ctrl in filter_inputs:
            ctrl.change(
                fn=_update_overview,
                inputs=filter_inputs,
                outputs=overview_outputs,
            )

        demo.load(
            fn=_update_overview,
            inputs=filter_inputs,
            outputs=overview_outputs,
        )

    return demo


demo = create_app()

if __name__ == "__main__":
    demo.launch()
