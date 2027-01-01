"""Gradio entry point for the Paris 2024 Olympics Analytics & ML app."""

from __future__ import annotations

from pathlib import Path
import os
from typing import Any

from dotenv import load_dotenv
import gradio as gr

from src.data_loader import get_filter_options, load_noc_reference
from src.filters import normalize_filters
from src.tabs import athletes, competition, global_analysis, ml_tab, overview
from src.tabs.ui_theme import load_svg_data_uri
from src.tabs.visual_assets import (
    build_filter_dropdown_icon_css,
    render_country_with_flag_html,
    render_sport_with_icon_html,
)


load_dotenv()


def _ensure_dataset_present() -> None:
    """Download the Kaggle dataset on first boot (e.g. Hugging Face Spaces) when missing."""
    raw_dir = Path(__file__).resolve().parent / "data" / "raw"
    if (raw_dir / "athletes.csv").exists() and (raw_dir / "nocs.csv").exists():
        return
    has_kaggle = bool(os.getenv("KAGGLE_API_TOKEN")) or (
        bool(os.getenv("KAGGLE_USERNAME")) and bool(os.getenv("KAGGLE_KEY"))
    )
    if has_kaggle:
        from scripts.download_data import download_dataset

        download_dataset(output_dir=raw_dir)


_ensure_dataset_present()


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
    overflow-x: clip !important;
    max-width: 100% !important;
}

.gradio-container {
    width: 100% !important;
    max-width: 1392px !important;
    box-sizing: border-box !important;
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
    border-radius: 10px !important;
    padding: 10px 14px !important;
    margin-bottom: 12px !important;
    gap: 12px !important;
    align-items: end !important;
}

.global-filter-bar .form {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
}

.global-filter-bar .block {
    padding: 0 !important;
    margin: 0 !important;
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
}

.global-filter-bar label > span,
.global-filter-bar [data-testid="block-label"],
.global-filter-bar [data-testid="block-info"],
.global-filter-bar fieldset > span {
    font-size: 11px !important;
    font-weight: 700 !important;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: #44474E !important;
    margin-bottom: 4px !important;
    padding: 0 !important;
}

.global-filter-bar .wrap-inner,
.global-filter-bar .secondary-wrap {
    min-height: 36px !important;
    padding: 2px 8px !important;
    position: relative !important;
}

.filter-dropdown-country,
.filter-dropdown-sport {
    min-width: 0 !important;
}

.filter-dropdown-country .token,
.filter-dropdown-sport .token {
    max-width: 170px;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
}

.filter-dropdown-country:not(:has(.token)):not(:focus-within) .secondary-wrap::after {
    content: "Select countries";
    position: absolute;
    left: 10px;
    right: 26px;
    top: 50%;
    transform: translateY(-50%);
    color: #5B6573;
    font-size: 13px;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
    pointer-events: none;
}

.filter-dropdown-sport:not(:has(.token)):not(:focus-within) .secondary-wrap::after {
    content: "Select sports";
    position: absolute;
    left: 10px;
    right: 26px;
    top: 50%;
    transform: translateY(-50%);
    color: #5B6573;
    font-size: 13px;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
    pointer-events: none;
}

.medal-chip-group .wrap {
    display: flex !important;
    flex-wrap: wrap !important;
    gap: 6px !important;
    border: none !important;
    background: transparent !important;
    padding: 0 !important;
    min-height: 36px !important;
    align-items: center !important;
}

.medal-chip-group .wrap label {
    display: inline-flex !important;
    align-items: center !important;
    gap: 5px !important;
    padding: 4px 9px !important;
    border-radius: 999px !important;
    border: 1.5px solid #C4C6CF !important;
    background: #F5F3F0 !important;
    color: #44474E !important;
    font-size: 12px !important;
    font-weight: 600 !important;
    white-space: nowrap !important;
    cursor: pointer !important;
    margin: 0 !important;
    transition: background-color 140ms ease-out, border-color 140ms ease-out, opacity 140ms ease-out, box-shadow 140ms ease-out !important;
}

.medal-chip-group .wrap label:hover {
    border-color: #006A63 !important;
}

.medal-chip-group .wrap label.selected,
.medal-chip-group .wrap label:has(input:checked) {
    background: #FFFFFF !important;
    border-color: #006A63 !important;
    color: #001432 !important;
    opacity: 1 !important;
    box-shadow: 0 1px 3px rgba(0, 20, 50, 0.08) !important;
}

.medal-chip-group .wrap label:not(.selected):not(:has(input:checked)) {
    opacity: 0.65 !important;
}

.medal-chip-group .wrap label::before {
    content: "" !important;
    display: inline-block !important;
    width: 18px !important;
    height: 20px !important;
    flex-shrink: 0 !important;
    background-repeat: no-repeat !important;
    background-position: center !important;
    background-size: contain !important;
}

.filter-reset-btn {
    min-height: 36px !important;
    height: 36px !important;
    padding: 0 14px !important;
    white-space: nowrap !important;
}

.gradio-container .form {
    background: #FFFFFF !important;
    border-color: #C4C6CF !important;
}

.active-filter-strip {
    padding: 0 !important;
    margin: 0 0 12px 0 !important;
    min-height: 0 !important;
    overflow: visible !important;
}

/* Tab navigation */
.gradio-container .tab-nav,
.gradio-container [role="tablist"] {
    border-bottom: 1px solid #C4C6CF !important;
    gap: 6px !important;
    margin-top: 4px !important;
    margin-bottom: 16px !important;
    background: transparent !important;
    flex-wrap: wrap !important;
    height: auto !important;
    min-height: 0 !important;
    overflow: visible !important;
}

.gradio-container [role="tab"] {
    display: inline-flex !important;
    align-items: center !important;
    gap: 7px !important;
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

.gradio-container [role="tab"]::before {
    content: "";
    display: inline-block;
    width: 16px;
    height: 16px;
    flex-shrink: 0;
    background-color: currentColor;
    -webkit-mask-repeat: no-repeat;
    mask-repeat: no-repeat;
    -webkit-mask-position: center;
    mask-position: center;
    -webkit-mask-size: contain;
    mask-size: contain;
}

.gradio-container [role="tab"][aria-selected="true"]::before {
    background-color: #006A63;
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

.gradio-container .plot-container,
.gradio-container .js-plotly-plot,
.gradio-container .js-plotly-plot .plot-container,
.gradio-container .js-plotly-plot .svg-container {
    width: 100% !important;
    max-width: 100% !important;
}

.gradio-container .plot-container [data-testid="block-label"],
.gradio-container .plot-container > label {
    display: none !important;
}

.gradio-container input:not([type="checkbox"]):not([type="radio"]),
.gradio-container textarea[rows="1"] {
    resize: none !important;
    overflow: hidden !important;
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
.gradio-container .table-wrap,
.gradio-container [data-testid="dataframe"] {
    overflow-x: auto !important;
    max-width: 100% !important;
}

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
    .gradio-container .row,
    .gradio-container [class*="row"] {
        flex-direction: column !important;
        flex-wrap: wrap !important;
    }
    .gradio-container .row > *,
    .gradio-container [class*="row"] > * {
        width: 100% !important;
        max-width: 100% !important;
        min-width: 0 !important;
    }
    .gradio-container .plot-container,
    .gradio-container .js-plotly-plot {
        max-width: 100% !important;
    }
    .beyond-podium-hero {
        padding: 14px 16px;
    }
    .beyond-podium-hero h1 {
        font-size: 22px !important;
    }
    .gradio-container [role="tab"] {
        padding: 7px 10px !important;
        font-size: 13px !important;
    }
}

@keyframes medalSettle {
    0% {
        opacity: 0;
        transform: translateY(-6px) scale(0.92);
    }
    100% {
        opacity: 1;
        transform: translateY(0) scale(1);
    }
}

.prediction-medal-badge {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
    animation: medalSettle 380ms cubic-bezier(0.2, 0.8, 0.2, 1) both;
}

@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after {
        transition-duration: 0.01ms !important;
        animation-duration: 0.01ms !important;
    }
    .prediction-medal-badge {
        animation: none !important;
        opacity: 1 !important;
        transform: none !important;
    }
}
"""


PLOTLY_RESIZE_JS = """
() => {
    if (window.__beyondPodiumPlotResizeAttached) {
        return;
    }
    window.__beyondPodiumPlotResizeAttached = true;

    let resizeTimer = null;
    const schedulePlotResize = () => {
        if (resizeTimer !== null) {
            clearTimeout(resizeTimer);
        }
        requestAnimationFrame(() => {
            window.dispatchEvent(new Event("resize"));
            resizeTimer = setTimeout(() => {
                window.dispatchEvent(new Event("resize"));
                resizeTimer = null;
            }, 90);
        });
    };

    document.addEventListener(
        "click",
        (event) => {
            if (
                event.target
                && event.target.closest
                && event.target.closest('[role="tab"], .accordion, [aria-expanded], button.label-wrap')
            ) {
                schedulePlotResize();
                setTimeout(schedulePlotResize, 180);
            }
        },
        true
    );

    if (typeof ResizeObserver !== "undefined") {
        const ro = new ResizeObserver((entries) => {
            for (const entry of entries) {
                if (entry.contentRect && entry.contentRect.width > 0) {
                    schedulePlotResize();
                    break;
                }
            }
        });
        const attachObservers = () => {
            document.querySelectorAll('[role="tabpanel"], .tabitem, .accordion').forEach((panel) => {
                ro.observe(panel);
            });
        };
        attachObservers();
        setTimeout(attachObservers, 400);
    }

    schedulePlotResize();
}
"""


def create_app() -> gr.Blocks:
    """Build and wire the Gradio Blocks application."""
    options = get_filter_options()
    logo_uri = load_svg_data_uri("beyond_podium_logo.svg")
    skyline_uri = load_svg_data_uri("paris_skyline_hero.svg")
    gold_uri = load_svg_data_uri("medal_gold.svg")
    silver_uri = load_svg_data_uri("medal_silver.svg")
    bronze_uri = load_svg_data_uri("medal_bronze.svg")
    tab_overview_uri = load_svg_data_uri("tab_overview.svg")
    tab_global_uri = load_svg_data_uri("tab_global.svg")
    tab_athletes_uri = load_svg_data_uri("tab_athletes.svg")
    tab_competition_uri = load_svg_data_uri("tab_competition.svg")
    tab_prediction_uri = load_svg_data_uri("tab_prediction.svg")
    medal_icon_css = f"""
.medal-chip-group .wrap label:nth-of-type(1)::before {{
    background-image: url("{gold_uri}") !important;
}}
.medal-chip-group .wrap label:nth-of-type(2)::before {{
    background-image: url("{silver_uri}") !important;
}}
.medal-chip-group .wrap label:nth-of-type(3)::before {{
    background-image: url("{bronze_uri}") !important;
}}
.gradio-container [role="tab"]:nth-of-type(1)::before {{
    -webkit-mask-image: url("{tab_overview_uri}");
    mask-image: url("{tab_overview_uri}");
}}
.gradio-container [role="tab"]:nth-of-type(2)::before {{
    -webkit-mask-image: url("{tab_global_uri}");
    mask-image: url("{tab_global_uri}");
}}
.gradio-container [role="tab"]:nth-of-type(3)::before {{
    -webkit-mask-image: url("{tab_athletes_uri}");
    mask-image: url("{tab_athletes_uri}");
}}
.gradio-container [role="tab"]:nth-of-type(4)::before {{
    -webkit-mask-image: url("{tab_competition_uri}");
    mask-image: url("{tab_competition_uri}");
}}
.gradio-container [role="tab"]:nth-of-type(5)::before {{
    -webkit-mask-image: url("{tab_prediction_uri}");
    mask-image: url("{tab_prediction_uri}");
}}
"""
    noc_choices = [code for code in options["nocs"] if code != "ISR"]
    dropdown_icon_css = build_filter_dropdown_icon_css(noc_choices, options["sports"])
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
        css=STITCH_CSS + medal_icon_css + dropdown_icon_css,
        js=PLOTLY_RESIZE_JS,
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
                choices=noc_choices,
                multiselect=True,
                label="Country",
                elem_classes=["filter-dropdown-country"],
                scale=3,
                min_width=200,
            )
            sport_filter = gr.Dropdown(
                choices=options["sports"],
                multiselect=True,
                label="Sport",
                elem_classes=["filter-dropdown-sport"],
                scale=3,
                min_width=200,
            )
            medal_filter = gr.CheckboxGroup(
                choices=[
                    ("Gold", "Gold Medal"),
                    ("Silver", "Silver Medal"),
                    ("Bronze", "Bronze Medal"),
                ],
                value=options["medal_types"],
                label="Medal Type",
                elem_classes=["medal-chip-group"],
                scale=3,
                min_width=290,
            )
            reset_filters_btn = gr.Button(
                "Reset Filters",
                variant="secondary",
                elem_classes=["filter-reset-btn"],
                scale=0,
                min_width=105,
            )

        active_filter_badges = gr.HTML(visible=False, elem_classes=["active-filter-strip"])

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

        noc_ref_df = load_noc_reference(represented_only=True)
        noc_name_map = {
            str(r.noc_code): (str(r.country), str(r.iso3))
            for r in noc_ref_df.itertuples()
        }

        def _render_active_badges(
            nocs: list[str] | None,
            sports: list[str] | None,
        ) -> Any:
            noc_list = list(nocs or [])
            sport_list = list(sports or [])
            if not noc_list and not sport_list:
                return gr.HTML(value="", visible=False)

            groups: list[str] = []
            if noc_list:
                pills = []
                for code in noc_list:
                    cname, iso3 = noc_name_map.get(code, (code, ""))
                    display_name = {
                        "AIN": "Individual Neutral Athletes",
                        "EOR": "Refugee Olympic Team",
                    }.get(code, cname)
                    badge = render_country_with_flag_html(
                        country_name=display_name,
                        noc_code=code,
                        iso3=iso3,
                        show_noc=(display_name != code),
                    )
                    pills.append(
                        f'<span style="display:inline-flex;align-items:center;padding:3px 9px;'
                        f'border-radius:999px;background:#FFFFFF;border:1px solid #C4C6CF;'
                        f'font-size:12px;color:#001432;">{badge}</span>'
                    )
                groups.append(
                    '<span style="font-size:11px;font-weight:700;color:#44474E;'
                    'text-transform:uppercase;letter-spacing:0.04em;">Active Countries:</span>'
                    + "".join(pills)
                )

            if sport_list:
                sp_pills = [
                    f'<span style="display:inline-flex;align-items:center;padding:3px 9px;'
                    f'border-radius:999px;background:#FFFFFF;border:1px solid #C4C6CF;'
                    f'font-size:12px;color:#001432;">{render_sport_with_icon_html(sp)}</span>'
                    for sp in sport_list
                ]
                groups.append(
                    '<span style="font-size:11px;font-weight:700;color:#44474E;'
                    'text-transform:uppercase;letter-spacing:0.04em;margin-left:6px;">Active Sports:</span>'
                    + "".join(sp_pills)
                )

            html_out = (
                '<div role="status" aria-label="Active country and sport filters" '
                'style="display:flex;flex-wrap:wrap;align-items:center;gap:6px;'
                'margin:2px 0 4px 0;">'
                + " ".join(groups)
                + "</div>"
            )
            return gr.HTML(value=html_out, visible=True)

        def _reset_filters() -> tuple[list[str], list[str], list[str], Any]:
            return [], [], list(options["medal_types"]), gr.HTML(value="", visible=False)

        reset_filters_btn.click(
            fn=_reset_filters,
            inputs=None,
            outputs=filter_inputs + [active_filter_badges],
        )

        noc_filter.change(
            fn=_render_active_badges,
            inputs=[noc_filter, sport_filter],
            outputs=[active_filter_badges],
        )
        sport_filter.change(
            fn=_render_active_badges,
            inputs=[noc_filter, sport_filter],
            outputs=[active_filter_badges],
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
    port_env = os.getenv("PORT")
    if port_env:
        demo.launch(server_name="0.0.0.0", server_port=int(port_env))
    else:
        demo.launch()
