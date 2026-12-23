"""Gradio entry point for the Paris 2024 Olympics Analytics & ML app."""

from __future__ import annotations

from typing import Any

from dotenv import load_dotenv
import gradio as gr

from src.data_loader import get_filter_options
from src.filters import normalize_filters
from src.tabs import athletes, competition, global_analysis, ml_tab, overview


load_dotenv()


def create_app() -> gr.Blocks:
    """Build and wire the Gradio Blocks application."""
    options = get_filter_options()

    with gr.Blocks(
        title="Paris 2024 Olympic Summer Games — Analytics & ML",
        theme=gr.themes.Soft(),
    ) as demo:
        gr.Markdown(
            "# Paris 2024 Olympic Summer Games\n"
            "Interactive Analytics Dashboard, Machine Learning Inference, and W&B MLOps"
        )

        # Global filter bar shared across all analytic tabs
        with gr.Row():
            noc_filter = gr.Dropdown(
                choices=options["nocs"],
                multiselect=True,
                label="NOC (Country Code)",
            )
            sport_filter = gr.Dropdown(
                choices=options["sports"],
                multiselect=True,
                label="Sport / Discipline",
            )
            medal_filter = gr.CheckboxGroup(
                choices=options["medal_types"],
                value=options["medal_types"],
                label="Medal Type",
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
