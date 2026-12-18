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

        analytic_outputs: list[Any] = []
        analytic_updaters: list[tuple[int, Any]] = []

        with gr.Tabs():
            with gr.Tab("Overview"):
                outs, fn = overview.build()
                analytic_outputs.extend(outs)
                analytic_updaters.append((len(outs), fn))

            with gr.Tab("Global Analysis"):
                outs, fn = global_analysis.build()
                analytic_outputs.extend(outs)
                analytic_updaters.append((len(outs), fn))

            with gr.Tab("Athletes"):
                outs, fn = athletes.build()
                analytic_outputs.extend(outs)
                analytic_updaters.append((len(outs), fn))

            with gr.Tab("Competition"):
                outs, fn = competition.build()
                analytic_outputs.extend(outs)
                analytic_updaters.append((len(outs), fn))

            with gr.Tab("AI Prediction"):
                ml_tab.build(
                    sport_choices=options["sports"],
                    noc_choices=options["nocs"],
                )

        def _propagate_filters(
            nocs: list[str] | None,
            sports: list[str] | None,
            medal_types: list[str] | None,
        ) -> tuple[Any, ...]:
            filters = normalize_filters(nocs, sports, medal_types)
            results: list[Any] = []
            for _, updater in analytic_updaters:
                results.extend(updater(filters))
            return tuple(results)

        filter_inputs = [noc_filter, sport_filter, medal_filter]
        for ctrl in filter_inputs:
            ctrl.change(
                fn=_propagate_filters,
                inputs=filter_inputs,
                outputs=analytic_outputs,
            )

        demo.load(
            fn=_propagate_filters,
            inputs=filter_inputs,
            outputs=analytic_outputs,
        )

    return demo


demo = create_app()

if __name__ == "__main__":
    demo.launch()
