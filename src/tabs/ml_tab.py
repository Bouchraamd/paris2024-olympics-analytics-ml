"""AI Prediction tab: calibrated NOC x Sport medal probability explorer & MLOps view."""

from __future__ import annotations

import html
import time
from typing import Any

import gradio as gr
import pandas as pd
import plotly.graph_objects as go

from src.ml.config import SCOPE_DISCLAIMER
from src.ml.predict import load_model_bundle, predict_with_explanation
from src.ml.regression import load_regression_bundle, predict_expected_medals
from src.monitoring.wandb_logger import WandbInferenceLogger


_INFERENCE_LOGGER = WandbInferenceLogger()


def _load_ui_context() -> dict[str, Any]:
    """Load bundle lookups and evaluation metrics cleanly for the ML tab."""
    bundle, source = load_model_bundle(auto_train_if_missing=True)
    reg_bundle, reg_source = load_regression_bundle(auto_train_if_missing=True)
    return {
        "noc_meta": bundle.get("noc_meta", {}),
        "pair_defaults": bundle.get("pair_defaults", {}),
        "report": bundle.get("report", {}),
        "selected_model_name": bundle.get("selected_model_name", "logistic_regression"),
        "threshold": float(bundle.get("threshold", 0.26)),
        "model_source": source,
        "reg_report": reg_bundle.get("report", {}),
        "reg_selected_model": reg_bundle.get("selected_model_name", "hist_gradient_boosting_poisson"),
        "reg_source": reg_source,
    }


def _build_explanation_chart(explanation: dict[str, float], unit: str, prob: float) -> go.Figure:
    """Create a horizontal bar chart of local feature contributions."""
    items = sorted(explanation.items(), key=lambda x: abs(x[1]))
    labels = [k for k, _ in items]
    values = [v for _, v in items]
    colors = ["#0085C7" if v >= 0 else "#DF0024" for v in values]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker_color=colors,
            text=[f"{v:+.3f}" for v in values],
            textposition="outside",
        )
    )
    fig.add_vline(x=0.0, line_width=1, line_color="#64748b")
    fig.update_layout(
        title=f"Local Feature Contributions ({unit}) — P(Medal) = {prob:.1%}",
        xaxis_title="Contribution to Medal Log-Odds (+ increases medal likelihood)",
        yaxis_title="Pre-Event Feature",
        height=340,
        margin=dict(l=140, r=40, t=50, b=40),
        template="plotly_white",
    )
    return fig


def _build_comparison_table(report: dict[str, Any]) -> pd.DataFrame:
    """Format Dummy, LogisticRegression, and HistGradientBoosting evaluation rows."""
    cv_models = report.get("primary_cv", {}).get("models", {})
    ho_models = report.get("holdout_evaluation", {}).get("models", {})
    ab_models = report.get("ablation_n_unique_events_entered", {}).get("cv", {}).get("models", {})
    st_models = report.get("discipline_stress_test", {}).get("models", {})

    rows: list[dict[str, Any]] = []
    for name in ("dummy_prior", "logistic_regression", "hist_gradient_boosting"):
        cv_sum = cv_models.get(name, {}).get("fold_summary", {})
        ho_opt = ho_models.get(name, {}).get("metrics_at_cv_threshold", {})
        ab_sum = ab_models.get(name, {}).get("fold_summary", {})
        st_sum = st_models.get(name, {}).get("fold_summary", {})
        cm = ho_opt.get("confusion_matrix", {})
        rows.append(
            {
                "Model": name,
                "CV PR-AUC (Primary)": f"{cv_sum.get('pr_auc', {}).get('mean', 0):.4f} ± {cv_sum.get('pr_auc', {}).get('std', 0):.4f}",
                "Holdout PR-AUC": round(float(ho_opt.get("pr_auc", 0.0)), 4),
                "Holdout ROC-AUC": round(float(ho_opt.get("roc_auc", 0.0)), 4),
                "Holdout F1 (Thr)": f"{ho_opt.get('f1', 0.0):.4f} ({ho_opt.get('threshold', 0.5)})",
                "Holdout Brier": round(float(ho_opt.get("brier_score", 0.0)), 4),
                "Holdout Log-Loss": round(float(ho_opt.get("log_loss", 0.0)), 4),
                "Holdout CM (TN/FP/FN/TP)": f"{cm.get('tn', 0)}/{cm.get('fp', 0)}/{cm.get('fn', 0)}/{cm.get('tp', 0)}",
                "Ablation CV PR-AUC (+events)": round(float(ab_sum.get("pr_auc", {}).get("mean", 0.0)), 4),
                "Discipline Stress PR-AUC": round(float(st_sum.get("pr_auc", {}).get("mean", 0.0)), 4),
            }
        )
    return pd.DataFrame(rows)


def _build_regression_table(reg_report: dict[str, Any]) -> pd.DataFrame:
    """Format count-regression CV and holdout comparison rows."""
    cv_models = reg_report.get("primary_cv", {}).get("models", {})
    ho_models = reg_report.get("holdout_evaluation", {}).get("models", {})
    rows: list[dict[str, Any]] = []
    for name in ("dummy_mean", "poisson_regressor", "hist_gradient_boosting_poisson"):
        cv_sum = cv_models.get(name, {}).get("fold_summary", {})
        ho_m = ho_models.get(name, {}).get("metrics", {})
        rows.append(
            {
                "Model": name,
                "CV Poisson Deviance": f"{cv_sum.get('poisson_deviance', {}).get('mean', 0):.4f} ± {cv_sum.get('poisson_deviance', {}).get('std', 0):.4f}",
                "CV MAE": f"{cv_sum.get('mae', {}).get('mean', 0):.4f} ± {cv_sum.get('mae', {}).get('std', 0):.4f}",
                "Holdout Poisson Deviance": round(float(ho_m.get("poisson_deviance", 0.0)), 4),
                "Holdout MAE": round(float(ho_m.get("mae", 0.0)), 4),
                "Holdout RMSE": round(float(ho_m.get("rmse", 0.0)), 4),
                "Holdout Spearman": round(float(ho_m.get("spearman_rho", 0.0)), 4),
            }
        )
    return pd.DataFrame(rows)


def _build_calibration_chart(report: dict[str, Any]) -> go.Figure:
    """Plot holdout calibration reliability curves vs the ideal diagonal."""
    ho_models = report.get("holdout_evaluation", {}).get("models", {})
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[0.0, 1.0],
            y=[0.0, 1.0],
            mode="lines",
            name="Perfect Calibration",
            line=dict(dash="dash", color="#64748b"),
        )
    )
    palette = {
        "logistic_regression": "#0085C7",
        "hist_gradient_boosting": "#009F3D",
        "dummy_prior": "#94a3b8",
    }
    for name in ("logistic_regression", "hist_gradient_boosting", "dummy_prior"):
        curve = ho_models.get(name, {}).get("metrics_at_cv_threshold", {}).get("calibration_curve", {})
        px = curve.get("prob_pred", [])
        py = curve.get("prob_true", [])
        if px and py:
            fig.add_trace(
                go.Scatter(
                    x=px,
                    y=py,
                    mode="lines+markers",
                    name=name,
                    line=dict(color=palette.get(name, "#334155"), width=2),
                )
            )
    fig.update_layout(
        title="Holdout Calibration Curve (39 Unseen NOCs, n = 403)",
        xaxis_title="Mean Predicted Probability",
        yaxis_title="Observed Empirical Medal Rate",
        xaxis=dict(range=[0, 1]),
        yaxis=dict(range=[0, 1]),
        height=340,
        template="plotly_white",
    )
    return fig


def _build_global_importance_chart(report: dict[str, Any]) -> go.Figure:
    """Plot holdout Permutation Importance & correlated size-block drop."""
    expl = report.get("explainability", {})
    perm = expl.get("permutation_importance_holdout_pr_auc", {})
    block = expl.get("correlated_size_block_permutation", {})

    labels = list(perm.keys())
    means = [float(perm[k]["mean_pr_auc_drop"]) for k in labels]
    stds = [float(perm[k]["std_pr_auc_drop"]) for k in labels]
    if block:
        labels.insert(0, "BLOCK: all_3_size_features")
        means.insert(0, float(block.get("mean_pr_auc_drop", 0.0)))
        stds.insert(0, float(block.get("std_pr_auc_drop", 0.0)))

    fig = go.Figure(
        go.Bar(
            x=list(reversed(means)),
            y=list(reversed(labels)),
            error_x=dict(type="data", array=list(reversed(stds)), visible=True),
            orientation="h",
            marker_color=[
                "#F4C300" if lbl.startswith("BLOCK:") else "#0085C7"
                for lbl in reversed(labels)
            ],
        )
    )
    fig.update_layout(
        title="Holdout Permutation Importance (PR-AUC Drop, HGB) + Correlated Size Block",
        xaxis_title="Mean PR-AUC Drop when Permuted (±1 SD, 20 repeats)",
        yaxis_title="Feature / Correlated Block",
        height=340,
        margin=dict(l=175, r=30, t=50, b=40),
        template="plotly_white",
    )
    return fig


def build(sport_choices: list[str], noc_choices: list[str]) -> None:
    """Build the AI Prediction tab UI wired to the trained Milestone 3B pipeline."""
    ctx = _load_ui_context()
    noc_meta = ctx["noc_meta"]
    pair_defaults = ctx["pair_defaults"]
    report = ctx["report"]
    reg_report = ctx["reg_report"]
    reg_selected = ctx["reg_selected_model"]
    selected_default = ctx["selected_model_name"]

    continent_choices = [
        "Europe",
        "Asia",
        "North America",
        "Africa",
        "South America",
        "Oceania",
        "Unmapped",
    ]
    default_noc = "FRA" if "FRA" in noc_choices else (noc_choices[0] if noc_choices else "USA")
    default_sport = "Swimming" if "Swimming" in sport_choices else (sport_choices[0] if sport_choices else "Athletics")
    init_vals = pair_defaults.get(
        (default_noc, default_sport),
        {
            "discipline": default_sport,
            "continent": noc_meta.get(default_noc, {}).get("continent", "Europe"),
            "is_host": 1 if default_noc == "FRA" else 0,
            "n_athletes": 10,
            "noc_total_athletes": noc_meta.get(default_noc, {}).get("noc_total_athletes", 50),
            "noc_n_sports": noc_meta.get(default_noc, {}).get("noc_n_sports", 10),
            "pct_female": 0.5,
            "mean_age": 26.0,
            "std_age": 3.5,
        },
    )

    def _load_preset(noc_code: str, discipline: str) -> tuple[Any, ...]:
        meta = noc_meta.get(noc_code, {})
        pair = pair_defaults.get((noc_code, discipline))
        if pair is not None:
            note = (
                f"Loaded actual Paris 2024 pre-Games roster for **{noc_code} × {discipline}** "
                "(Note: `country_code` is NOT passed to the model; only delegation size & demographic features are used)."
            )
            return (
                discipline,
                pair["continent"],
                bool(pair["is_host"]),
                pair["n_athletes"],
                pair["noc_total_athletes"],
                pair["noc_n_sports"],
                pair["pct_female"],
                pair["mean_age"],
                pair["std_age"],
                note,
            )
        note = (
            f"**{noc_code}** did not enter **{discipline}** at Paris 2024; populated NOC-level "
            "context (`noc_total_athletes`, `noc_n_sports`, `continent`) for a counterfactual what-if scenario."
        )
        return (
            discipline,
            meta.get("continent", "Unmapped"),
            bool(meta.get("is_host", 0)),
            2,
            meta.get("noc_total_athletes", 10),
            meta.get("noc_n_sports", 3),
            0.5,
            26.0,
            2.5,
            note,
        )

    def _run_inference(
        discipline: str,
        continent: str,
        is_host: bool,
        n_athletes: float,
        noc_total_athletes: float,
        noc_n_sports: float,
        pct_female: float,
        mean_age: float,
        std_age: float,
        model_choice: str,
        feedback: str,
    ) -> tuple[str, float | None, float | None, go.Figure, dict[str, float], str]:
        inputs = {
            "discipline": discipline,
            "continent": continent,
            "is_host": int(bool(is_host)),
            "n_athletes": int(n_athletes),
            "noc_total_athletes": int(noc_total_athletes),
            "noc_n_sports": int(noc_n_sports),
            "pct_female": float(pct_female),
            "mean_age": float(mean_age),
            "std_age": float(std_age),
        }
        t0 = time.perf_counter()
        try:
            result = predict_with_explanation(inputs, model_choice=model_choice)
            reg_result = predict_expected_medals(inputs, auto_train_if_missing=True)
        except ValueError as exc:
            err_html = (
                "<div style='padding:12px;border-radius:8px;background:#fef2f2;"
                "border:1px solid #ef4444;color:#991b1b;'>"
                f"<strong>Invalid Scenario Input:</strong> {html.escape(str(exc))}</div>"
            )
            return err_html, None, None, go.Figure(), {}, f"Validation error: `{exc}`"
        latency_ms = (time.perf_counter() - t0) * 1000.0

        logged_online = _INFERENCE_LOGGER.log_query(
            inputs={**inputs, "model_choice": result.model_name},
            prediction=result.prediction,
            confidence=result.probability,
            latency_ms=latency_ms,
            feedback=feedback,
        )

        badge_bg = "#ecfdf5" if result.predicted_class == 1 else "#f8fafc"
        badge_border = "#10b981" if result.predicted_class == 1 else "#cbd5e1"
        summary_html = (
            f"<div style='padding:14px;border-radius:10px;background:{badge_bg};"
            f"border:1px solid {badge_border};'>"
            f"<div style='font-size:0.85rem;color:#475569;'>Predicted Delegation Outcome "
            f"(Threshold ≥ {result.threshold:.2f})</div>"
            f"<div style='font-size:1.35rem;font-weight:700;color:#0f172a;margin:4px 0;'>"
            f"{html.escape(result.prediction)}</div>"
            f"<div style='font-size:1rem;color:#1e293b;'>Calibrated Medal Probability: "
            f"<strong>{result.probability:.1%}</strong> &nbsp;|&nbsp; "
            f"Expected Medal Count: <strong>{reg_result.expected_medals:.2f}</strong> "
            f"<span style='font-size:0.85rem;color:#475569;'>(estimated expected value; may be fractional)</span></div>"
            f"<div style='font-size:0.85rem;color:#334155;margin-top:4px;'>"
            f"Classifier: <code>{html.escape(result.model_name)}</code> &nbsp;|&nbsp; "
            f"Regressor: <code>{html.escape(reg_result.model_name)}</code></div>"
            f"<div style='font-size:0.8rem;color:#64748b;margin-top:8px;'>"
            f"{html.escape(result.scope_disclaimer)}</div>"
            "</div>"
        )
        fig = _build_explanation_chart(
            result.explanation, result.explanation_unit, result.probability
        )
        status_note = (
            f"Source: `{result.model_source}` | Latency: `{latency_ms:.2f} ms` | "
            f"W&B telemetry: `{'online' if logged_online else 'local fallback'}`"
        )
        return (
            summary_html,
            result.probability,
            round(reg_result.expected_medals, 2),
            fig,
            result.explanation,
            status_note,
        )

    gr.Markdown(
        "### NOC × Sport Delegation Medal Classifier (Paris 2024)\n"
        f"{SCOPE_DISCLAIMER}"
    )

    with gr.Accordion("Optional: Populate Inputs from a Paris 2024 NOC × Sport Delegation", open=True):
        with gr.Row():
            preset_noc = gr.Dropdown(
                choices=noc_choices,
                value=default_noc,
                label="Preset NOC (Lookup Only — Excluded from Model Features)",
            )
            preset_sport = gr.Dropdown(
                choices=sport_choices,
                value=default_sport,
                label="Preset Sport",
            )
            load_preset_btn = gr.Button("Load Delegation Pre-Event Features")
        preset_note = gr.Markdown(
            f"Initial values populated for **{default_noc} × {default_sport}** (`country_code` excluded from model)."
        )

    with gr.Row():
        with gr.Column(scale=1):
            discipline_in = gr.Dropdown(
                choices=sport_choices, value=init_vals["discipline"], label="Sport / Discipline"
            )
            continent_in = gr.Dropdown(
                choices=continent_choices, value=init_vals["continent"], label="Continent"
            )
            is_host_in = gr.Checkbox(value=bool(init_vals["is_host"]), label="Host Nation (FRA)")
            n_ath_in = gr.Slider(
                1, 125, value=int(init_vals["n_athletes"]), step=1, label="Delegation Athletes in Sport (`n_athletes`)"
            )
            noc_tot_in = gr.Slider(
                1, 650, value=int(init_vals["noc_total_athletes"]), step=1, label="Total NOC Athletes (`noc_total_athletes`)"
            )
            noc_sports_in = gr.Slider(
                1, 45, value=int(init_vals["noc_n_sports"]), step=1, label="Sports Entered by NOC (`noc_n_sports`)"
            )
            pct_fem_in = gr.Slider(
                0.0, 1.0, value=float(init_vals["pct_female"]), step=0.05, label="Female Athlete Share (`pct_female`)"
            )
            mean_age_in = gr.Slider(
                14.0, 55.0, value=float(init_vals["mean_age"]), step=0.5, label="Mean Age in 2024 (`mean_age`)"
            )
            std_age_in = gr.Slider(
                0.0, 15.0, value=float(init_vals["std_age"]), step=0.5, label="Age Std Dev (`std_age`)"
            )
            model_choice_in = gr.Radio(
                choices=["logistic_regression", "hist_gradient_boosting"],
                value=selected_default,
                label="Model (LogisticRegression won 5-fold CV; HGB provides TreeSHAP comparison)",
            )
            feedback_in = gr.Radio(
                choices=["none", "helpful", "needs_improvement"],
                value="none",
                label="Query Feedback",
            )
            predict_btn = gr.Button("Estimate Medal Probability", variant="primary")

        with gr.Column(scale=1):
            summary_out = gr.HTML(label="Prediction Summary")
            with gr.Row():
                prob_out = gr.Number(label="Calibrated P(Won >= 1 Medal)", interactive=False)
                expected_medals_out = gr.Number(
                    label="Expected Medal Count (Estimated, Fractional)",
                    precision=2,
                    interactive=False,
                )
            expl_plot_out = gr.Plot(label="Local Explanation")
            expl_json_out = gr.JSON(label="Aggregated Feature Contributions")
            status_out = gr.Markdown()

    with gr.Accordion("Model Validation, Calibration & Global Explainability (80/20 Country-Grouped Split)", open=False):
        ds_val = report.get("dataset_validation", {})
        gr.Markdown(
            f"- **Dataset:** `{ds_val.get('n_rows', 2059):,}` participating `(NOC, Sport)` delegations "
            f"(`{ds_val.get('n_positive', 490)}` medal-winning = `{ds_val.get('positive_rate', 0.238):.2%}`, "
            f"`{ds_val.get('n_nocs', 206)}` NOCs, `{ds_val.get('n_disciplines', 45)}` sports, "
            f"`{ds_val.get('total_medals_covered', 1044):,}` medals from `medals.csv`).\n"
            "- **Validation:** 80/20 country-grouped holdout (`167` train NOCs / `39` holdout NOCs, zero overlap) + "
            "5-fold `StratifiedGroupKFold(groups=country_code)` + separate `discipline`-grouped stress test.\n"
            "- **Note on correlated features:** `n_athletes`, `noc_total_athletes`, and `noc_n_sports` are collinear; "
            "feature importance reflects associative contribution, not causal effect."
        )
        gr.DataFrame(value=_build_comparison_table(report), interactive=False)
        gr.Markdown(
            f"**Count Regression Comparison (Target: `n_medals`, Selected on CV: `{reg_selected}`):** "
            f"{reg_report.get('distribution_notes', '')}"
        )
        gr.DataFrame(value=_build_regression_table(reg_report), interactive=False)
        with gr.Row():
            gr.Plot(value=_build_calibration_chart(report))
            gr.Plot(value=_build_global_importance_chart(report))

    load_preset_btn.click(
        fn=_load_preset,
        inputs=[preset_noc, preset_sport],
        outputs=[
            discipline_in,
            continent_in,
            is_host_in,
            n_ath_in,
            noc_tot_in,
            noc_sports_in,
            pct_fem_in,
            mean_age_in,
            std_age_in,
            preset_note,
        ],
    )

    predict_btn.click(
        fn=_run_inference,
        inputs=[
            discipline_in,
            continent_in,
            is_host_in,
            n_ath_in,
            noc_tot_in,
            noc_sports_in,
            pct_fem_in,
            mean_age_in,
            std_age_in,
            model_choice_in,
            feedback_in,
        ],
        outputs=[
            summary_out,
            prob_out,
            expected_medals_out,
            expl_plot_out,
            expl_json_out,
            status_out,
        ],
    )
