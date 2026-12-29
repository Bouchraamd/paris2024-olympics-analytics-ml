"""AI Prediction tab: calibrated NOC x Sport medal probability explorer & MLOps view."""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP
import html
import time
from typing import Any

import gradio as gr
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.ml.config import PRIMARY_FEATURES, SCOPE_DISCLAIMER
from src.ml.features import get_sport_event_counts
from src.ml.predict import _validate_and_frame_inputs, load_model_bundle, predict_with_explanation
from src.ml.regression import REGRESSION_MODELS, load_regression_bundle, predict_expected_medals
from src.monitoring.wandb_logger import WandbInferenceLogger
from src.tabs.ui_theme import PALETTE, apply_editorial_layout
from src.tabs.visual_assets import render_flag_svg, render_sport_icon_svg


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


_FEATURE_DISPLAY_LABELS: dict[str, str] = {
    "discipline": "Sport / Discipline",
    "continent": "Continent",
    "is_host": "Host Nation (France)",
    "sport_n_events": "Events in This Sport",
    "n_athletes": "Athletes in This Sport",
    "noc_total_athletes": "Total Country Delegation",
    "noc_n_sports": "Sports Entered by Country",
    "pct_female": "Share of Female Athletes",
    "mean_age": "Average Athlete Age",
    "std_age": "Age Spread (Std Dev)",
}


def _build_explanation_chart(
    explanation: dict[str, float],
    unit: str,
    title_metric: str,
) -> go.Figure:
    """Create a horizontal bar chart of local feature contributions."""
    items = sorted(explanation.items(), key=lambda x: abs(x[1]))
    labels = [_FEATURE_DISPLAY_LABELS.get(k, k) for k, _ in items]
    values = [v for _, v in items]
    colors = ["#0085C7" if v >= 0 else "#DF0024" for v in values]

    min_v = min([0.0, *values])
    max_v = max([0.0, *values])
    span = max(max_v - min_v, 0.4)
    right_pad = 0.24 * span
    left_pad = max(0.24 * span, 0.34 * span if min_v < 0 else 0.12 * span)

    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker_color=colors,
            text=[f"{v:+.3f}" for v in values],
            textposition="outside",
            cliponaxis=False,
        )
    )
    fig.add_vline(x=0.0, line_width=1, line_color="#64748b")
    short_unit = unit.split(" (", 1)[0].strip() if unit else "Feature contribution"
    axis_label = (
        "Log-odds (+ higher, − lower)"
        if "log-odds" in short_unit.lower()
        else "TreeSHAP (+ higher, − lower)"
        if "treeshap" in short_unit.lower()
        else "Contribution (+ higher, − lower)"
    )
    fig.update_layout(
        title=f"Factors Pushing {title_metric}",
        xaxis_title=axis_label,
        yaxis_title="",
    )
    apply_editorial_layout(
        fig,
        height=370,
        show_legend=False,
        margin={"l": 195, "r": 42, "t": 62, "b": 54},
    )
    fig.update_xaxes(range=[min_v - left_pad, max_v + right_pad])
    return fig


def _build_sensitivity_chart(
    inputs: dict[str, Any],
    model_choice: str,
) -> go.Figure:
    """Plot how predicted probability and expected count scale across delegation sizes."""
    bundle, _ = load_model_bundle(auto_train_if_missing=True)
    reg_bundle, _ = load_regression_bundle(auto_train_if_missing=True)

    chosen = model_choice or bundle.get("selected_model_name", "logistic_regression")
    if chosen == "hist_gradient_boosting":
        clf = bundle.get("serving_hgb_calibrated") or bundle["selected_model"]
    else:
        clf = bundle.get("serving_logreg") or bundle["selected_model"]
    reg = reg_bundle["selected_model"]

    cur_n = max(1, int(inputs["n_athletes"]))
    cur_tot = max(cur_n, int(inputs["noc_total_athletes"]))
    max_sweep = max(60, min(125, cur_n + 20))
    grid = sorted({1, 2, 4, 8, 12, 18, 25, 35, 50, max_sweep, cur_n})

    rows = []
    for n_val in grid:
        row_in = {
            **inputs,
            "n_athletes": n_val,
            "noc_total_athletes": max(cur_tot, n_val),
            "std_age": 0.0 if n_val == 1 else float(inputs["std_age"]),
        }
        rows.append(_validate_and_frame_inputs(row_in, sport_event_counts=bundle.get("sport_event_counts")))
    sweep_df = pd.concat(rows, ignore_index=True)[list(PRIMARY_FEATURES)]

    probs_pct = [float(p) * 100.0 for p in clf.predict_proba(sweep_df)[:, 1]]
    exp_counts = [max(0.0, float(c)) for c in reg.predict(sweep_df)]

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Scatter(
            x=grid,
            y=probs_pct,
            mode="lines+markers",
            name="Medal Chance (%)",
            line={"color": PALETTE["teal"], "width": 2.5},
            marker={"size": 6},
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=grid,
            y=exp_counts,
            mode="lines+markers",
            name="Expected Medals",
            line={"color": PALETTE["gold"], "width": 2.2, "dash": "dash"},
            marker={"size": 6, "symbol": "diamond"},
        ),
        secondary_y=True,
    )
    fig.add_vline(
        x=cur_n,
        line_width=1.5,
        line_dash="dot",
        line_color=PALETTE["navy"],
        annotation_text=f"Current: {cur_n}",
        annotation_position="bottom left" if cur_n >= max_sweep * 0.55 else "bottom right",
    )
    fig.update_layout(
        title=f"Sensitivity to Sport Delegation Size ({inputs['discipline']})",
        xaxis_title="Athletes Entered in This Sport (n_athletes)",
    )
    fig.update_yaxes(title_text="Medal Chance (%)", range=[0, 105], secondary_y=False)
    fig.update_yaxes(title_text="Expected Medals", secondary_y=True)
    return apply_editorial_layout(
        fig,
        height=340,
        legend_position="top",
        margin={"t": 92, "l": 56, "r": 56, "b": 48},
    )


def _build_subgroup_table(report: dict[str, Any], model_name: str) -> pd.DataFrame:
    """Format out-of-fold subgroup performance by continent and sport pool size."""
    subgroups = report.get("oof_subgroup_metrics", {}).get(model_name, {})
    rows: list[dict[str, Any]] = []
    for dim_label, key in (("Continent", "by_continent"), ("Sport Pool", "by_sport_pool")):
        for item in subgroups.get(key, []):
            rows.append(
                {
                    "Slice Dimension": dim_label,
                    "Subgroup": item.get("subgroup", ""),
                    "Delegations": item.get("n_rows", 0),
                    "Medalling": item.get("n_pos", 0),
                    "Medal Rate": f"{item.get('pos_rate', 0.0):.1%}",
                    "OOF PR-AUC": item["pr_auc"] if item.get("pr_auc") is not None else "N/A",
                    "OOF ROC-AUC": item["roc_auc"] if item.get("roc_auc") is not None else "N/A",
                    "OOF Brier": item.get("brier_score", 0.0),
                    "OOF F1": item.get("f1", 0.0),
                }
            )
    return pd.DataFrame(rows)


def _build_residual_tables(reg_report: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Format country-grouped OOF overperformers and underperformers."""
    audit = reg_report.get("oof_residual_audit", {})
    over_rows = [
        {
            "NOC": f"{r['country']} ({r['country_code']})",
            "Sport": r["discipline"],
            "Athletes": r["n_athletes"],
            "Actual": r["actual_medals"],
            "Expected (OOF)": r["oof_expected_medals"],
            "Residual (+/-)": f"{r['residual']:+.2f}",
        }
        for r in audit.get("top_delegation_overperformers", [])
    ]
    noc_rows = [
        {
            "NOC": f"{r['country']} ({r['country_code']})",
            "Continent": r["continent"],
            "Sports": r["n_sports"],
            "Actual Total": r["actual_medals"],
            "Expected (OOF)": r["oof_expected_medals"],
            "Net Residual": f"{r['net_residual']:+.2f}",
        }
        for r in (
            audit.get("top_noc_overperformers", [])[:5]
            + audit.get("top_noc_underperformers", [])[:5]
        )
    ]
    return pd.DataFrame(over_rows), pd.DataFrame(noc_rows)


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
    for name in REGRESSION_MODELS:
        if name not in cv_models:
            continue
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
        title="Holdout Permutation Importance (PR-AUC Drop)",
        xaxis_title="Mean PR-AUC Drop when Permuted (±1 SD, 20 repeats)",
        yaxis_title="Feature / Correlated Block",
        height=340,
        margin=dict(l=175, r=30, t=50, b=40),
        template="plotly_white",
    )
    return fig


def round_expected_medals_half_up(expected_medals: float) -> int:
    """Round a non-negative expected medal count to the nearest integer using half-up rounding."""
    clamped = max(0.0, float(expected_medals))
    return int(Decimal(str(clamped)).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def format_prediction_summary_html(
    result: Any,
    reg_result: Any,
    discipline: str | None = None,
    render_seq: int | None = None,
) -> str:
    """Render the plain-language prediction summary distinguishing probability and expected count."""
    badge_bg = "#ecfdf5" if result.predicted_class == 1 else "#f8fafc"
    badge_border = "#10b981" if result.predicted_class == 1 else "#cbd5e1"
    friendly_outcome = (
        "Likely to win at least one medal"
        if result.predicted_class == 1
        else "Unlikely to win a medal"
    )
    rounded_medals = round_expected_medals_half_up(reg_result.expected_medals)
    divergence_note = ""
    if result.predicted_class == 0 and rounded_medals >= 1:
        divergence_note = (
            " (Note: the probability model is below the medal threshold, while the count model's "
            "expected value rounds up due to positive skew among larger delegations.)"
        )
    elif result.predicted_class == 1 and rounded_medals == 0:
        divergence_note = (
            " (Note: the delegation clears the probability threshold for winning >=1 medal, "
            "though its fractional expected tally rounds below 1.)"
        )
    outcome_icon = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" width="15" height="15" '
        'fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" '
        'aria-hidden="true" style="display:inline-block;vertical-align:-2px;margin-right:5px;">'
        '<path d="M4 19.5h16"/><path d="M6.5 16v-4.5M11.5 16V8.5M16.5 16v-6"/></svg>'
    )
    neutral_medal_svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 36" width="32" height="36" '
        'aria-hidden="true" style="display:block;">'
        '<path d="M11 2h4.2L16 9.5h-3.4L11 2z" fill="#001432"/>'
        '<path d="M16.8 2H21l-1.6 7.5H16L16.8 2z" fill="#006A63"/>'
        '<circle cx="16" cy="22.5" r="10.5" fill="#F5F3F0" stroke="#001432" stroke-width="1.6"/>'
        '<circle cx="16" cy="22.5" r="7.2" fill="none" stroke="#006A63" stroke-width="1.3"/>'
        '<circle cx="16" cy="22.5" r="2.6" fill="#B58516"/>'
        '</svg>'
    )
    seq_attr = f' data-prediction-seq="{int(render_seq)}"' if render_seq is not None else ""
    sport_badge = (
        f" · {render_sport_icon_svg(discipline, size=14)} <strong>{html.escape(discipline)}</strong>"
        if discipline
        else ""
    )
    prob_range_text = ""
    if getattr(result, "prob_low", None) is not None and getattr(result, "prob_high", None) is not None:
        prob_range_text = f" <span style='font-size:0.85rem;color:#475569;'>(5-fold range: {result.prob_low:.1%}–{result.prob_high:.1%})</span>"

    interval_text = ""
    interval_hi = getattr(reg_result, "interval_high", 0.0)
    interval_lo = getattr(reg_result, "interval_low", 0.0)
    interval_lvl = getattr(reg_result, "interval_level", 0.80)
    if interval_hi > 0.0:
        interval_text = (
            f" · <strong>{interval_lvl:.0%} conformal interval:</strong> "
            f"[{interval_lo:.2f}, {interval_hi:.2f}]"
        )

    return (
        f"<div{seq_attr} style='padding:14px;border-radius:10px;background:{badge_bg};"
        f"border:1px solid {badge_border};'>"
        f"<div style='display:flex;align-items:flex-start;justify-content:space-between;gap:12px;'>"
        f"<div style='min-width:0;flex:1;'>"
        f"<div style='font-size:0.85rem;color:#475569;'>{outcome_icon}Estimated Paris 2024 Delegation Outcome{sport_badge}</div>"
        f"<div style='font-size:1.35rem;font-weight:700;color:#0f172a;margin:4px 0;'>"
        f"{html.escape(friendly_outcome)}</div>"
        f"<div style='font-size:1rem;color:#1e293b;'>"
        f"Chance of winning at least one medal: <strong>{result.probability:.1%}</strong>{prob_range_text}"
        f" &nbsp;|&nbsp; "
        f"Estimated medals: <strong>about {rounded_medals}</strong></div>"
        f"</div>"
        f"<span class='prediction-medal-badge' aria-hidden='true'>{neutral_medal_svg}</span>"
        f"</div>"
        f"<div style='font-size:0.84rem;color:#334155;margin-top:6px;'>"
        f"Model estimate: <strong>{reg_result.expected_medals:.2f}</strong> medals on average{interval_text}. "
        f"Actual medal counts are whole numbers; this is an estimate, not a guaranteed tally. "
        f"(<em>\"About {rounded_medals}\"</em> is a rounded presentation of the precise {reg_result.expected_medals:.2f} model output.)</div>"
        f"<div style='font-size:0.82rem;color:#475569;margin-top:4px;'>"
        f"Separate from the count, the medal probability answers whether the delegation wins at least one medal.{html.escape(divergence_note)}</div>"
        f"<div style='font-size:0.78rem;color:#64748b;margin-top:6px;'>"
        f"Probability model: <code>{html.escape(result.model_name)}</code> · "
        f"Count model: <code>{html.escape(reg_result.model_name)}</code></div>"
        f"<div style='font-size:0.8rem;color:#64748b;margin-top:6px;'>"
        f"{html.escape(result.scope_disclaimer)}</div>"
        "</div>"
    )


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
    sport_event_counts = get_sport_event_counts()
    init_vals = pair_defaults.get(
        (default_noc, default_sport),
        {
            "discipline": default_sport,
            "continent": noc_meta.get(default_noc, {}).get("continent", "Europe"),
            "is_host": 1 if default_noc == "FRA" else 0,
            "sport_n_events": sport_event_counts.get(default_sport, 10),
            "n_athletes": min(10, max(1, int(noc_meta.get(default_noc, {}).get("noc_total_athletes", 50)))),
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
        flag_svg = render_flag_svg(noc_code)
        sport_svg = render_sport_icon_svg(discipline, size=15)
        n_events_val = int(sport_event_counts.get(discipline, 1))
        if pair is not None:
            note = (
                f"<div style='font-size:13px;color:#334155;'>"
                f"Loaded actual Paris 2024 pre-Games roster details for {flag_svg} "
                f"<strong>{html.escape(noc_code)}</strong> × {sport_svg} <strong>{html.escape(discipline)}</strong> "
                "(Country identity is used only for this lookup and is never passed to the model)."
                "</div>"
            )
            return (
                discipline,
                pair["continent"],
                bool(pair["is_host"]),
                int(pair.get("sport_n_events", n_events_val)),
                pair["n_athletes"],
                pair["noc_total_athletes"],
                pair["noc_n_sports"],
                pair["pct_female"],
                pair["mean_age"],
                pair["std_age"],
                note,
            )
        noc_tot = max(1, int(meta.get("noc_total_athletes", 10)))
        fallback_n_ath = min(2, noc_tot)
        fallback_std = 0.0 if fallback_n_ath == 1 else 2.5
        note = (
            f"<div style='font-size:13px;color:#334155;'>"
            f"{flag_svg} <strong>{html.escape(noc_code)}</strong> did not enter "
            f"{sport_svg} <strong>{html.escape(discipline)}</strong> at Paris 2024; populated country-level "
            "context for a hypothetical scenario."
            "</div>"
        )
        return (
            discipline,
            meta.get("continent", "Unmapped"),
            bool(meta.get("is_host", 0)),
            n_events_val,
            fallback_n_ath,
            noc_tot,
            meta.get("noc_n_sports", 3),
            0.5,
            26.0,
            fallback_std,
            note,
        )

    def _run_inference(
        discipline: str,
        continent: str,
        is_host: bool,
        sport_n_events: float,
        n_athletes: float,
        noc_total_athletes: float,
        noc_n_sports: float,
        pct_female: float,
        mean_age: float,
        std_age: float,
        model_choice: str,
        explain_target: str,
        feedback: str,
    ) -> tuple[str, float | None, float | None, go.Figure, go.Figure, dict[str, Any], str]:
        effective_std_age = 0.0 if int(n_athletes) == 1 else float(std_age)
        inputs = {
            "discipline": discipline,
            "continent": continent,
            "is_host": int(bool(is_host)),
            "sport_n_events": int(sport_n_events) if sport_n_events else sport_event_counts.get(discipline, 1),
            "n_athletes": int(n_athletes),
            "noc_total_athletes": int(noc_total_athletes),
            "noc_n_sports": int(noc_n_sports),
            "pct_female": float(pct_female),
            "mean_age": float(mean_age),
            "std_age": effective_std_age,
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
            return err_html, None, None, go.Figure(), go.Figure(), {}, f"Validation error: `{exc}`"
        latency_ms = (time.perf_counter() - t0) * 1000.0

        logged_online = _INFERENCE_LOGGER.log_query(
            inputs={**inputs, "model_choice": result.model_name},
            prediction=result.prediction,
            confidence=result.probability,
            latency_ms=latency_ms,
            feedback=feedback,
            expected_medals=reg_result.expected_medals,
            regression_model=reg_result.model_name,
        )

        summary_html = format_prediction_summary_html(
            result,
            reg_result,
            discipline=discipline,
            render_seq=int(time.monotonic_ns()),
        )
        if explain_target == "count" and reg_result.explanation:
            active_expl = reg_result.explanation
            fig = _build_explanation_chart(
                active_expl,
                reg_result.explanation_unit,
                f"Expected Count ({reg_result.expected_medals:.2f})",
            )
        else:
            active_expl = result.explanation
            fig = _build_explanation_chart(
                active_expl,
                result.explanation_unit,
                f"Medal Chances ({result.probability:.1%})",
            )
        sens_fig = _build_sensitivity_chart(inputs, model_choice=model_choice)
        std_note = " · `std_age` auto-set to `0.0` (`n_athletes=1`)" if int(n_athletes) == 1 and float(std_age) > 0 else ""
        status_note = (
            f"Probability model: `{result.model_name}` · Count model: `{reg_result.model_name}` · "
            f"Response time: `{latency_ms:.1f} ms` · "
            f"Telemetry: `{'W&B online' if logged_online else 'local fallback'}`{std_note}"
        )
        return (
            summary_html,
            result.probability,
            round(reg_result.expected_medals, 2),
            fig,
            sens_fig,
            {
                "probability_drivers": result.explanation,
                "count_drivers": reg_result.explanation,
            },
            status_note,
        )

    gr.Markdown(
        "### Paris 2024 Medal Chances & Expected Count Estimator\n"
        "Explore how a country's delegation size and athlete profile in a sport relate to winning medals at Paris 2024. "
        "*(Cross-sectional Paris 2024 estimate only — not a forecast for future Olympic Games.)*"
    )

    with gr.Accordion("Step 1 — Choose a Country & Sport Starting Point (Optional)", open=True):
        with gr.Row():
            preset_noc = gr.Dropdown(
                choices=noc_choices,
                value=default_noc,
                label="Preset Country (Lookup Only)",
                elem_classes=["country-flag-dropdown"],
            )
            preset_sport = gr.Dropdown(
                choices=sport_choices,
                value=default_sport,
                label="Preset Sport",
            )
            load_preset_btn = gr.Button("Load Delegation Details")
        preset_note = gr.HTML(
            value=(
                f"<div style='font-size:13px;color:#334155;'>"
                f"Initial values populated for {render_flag_svg(default_noc)} "
                f"<strong>{html.escape(default_noc)}</strong> × {render_sport_icon_svg(default_sport, size=15)} "
                f"<strong>{html.escape(default_sport)}</strong> "
                "(country identity is excluded from model inputs)."
                "</div>"
            )
        )

    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("#### Step 2 — Review or Adjust Delegation Details")
            discipline_in = gr.Dropdown(
                choices=sport_choices, value=init_vals["discipline"], label="Sport / Discipline"
            )
            sport_events_in = gr.Number(
                value=int(init_vals.get("sport_n_events", sport_event_counts.get(init_vals["discipline"], 1))),
                label="Events in This Sport (Pre-Games)",
                info="Official Paris 2024 medal events in this sport (auto-updated from events.csv).",
                precision=0,
                interactive=False,
            )
            continent_in = gr.Dropdown(
                choices=continent_choices, value=init_vals["continent"], label="Continent"
            )
            is_host_in = gr.Checkbox(value=bool(init_vals["is_host"]), label="Host Nation (France)")
            n_ath_in = gr.Slider(
                1, 125, value=int(init_vals["n_athletes"]), step=1, label="Athletes Entered in This Sport"
            )
            noc_tot_in = gr.Slider(
                1, 650, value=int(init_vals["noc_total_athletes"]), step=1, label="Total Athletes in Country Delegation"
            )
            noc_sports_in = gr.Slider(
                1, 45, value=int(init_vals["noc_n_sports"]), step=1, label="Sports Entered by Country"
            )
            pct_fem_in = gr.Slider(
                0.0, 1.0, value=float(init_vals["pct_female"]), step=0.05, label="Share of Female Athletes"
            )
            mean_age_in = gr.Slider(
                14.0, 55.0, value=float(init_vals["mean_age"]), step=0.5, label="Average Athlete Age (2024)"
            )
            std_age_in = gr.Slider(
                0.0, 15.0, value=float(init_vals["std_age"]), step=0.5, label="Age Spread (Standard Deviation)"
            )
            feedback_in = gr.Radio(
                choices=["none", "helpful", "needs_improvement"],
                value="none",
                label="Your Feedback (Optional)",
            )
            predict_btn = gr.Button("Estimate medal chances and count", variant="primary")

        with gr.Column(scale=1):
            gr.Markdown("#### Step 3 & 4 — Estimated Results & Key Factors")
            summary_out = gr.HTML(label="Prediction Summary")
            with gr.Row():
                prob_out = gr.Number(
                    label="Chance of winning at least one medal",
                    info="Probability estimate (0–1) for winning at least one medal",
                    interactive=False,
                )
                expected_medals_out = gr.Number(
                    label="Estimated medal count",
                    info="This is the model's average estimate. A value like 2.4 is not a guaranteed whole-number medal tally.",
                    precision=2,
                    interactive=False,
                )
            expl_target_in = gr.Radio(
                choices=[
                    ("Medal Probability Drivers", "probability"),
                    ("Expected Medal Count Drivers", "count"),
                ],
                value="probability",
                label="Factor Chart Target",
            )
            expl_plot_out = gr.Plot(label="Key Factors", show_label=False)
            sens_plot_out = gr.Plot(label="Delegation Size Sensitivity", show_label=False)
            expl_json_out = gr.JSON(label="Feature Breakdown")
            status_out = gr.Markdown()

    with gr.Accordion("Step 5 — Model Validation, Calibration & Technical Details (For Reviewers)", open=False):
        ds_val = report.get("dataset_validation", {})
        selected_pretty = (
            "LogisticRegression"
            if selected_default == "logistic_regression"
            else "HistGradientBoostingClassifier"
        )
        alt_pretty = (
            "HistGradientBoostingClassifier"
            if selected_default == "logistic_regression"
            else "LogisticRegression"
        )
        gr.Markdown(
            f"- **Classification vs. Regression:** Classification estimates whether a delegation wins at least one medal (`won_medal`), "
            f"while regression estimates the medal count (`n_medals`). {SCOPE_DISCLAIMER}\n"
            f"- **Dataset:** `{ds_val.get('n_rows', 2059):,}` participating `(country_code, discipline)` delegations "
            f"(`{ds_val.get('n_positive', 490)}` medal-winning = `{ds_val.get('positive_rate', 0.238):.2%}`, "
            f"`{ds_val.get('n_nocs', 206)}` NOCs, `{ds_val.get('n_disciplines', 45)}` sports, "
            f"`{ds_val.get('total_medals_covered', 1044):,}` medals from `medals.csv`).\n"
            f"- **Active Serving Models:** Probability = `{selected_default}` (`{selected_pretty}`, recommended classifier; won 5-fold CV PR-AUC, threshold ≥ `{ctx['threshold']:.2f}`). "
            f"Alternative comparison = `{alt_pretty}` (calibrated probability + local explanation). "
            f"Count = `{reg_selected}` (count regressor for `n_medals`).\n"
            "- **Validation:** 80/20 country-grouped holdout (`167` train NOCs / `39` holdout NOCs, zero overlap) + "
            "5-fold `StratifiedGroupKFold(groups=country_code)` + separate `discipline`-grouped stress test.\n"
            "- **Feature mapping:** `sport_n_events`, `n_athletes`, `noc_total_athletes`, `noc_n_sports`, `pct_female`, `mean_age`, `std_age`, `is_host`, `discipline`, `continent` "
            "(delegation-size features are collinear; importance reflects associative contribution, not causal effect)."
        )
        model_choice_in = gr.Radio(
            choices=[
                ("Recommended: Logistic Regression classifier", "logistic_regression"),
                ("Tree-based: HistGradientBoostingClassifier (TreeSHAP)", "hist_gradient_boosting"),
            ],
            value=selected_default,
            label="Classifier for Probability Estimate (Technical Comparison)",
        )
        gr.DataFrame(value=_build_comparison_table(report), interactive=False)
        conf_cov = reg_report.get("conformal_intervals", {}).get("holdout_coverage", {}).get(reg_selected, {})
        conf_note = (
            f" · 80% Mondrian conformal holdout coverage: `{conf_cov['empirical_coverage']:.1%}` "
            f"(avg width `{conf_cov['mean_interval_width']:.2f}` medals)"
            if conf_cov
            else ""
        )
        gr.Markdown(
            f"**Count Regression Comparison (Target: `n_medals`, Selected on CV: `{reg_selected}`{conf_note}):** "
            f"{reg_report.get('distribution_notes', '')}"
        )
        gr.DataFrame(value=_build_regression_table(reg_report), interactive=False)
        gr.Plot(value=_build_calibration_chart(report), show_label=False)
        gr.Plot(value=_build_global_importance_chart(report), show_label=False)
        subgroup_df = _build_subgroup_table(report, selected_default)
        if not subgroup_df.empty:
            gr.Markdown(f"**Out-of-Fold Subgroup Slice Audit (`{selected_default}` across all 2,059 delegations):**")
            gr.DataFrame(value=subgroup_df, interactive=False)
        over_df, noc_eff_df = _build_residual_tables(reg_report)
        if not over_df.empty:
            gr.Markdown(
                "**Out-of-Fold Error Analysis — Structural Overperformers & Underperformers:** "
                "Positive residuals highlight delegations winning more medals than entry size & demographics predict "
                "(e.g., national sport specialization, world rankings, or funding not present in `data/raw/`)."
            )
            with gr.Row():
                gr.DataFrame(value=over_df, label="Top 10 Delegation Overperformers (OOF)", interactive=False)
                gr.DataFrame(value=noc_eff_df, label="Top 5 Over- & Underperforming NOCs (OOF)", interactive=False)

    discipline_in.change(
        fn=lambda sp: int(sport_event_counts.get(sp, 1)),
        inputs=[discipline_in],
        outputs=[sport_events_in],
    )
    n_ath_in.change(
        fn=lambda n, s: 0.0 if int(n) == 1 else s,
        inputs=[n_ath_in, std_age_in],
        outputs=[std_age_in],
    )

    load_preset_btn.click(
        fn=_load_preset,
        inputs=[preset_noc, preset_sport],
        outputs=[
            discipline_in,
            continent_in,
            is_host_in,
            sport_events_in,
            n_ath_in,
            noc_tot_in,
            noc_sports_in,
            pct_fem_in,
            mean_age_in,
            std_age_in,
            preset_note,
        ],
    )

    inference_inputs = [
        discipline_in,
        continent_in,
        is_host_in,
        sport_events_in,
        n_ath_in,
        noc_tot_in,
        noc_sports_in,
        pct_fem_in,
        mean_age_in,
        std_age_in,
        model_choice_in,
        expl_target_in,
        feedback_in,
    ]
    inference_outputs = [
        summary_out,
        prob_out,
        expected_medals_out,
        expl_plot_out,
        sens_plot_out,
        expl_json_out,
        status_out,
    ]
    predict_btn.click(
        fn=_run_inference,
        inputs=inference_inputs,
        outputs=inference_outputs,
    )
    expl_target_in.change(
        fn=_run_inference,
        inputs=inference_inputs,
        outputs=inference_outputs,
    )
