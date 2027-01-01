"""Generate the Paris 2024 SEDS Technical Report PDF directly from project data & ML outputs.

Usage:
    python scripts/generate_report.py
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import textwrap
from typing import Any

import matplotlib

matplotlib.use("Agg")
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_loader import (
    load_athletes,
    load_events,
    load_medallists,
    load_medals,
    load_noc_reference,
    load_preliminary_schedules,
    load_schedules,
    load_sport_results_summary,
)
from src.ml.clustering import fit_noc_strategy_clusters
from src.ml.config import DEFAULT_REPORT_PATH, DEFAULT_REGRESSION_REPORT_PATH
from src.tabs.global_analysis import build_noc_sports_dna_table


NAVY = "#001432"
NAVY_SOFT = "#13294B"
TEAL = "#006A63"
GOLD = "#B58516"
BRONZE = "#9B5A2E"
SLATE = "#5B6573"
TEXT = "#1B1C1A"
MUTED = "#44474E"
SURFACE_LOW = "#F5F3F0"
BORDER = "#D5D8E0"
BG = "#FFFFFF"
ERROR = "#BA1A1A"

DEFAULT_PDF_OUT = ROOT / "docs" / "Paris2024_SEDS_Technical_Report.pdf"


def _new_a4_figure() -> plt.Figure:
    fig = plt.figure(figsize=(8.27, 11.69), dpi=150, facecolor=BG)
    return fig


def _decorate_page(
    fig: plt.Figure,
    section_title: str,
    page_num: int,
    total_pages: int = 7,
) -> None:
    """Add crisp running header and footer across report pages."""
    fig.text(
        0.07,
        0.955,
        "BEYOND THE PODIUM · PARIS 2024 (SEDS 2026)",
        fontsize=7.5,
        fontweight="bold",
        color=TEAL,
        family="DejaVu Sans",
    )
    fig.text(
        0.93,
        0.955,
        section_title.upper(),
        fontsize=7.5,
        color=MUTED,
        ha="right",
        family="DejaVu Sans",
    )
    header_line = plt.Line2D([0.07, 0.93], [0.946, 0.946], color=BORDER, linewidth=0.8, transform=fig.transFigure)
    footer_line = plt.Line2D([0.07, 0.93], [0.048, 0.048], color=BORDER, linewidth=0.8, transform=fig.transFigure)
    fig.add_artist(header_line)
    fig.add_artist(footer_line)

    fig.text(
        0.07,
        0.030,
        "Bouchra Madani & Sarah Cheikh · ESI Sidi Bel Abbes · github.com/Bouchraamd/paris2024-olympics-analytics-ml",
        fontsize=7.2,
        color=MUTED,
        family="DejaVu Sans",
    )
    fig.text(
        0.93,
        0.030,
        f"Page {page_num} of {total_pages}",
        fontsize=7.5,
        fontweight="bold",
        color=NAVY,
        ha="right",
        family="DejaVu Sans",
    )


def _add_table(
    ax: plt.Axes,
    col_labels: list[str],
    rows: list[list[str]],
    col_widths: list[float] | None = None,
    highlight_row: int | None = None,
    font_size: float = 7.2,
) -> None:
    ax.axis("off")
    widths = col_widths or [1.0 / max(len(col_labels), 1)] * len(col_labels)
    wrapped_rows: list[list[str]] = []
    for row in rows:
        wrapped_row = []
        for idx, val in enumerate(row):
            max_chars = max(8, int(widths[idx] * 105))
            wrapped_row.append(textwrap.fill(str(val), width=max_chars))
        wrapped_rows.append(wrapped_row)

    tbl = ax.table(
        cellText=wrapped_rows,
        colLabels=col_labels,
        colWidths=widths,
        loc="center",
        cellLoc="left",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(font_size)
    has_multiline = any("\n" in cell for r in wrapped_rows for cell in r)
    tbl.scale(1.0, 1.85 if has_multiline else 1.45)

    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor(BORDER)
        cell.set_linewidth(0.6)
        cell.PAD = 0.04
        if r == 0:
            cell.set_facecolor(NAVY)
            cell.set_text_props(color="#FFFFFF", fontweight="bold", fontsize=font_size)
        elif highlight_row is not None and (r - 1) == highlight_row:
            cell.set_facecolor("#E6F4F2")
            cell.set_text_props(color=NAVY, fontweight="bold")
        elif r % 2 == 0:
            cell.set_facecolor("#FBF9F6")
            cell.set_text_props(color=TEXT)
        else:
            cell.set_facecolor("#FFFFFF")
            cell.set_text_props(color=TEXT)


def _load_reports() -> tuple[dict[str, Any], dict[str, Any]]:
    clf = json.loads(DEFAULT_REPORT_PATH.read_text(encoding="utf-8"))
    reg = json.loads(DEFAULT_REGRESSION_REPORT_PATH.read_text(encoding="utf-8"))
    return clf, reg


def _build_page_1_cover(
    pdf: PdfPages,
    n_athletes: int,
    n_nocs: int,
    n_events: int,
    n_medals: int,
    n_ml_rows: int,
) -> None:
    fig = _new_a4_figure()

    # Top Navy Banner Box
    banner = plt.Rectangle((0.0, 0.72), 1.0, 0.28, transform=fig.transFigure, facecolor=NAVY, zorder=0)
    teal_rule = plt.Rectangle((0.0, 0.713), 1.0, 0.007, transform=fig.transFigure, facecolor=TEAL, zorder=1)
    gold_rule = plt.Rectangle((0.07, 0.925), 0.16, 0.004, transform=fig.transFigure, facecolor=GOLD, zorder=2)
    fig.add_artist(banner)
    fig.add_artist(teal_rule)
    fig.add_artist(gold_rule)

    fig.text(
        0.07,
        0.900,
        "TECHNICAL REPORT · SOFTWARE ENGINEERING FOR DATA SCIENCE (SEDS 2026)",
        fontsize=8.5,
        fontweight="bold",
        color="#6CE5D8",
        family="DejaVu Sans",
    )
    fig.text(
        0.07,
        0.840,
        "Beyond the Podium:\nParis 2024 Olympics Analytics & ML",
        fontsize=21,
        fontweight="bold",
        color="#FFFFFF",
        linespacing=1.22,
        family="DejaVu Sans",
    )
    fig.text(
        0.07,
        0.755,
        "End-to-end audit-verified data pipeline, leak-free NOC x Sport medal prediction,\n"
        "80% Mondrian conformal intervals, unsupervised KMeans clustering, W&B MLOps, and 5-tab Gradio app.",
        fontsize=9.5,
        color="#D5DFEE",
        linespacing=1.35,
        family="DejaVu Sans",
    )

    # Author Metadata Strip
    meta_box = plt.Rectangle(
        (0.07, 0.625), 0.86, 0.068, transform=fig.transFigure,
        facecolor=SURFACE_LOW, edgecolor=BORDER, linewidth=0.8,
    )
    fig.add_artist(meta_box)
    fig.text(0.09, 0.668, "AUTHORS", fontsize=7.2, fontweight="bold", color=TEAL)
    fig.text(0.09, 0.642, "Bouchra Madani & Sarah Cheikh", fontsize=9.0, fontweight="bold", color=NAVY)
    fig.text(0.39, 0.668, "INSTITUTION", fontsize=7.2, fontweight="bold", color=TEAL)
    fig.text(0.39, 0.642, "ESI Sidi Bel Abbes (2CS)", fontsize=9.0, color=TEXT)
    fig.text(0.64, 0.668, "REPOSITORY", fontsize=7.2, fontweight="bold", color=TEAL)
    fig.text(0.64, 0.642, "Bouchraamd/paris2024-olympics-analytics-ml", fontsize=7.8, color=NAVY)

    # KPI Boxes
    kpis = [
        (f"{n_athletes:,}", "Actual Athletes"),
        (f"{n_nocs}", "Represented NOCs"),
        (f"{n_events}", "Events / 45 Sports"),
        (f"{n_medals:,}", "Event Medals"),
        (f"{n_ml_rows:,}", "NOC x Sport Rows"),
    ]
    x_positions = np.linspace(0.07, 0.77, 5)
    for x0, (val, lbl) in zip(x_positions, kpis):
        box = plt.Rectangle(
            (x0, 0.525), 0.155, 0.078, transform=fig.transFigure,
            facecolor="#FFFFFF", edgecolor=TEAL, linewidth=1.0,
        )
        fig.add_artist(box)
        fig.text(x0 + 0.012, 0.568, val, fontsize=13, fontweight="bold", color=NAVY)
        fig.text(x0 + 0.012, 0.540, lbl, fontsize=7.0, color=MUTED)

    # Abstract
    fig.text(0.07, 0.485, "1. Executive Summary", fontsize=12.5, fontweight="bold", color=NAVY)
    abstract = (
        "This report documents the design, statistical methodology, validation protocol, and production software\n"
        "architecture of Beyond the Podium, a complete Data Science and MLOps platform built over the Kaggle\n"
        "Paris 2024 Olympic Summer Games dataset (13 core CSVs, 45 per-sport results CSVs totaling 21,316 rows,\n"
        "and 2 curated static offline reference tables). Following CRISP-DM discipline, raw source files remain\n"
        "immutable while a unified cached loader layer feeds two strictly separated tracks:\n\n"
        "  (1) Descriptive & Exploratory Analytics (Tabs 1-4): interactive KPIs, ISO-3 choropleths, Head-to-Head\n"
        "      NOC 'Sports DNA' comparator, 202 offline geometric SVG country flags, geocoded Paris/France/Tahiti\n"
        "      venue mapping, Path to the Podium stage-depth funnels, and Unsupervised KMeans NOC clustering.\n"
        "  (2) Pre-Games Predictive ML & MLOps (Tab 5): leak-free binary classification (won_medal) and Poisson\n"
        "      count regression (total_medals) evaluated under zero-country-overlap StratifiedGroupKFold splits,\n"
        "      paired with 80% Mondrian split-conformal intervals (81.64% holdout coverage), TreeSHAP + block\n"
        "      permutation diagnostics, Weights & Biases tracking, a formal MODEL_CARD.md, and automated CI tests."
    )
    fig.text(0.07, 0.465, abstract, fontsize=8.8, color=TEXT, va="top", linespacing=1.42)

    # Architecture summary table
    fig.text(0.07, 0.250, "Platform Module Summary", fontsize=11, fontweight="bold", color=NAVY)
    ax_tbl = fig.add_axes([0.07, 0.070, 0.86, 0.165])
    _add_table(
        ax_tbl,
        ["Layer", "Key Files / Modules", "Core Responsibility & Verification"],
        [
            ["Data & Ref.", "src/data_loader.py, data/reference/*.csv", "Immutable CSV loading, 0.0->NaN sentinels, 35/35 venues, 203/206 ISO-3"],
            ["UI & Visuals", "app.py, src/tabs/*.py, flag_recipes.py", "5-tab editorial Gradio UI, 202 SVG flags, 45 sport icons, Sports DNA"],
            ["Supervised ML", "src/ml/{config,features,evaluate,train,regression}.py", "NOC x Sport 10-feature pipeline, GroupKFold CV, conformal intervals"],
            ["Unsupervised", "src/ml/clustering.py", "Standardized KMeans (k=2..6) + 2D PCA across 206 NOCs (91.5% var)"],
            ["MLOps & QA", "wandb_logger.py, .github/workflows/ci.yml, tests/*", "W&B lineage, bounded sweeps, MODEL_CARD.md, offline CI + pytest"],
        ],
        col_widths=[0.16, 0.36, 0.48],
        font_size=7.6,
    )

    fig.text(0.07, 0.030, "ESI Sidi Bel Abbes · SEDS 2026 Project Report", fontsize=7.5, color=MUTED)
    fig.text(0.93, 0.030, "Page 1 of 7", fontsize=7.5, fontweight="bold", color=NAVY, ha="right")
    pdf.savefig(fig)
    plt.close(fig)


def _build_page_2_data_audit(pdf: PdfPages, n_res_rows: int) -> None:
    fig = _new_a4_figure()
    _decorate_page(fig, "Section 2 · Data Audit & Cleaning Rigor", 2)

    fig.text(0.07, 0.905, "2. Multi-Table Data Inventory & Quality Audit", fontsize=14, fontweight="bold", color=NAVY)
    fig.text(
        0.07,
        0.880,
        f"Comprehensive audit of 13 core tables, 45 per-sport results/*.csv feeds ({n_res_rows:,} rows across 22 schema variants),\n"
        "and 2 offline reference tables executed across Notebooks 01-06 before any feature engineering.",
        fontsize=8.8,
        color=MUTED,
        va="top",
        linespacing=1.35,
    )

    ax_t1 = fig.add_axes([0.07, 0.625, 0.86, 0.215])
    _add_table(
        ax_t1,
        ["Issue Audited", "Empirical Evidence in Raw Kaggle Export", "Deterministic Handling (Raw Preserved)"],
        [
            ["Sentinel Zeros (MNAR)", "height=0.0 in 54.28% (6,032); weight=0.0 in 97.11% (only Rugby 7s valid)", "Converted to NaN in display; excluded from ML features"],
            ["Bracketed Disciplines", "3 inactive athletes stored '[Athletics]' / '[Equestrian]' (47->45)", "Parsed cleanly via _parse_list_column() in data_loader"],
            ["Alternates vs Actuals", "189 Alternates mixed inside 11,113 rows (6 won team medals)", "Default include_alternates=False -> 10,924 active athletes"],
            ["Schedule Duplicates", "8 exact Sailing dup rows + 292 prelim dups + 72 alias sports", "Deduplicated (3,887 / 2,006) + PRELIMINARY_SPORT_ALIAS_MAP"],
            ["Official Tally Delta", "medals.csv has 1,044 rows vs 1,043 in medals_total (INA Bronze)", "Preserved 1,044 as authoritative target; exposed delta in UI"],
            ["Technical Officials", "474 / 1,021 officials use 14 International Federations (FIBA, etc.)", "Documented non-NOC IF codes; separated from NOC joins"],
        ],
        col_widths=[0.22, 0.42, 0.36],
        font_size=7.4,
    )

    fig.text(0.07, 0.578, "Before vs. After Canonical Transformation Summary", fontsize=11.5, fontweight="bold", color=NAVY)
    ax_t2 = fig.add_axes([0.07, 0.405, 0.86, 0.155])
    _add_table(
        ax_t2,
        ["Pipeline Stage", "Raw Count / State", "Verified Clean State"],
        [
            ["load_athletes(include_alternates=False)", "11,113 rows; 0.0 sentinels; CAF shortened; 47 sports", "10,924 actuals; 45 canonical sports; CAF normalized"],
            ["load_schedules(deduplicate=True)", "3,895 rows; 17 unmapped sub-venue strings", "3,887 sessions; 35/35 venues geocoded via VERIFIED_VENUE_MAP"],
            ["load_preliminary_schedules()", "2,298 rows; 77 whitespace + 72 alias mismatches", "2,006 unique rows; 0 mismatches vs events.csv (329)"],
            ["build_noc_sport_dataset()", "2,062 pairs if uncleaned; leakage columns present", "2,059 clean NOC x Sport rows; 0.00% missing across 10 features"],
        ],
        col_widths=[0.30, 0.35, 0.35],
        highlight_row=3,
        font_size=7.5,
    )

    fig.text(0.07, 0.355, "3. Candidate Task Audit & Anti-Leakage Boundary", fontsize=14, fontweight="bold", color=NAVY)
    ax_t3 = fig.add_axes([0.07, 0.155, 0.86, 0.185])
    _add_table(
        ax_t3,
        ["Candidate Task", "N", "Key Flaw / Empirical Evidence", "Authorized Decision"],
        [
            ["1. Athlete-Level", "10,924", "71.3% of medallists win in 281 team squads + MNAR bio bias", "Secondary only (rejected as primary)"],
            ["2. Team-Level", "1,698", "Covers 28/45 sports; current=False (356) = 0.0% medals leakage", "Rejected"],
            ["3A. Match W/L (results/)", "2,935", "Zero pre-match seeds, rankings, or Elo ratings available", "Infeasible"],
            ["3B. Stage Progression", "4,876", "Mid-tournament ranks/times leak final outcomes", "Quarantined strictly to Tab 4 UI"],
            ["4. NOC x Sport Delegation", "2,059", "100% NOCs (206), 45 sports, 1,044 medals (23.80% positive)", "SELECTED PRIMARY ML TASK"],
        ],
        col_widths=[0.22, 0.08, 0.44, 0.26],
        highlight_row=4,
        font_size=7.4,
    )

    callout = plt.Rectangle(
        (0.07, 0.072), 0.86, 0.068, transform=fig.transFigure,
        facecolor="#EDF2FA", edgecolor=NAVY, linewidth=0.9,
    )
    fig.add_artist(callout)
    fig.text(
        0.085,
        0.120,
        "STRICT PRE-GAMES 10-FEATURE SCHEMA (0.00% MISSINGNESS · country_code EXPLICITLY EXCLUDED):",
        fontsize=7.8,
        fontweight="bold",
        color=NAVY,
    )
    fig.text(
        0.085,
        0.086,
        "Categorical (2): discipline, continent   |   Numeric (8): is_host, sport_n_events, n_athletes, noc_total_athletes, noc_n_sports,\n"
        "pct_female, mean_age, std_age.  Optional n_unique_events_entered kept strictly as sensitivity ablation (+0.0176 PR-AUC).",
        fontsize=7.8,
        color=TEXT,
        linespacing=1.32,
    )

    pdf.savefig(fig)
    plt.close(fig)


def _build_page_3_classification(pdf: PdfPages, clf: dict[str, Any]) -> None:
    fig = _new_a4_figure()
    _decorate_page(fig, "Section 3 · Grouped Validation & Classification", 3)

    fig.text(0.07, 0.905, "4. Country-Grouped Validation & Medal Classification", fontsize=14, fontweight="bold", color=NAVY)
    ho = clf["holdout_evaluation"]
    fig.text(
        0.07,
        0.880,
        f"Split Isolation (Zero NOC Overlap): 80% Development ({ho['n_train_rows']:,} rows, {ho['n_train_groups']} NOCs, "
        f"{ho['n_train_pos']} pos) evaluated via 5-fold StratifiedGroupKFold(country_code);\n"
        f"20% Locked Holdout ({ho['n_holdout_rows']:,} rows, {ho['n_holdout_groups']} unseen NOCs, {ho['n_holdout_pos']} pos = {ho['holdout_pos_rate']:.2%}); "
        f"plus GroupKFold(discipline) unseen-sport stress test.",
        fontsize=8.6,
        color=MUTED,
        va="top",
        linespacing=1.35,
    )

    cv_models = clf["primary_cv"]["models"]
    ho_models = clf["holdout_evaluation"]["models"]
    stress_models = clf["discipline_stress_test"]["models"]

    names = ["dummy_prior", "logistic_regression", "hist_gradient_boosting"]
    labels = ["Dummy Prior", "Logistic Regression\n(CV Selected)", "HistGradientBoosting\n(Platt Calibrated)"]
    cv_pr = [cv_models[m]["fold_summary"]["pr_auc"]["mean"] for m in names]
    cv_sd = [cv_models[m]["fold_summary"]["pr_auc"]["std"] for m in names]
    ho_pr = [ho_models[m]["metrics_at_cv_threshold"]["pr_auc"] for m in names]
    st_pr = [stress_models[m]["fold_summary"]["pr_auc"]["mean"] for m in names]

    # Matplotlib Vector Figure 1
    ax1 = fig.add_axes([0.09, 0.545, 0.40, 0.255])
    x = np.arange(len(names))
    w = 0.26
    ax1.bar(x - w, cv_pr, w, yerr=cv_sd, capsize=3, label="5-Fold Country CV", color=NAVY)
    ax1.bar(x, ho_pr, w, label="Locked Holdout (39 NOCs)", color=TEAL)
    ax1.bar(x + w, st_pr, w, label="Unseen-Sport Stress CV", color=GOLD)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.5)
    ax1.set_ylim(0, 0.92)
    ax1.set_ylabel("PR-AUC", fontsize=8.5, fontweight="bold", color=NAVY)
    ax1.set_title("PR-AUC Across Validation Protocols", fontsize=9.5, fontweight="bold", color=NAVY, pad=8)
    ax1.grid(axis="y", color="#EAE8E5", linestyle="--", linewidth=0.7)
    ax1.set_axisbelow(True)
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.legend(fontsize=7.0, frameon=False, loc="upper left")
    for idx, val in enumerate(cv_pr):
        ax1.text(idx - w - 0.02, val + cv_sd[idx] + 0.02, f"{val:.3f}", ha="center", fontsize=6.2, color=NAVY, fontweight="bold")
    for idx, val in enumerate(ho_pr):
        ax1.text(idx + 0.04, val + 0.02, f"{val:.3f}", ha="center", fontsize=6.2, color=TEAL, fontweight="bold")

    # Right panel: Calibration reliability curves on holdout
    ax2 = fig.add_axes([0.55, 0.545, 0.38, 0.255])
    ax2.plot([0, 1], [0, 1], "--", color=SLATE, linewidth=1.0, label="Perfect Calibration")
    for m, lbl, col in [
        ("logistic_regression", "LogReg (Brier 0.1093)", TEAL),
        ("hist_gradient_boosting", "Cal. HGB (Brier 0.1024)", GOLD),
    ]:
        cal = ho_models[m]["metrics_at_cv_threshold"]["calibration_curve"]
        ax2.plot(cal["prob_pred"], cal["prob_true"], "o-", color=col, linewidth=1.8, markersize=4.5, label=lbl)
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)
    ax2.set_xlabel("Mean Predicted Probability", fontsize=8.2, color=NAVY)
    ax2.set_ylabel("Observed Positive Fraction", fontsize=8.2, color=NAVY)
    ax2.set_title("Holdout Calibration Reliability Curve (n=403)", fontsize=9.5, fontweight="bold", color=NAVY, pad=8)
    ax2.grid(True, color="#EAE8E5", linestyle="--", linewidth=0.7)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.legend(fontsize=7.2, frameon=False, loc="upper left")

    # Quantitative Benchmark Table
    fig.text(0.07, 0.475, "Classification Benchmark Table (Model Selected Exclusively on Dev CV PR-AUC)", fontsize=10.5, fontweight="bold", color=NAVY)
    rows_clf = []
    for m, label_clean in [
        ("dummy_prior", "dummy_prior"),
        ("logistic_regression", "logistic_regression (SELECTED)"),
        ("hist_gradient_boosting", "hist_gradient_boosting (Calibrated)"),
    ]:
        fs = cv_models[m]["fold_summary"]
        hm = ho_models[m]["metrics_at_cv_threshold"]
        sm = stress_models[m]["fold_summary"]
        rows_clf.append([
            label_clean,
            f"{fs['pr_auc']['mean']:.4f} +/- {fs['pr_auc']['std']:.4f}",
            f"{fs['roc_auc']['mean']:.4f}",
            f"{hm['pr_auc']:.4f}",
            f"{hm['roc_auc']:.4f}",
            f"{hm['f1']:.4f} (@{hm['threshold']:.2f})",
            f"{hm['brier_score']:.4f}",
            f"{sm['pr_auc']['mean']:.4f}",
        ])

    ax_t = fig.add_axes([0.07, 0.255, 0.86, 0.195])
    _add_table(
        ax_t,
        ["Model", "Dev CV PR-AUC", "Dev ROC", "Hold PR", "Hold ROC", "Hold F1", "Brier", "Sport PR"],
        rows_clf,
        col_widths=[0.24, 0.16, 0.09, 0.09, 0.09, 0.13, 0.09, 0.11],
        highlight_row=1,
        font_size=7.2,
    )

    # Interpretation Callout
    lr_cm = ho_models["logistic_regression"]["metrics_at_cv_threshold"]["confusion_matrix"]
    fig.text(0.07, 0.215, "Key Findings on Model Selection & Cross-Sport Transfer", fontsize=10.5, fontweight="bold", color=NAVY)
    notes = (
        f"1. Disciplined Selection: Logistic Regression outperformed HistGradientBoosting on primary 5-fold Country CV\n"
        f"   PR-AUC (0.6499 +/- 0.0420 vs. 0.6487 +/- 0.0543) with tighter fold variance, so it is served by default.\n"
        f"   At its CV-tuned operating threshold (0.26), holdout Precision=0.5865, Recall=0.8125, Accuracy=0.8189\n"
        f"   (TN={lr_cm['tn']}, FP={lr_cm['fp']}, FN={lr_cm['fn']}, TP={lr_cm['tp']}).\n"
        f"2. Unseen-Sport Generalization: Holding out entire sports via GroupKFold(discipline) retains strong ranking\n"
        f"   power (0.6129 LogReg / 0.6494 HGB PR-AUC), confirming delegation size and sport_n_events transfer well.\n"
        f"3. Ablation Transparency: Adding n_unique_events_entered raises LogReg CV PR-AUC to 0.6675, but stays\n"
        f"   excluded from primary serving because 12 Triathlon Mixed Relay medallists lack relay tags in athletes.events."
    )
    fig.text(0.07, 0.195, notes, fontsize=8.3, color=TEXT, va="top", linespacing=1.4)

    pdf.savefig(fig)
    plt.close(fig)


def _build_page_4_regression_conformal_shap(pdf: PdfPages, clf: dict[str, Any], reg: dict[str, Any]) -> None:
    fig = _new_a4_figure()
    _decorate_page(fig, "Section 4 · Count Regression, Conformal & SHAP", 4)

    fig.text(0.07, 0.905, "5. Expected Medal Count, Mondrian Conformal & Explainability", fontsize=14, fontweight="bold", color=NAVY)
    fig.text(
        0.07,
        0.880,
        "Paired regression model predicting expected medals E[total_medals | x] with non-parametric 80% Mondrian split-conformal\n"
        "intervals, TreeSHAP feature attribution, and grouped block permutation importance.",
        fontsize=8.6,
        color=MUTED,
        va="top",
        linespacing=1.35,
    )

    reg_cv = reg["primary_cv"]["models"]
    reg_ho = reg["holdout_evaluation"]["models"]
    reg_names = ["dummy_mean", "poisson_regressor", "hurdle_poisson", "hist_gradient_boosting_poisson"]
    reg_short = ["Dummy\nMean", "Poisson\nReg.", "Hurdle\nPoisson", "HGB Poisson\n(Selected)"]
    cv_dev = [reg_cv[m]["fold_summary"]["poisson_deviance"]["mean"] for m in reg_names]
    ho_mae = [reg_ho[m]["metrics"]["mae"] for m in reg_names]

    # Left Plot: Regression Poisson Deviance
    ax1 = fig.add_axes([0.09, 0.560, 0.39, 0.245])
    bars = ax1.bar(reg_short, cv_dev, color=[SLATE, NAVY_SOFT, GOLD, TEAL], width=0.52)
    ax1.set_ylim(0, max(cv_dev) * 1.22)
    ax1.set_ylabel("5-Fold CV Poisson Deviance (Lower = Better)", fontsize=8.0, fontweight="bold", color=NAVY)
    ax1.set_title("Count Regression Model Comparison", fontsize=9.5, fontweight="bold", color=NAVY, pad=8)
    ax1.grid(axis="y", color="#EAE8E5", linestyle="--", linewidth=0.7)
    ax1.set_axisbelow(True)
    ax1.tick_params(axis="x", labelsize=7.5)
    ax1.spines[["top", "right"]].set_visible(False)
    for b, val, mae in zip(bars, cv_dev, ho_mae):
        ax1.text(b.get_x() + b.get_width() / 2, val + 0.04, f"{val:.3f}\n(MAE {mae:.2f})", ha="center", fontsize=6.7, color=NAVY, fontweight="bold")

    # Right Plot: Holdout TreeSHAP Top Drivers
    shap_dict = clf["explainability"]["shap_mean_abs_holdout"]
    shap_items = sorted(shap_dict.items(), key=lambda kv: kv[1], reverse=True)[:8]
    s_labels = [k for k, _ in reversed(shap_items)]
    s_vals = [float(v) for _, v in reversed(shap_items)]

    ax2 = fig.add_axes([0.58, 0.560, 0.35, 0.245])
    ax2.barh(s_labels, s_vals, color=NAVY, height=0.62)
    ax2.set_xlim(0, max(s_vals) * 1.24)
    ax2.set_xlabel("Holdout Mean |TreeSHAP| (n=403)", fontsize=8.0, fontweight="bold", color=NAVY)
    ax2.set_title("TreeSHAP Attribution Drivers", fontsize=9.5, fontweight="bold", color=NAVY, pad=8)
    ax2.grid(axis="x", color="#EAE8E5", linestyle="--", linewidth=0.7)
    ax2.set_axisbelow(True)
    ax2.tick_params(axis="y", labelsize=7.6)
    ax2.spines[["top", "right"]].set_visible(False)
    for y_i, v in enumerate(s_vals):
        ax2.text(v + 0.02, y_i, f"{v:.3f}", va="center", fontsize=7.0, color=NAVY, fontweight="bold")

    # Regression + Conformal Table
    fig.text(0.07, 0.495, "Count Regression & 80% Mondrian Split-Conformal Coverage (Locked Holdout n=403)", fontsize=10.5, fontweight="bold", color=NAVY)
    cov_map = reg["conformal_intervals"]["holdout_coverage"]
    rows_reg = []
    for m, clean in [
        ("dummy_mean", "dummy_mean"),
        ("poisson_regressor", "poisson_regressor"),
        ("hurdle_poisson", "hurdle_poisson"),
        ("hist_gradient_boosting_poisson", "hist_gradient_boosting_poisson (SELECTED)"),
    ]:
        fs = reg_cv[m]["fold_summary"]
        hm = reg_ho[m]["metrics"]
        cov = cov_map[m]
        rows_reg.append([
            clean,
            f"{fs['poisson_deviance']['mean']:.4f}",
            f"{hm['poisson_deviance']:.4f}",
            f"{hm['mae']:.4f}",
            f"{hm['spearman_rho']:.4f}",
            f"{cov['empirical_coverage']:.2%}",
            f"{cov['mean_interval_width']:.4f}",
        ])

    ax_t = fig.add_axes([0.07, 0.285, 0.86, 0.195])
    _add_table(
        ax_t,
        ["Regressor", "CV Deviance", "Hold Deviance", "Hold MAE", "Hold Spearman", "80% Coverage", "Mean Width"],
        rows_reg,
        col_widths=[0.28, 0.11, 0.12, 0.11, 0.13, 0.13, 0.12],
        highlight_row=3,
        font_size=7.3,
    )

    # Collinearity & Conformal Explanation Box
    q_hgb = reg["conformal_intervals"]["quantiles_by_model"]["hist_gradient_boosting_poisson"]
    bp = clf["explainability"]["correlated_size_block_permutation"]
    box = plt.Rectangle(
        (0.07, 0.080), 0.86, 0.175, transform=fig.transFigure,
        facecolor=SURFACE_LOW, edgecolor=BORDER, linewidth=0.9,
    )
    fig.add_artist(box)
    fig.text(0.09, 0.232, "Uncertainty Calibration & Collinearity Diagnostics", fontsize=10, fontweight="bold", color=NAVY)
    diag_txt = (
        f"• 80% Mondrian Split-Conformal Intervals: Out-of-fold absolute residuals |y - y_hat| are binned into Low\n"
        f"  (q={q_hgb['bin_quantiles']['low']:.4f}), Mid (q={q_hgb['bin_quantiles']['mid']:.4f}), and High (q={q_hgb['bin_quantiles']['high']:.4f}) magnitude buckets\n"
        f"  (global q={q_hgb['global_q']:.4f}), achieving 81.64% empirical holdout coverage without parametric Gaussian assumptions.\n"
        f"• Cross-Fold Epistemic Probability Range: Tab 5 also reports min-max [prob_low, prob_high] across all 5 NOC CV folds.\n"
        f"• Collinear Size Block Permutation: Because noc_total_athletes vs. noc_n_sports correlate at r = 0.923, permuting\n"
        f"  {bp['columns']} jointly drops holdout PR-AUC from {bp['baseline_pr_auc']:.4f} by {bp['mean_pr_auc_drop']:.4f} +/- {bp['std_pr_auc_drop']:.4f}."
    )
    fig.text(0.09, 0.212, diag_txt, fontsize=8.0, color=TEXT, va="top", linespacing=1.42)

    pdf.savefig(fig)
    plt.close(fig)


def _build_page_5_subgroups_residuals(pdf: PdfPages, clf: dict[str, Any], reg: dict[str, Any]) -> None:
    fig = _new_a4_figure()
    _decorate_page(fig, "Section 5 · Subgroup Audits & OOF Residuals", 5)

    fig.text(0.07, 0.905, "6. Subgroup Error Analysis & OOF Residual Discovery", fontsize=14, fontweight="bold", color=NAVY)
    fig.text(
        0.07,
        0.880,
        "Auditing out-of-fold predictions across 2,059 rows exposes both fair-slice limitations (small-pool bracket variance)\n"
        "and substantive Olympic structure (elite conversion vs. host universality).",
        fontsize=8.6,
        color=MUTED,
        va="top",
        linespacing=1.35,
    )

    # Left Plot: Subgroup Slices (Sport Pool + Continent)
    sg = clf["oof_subgroup_metrics"]["logistic_regression"]
    pools = sg["by_sport_pool"]
    conts = sg["by_continent"]
    ax1 = fig.add_axes([0.14, 0.540, 0.34, 0.275])
    labels_sg = [r["subgroup"].replace(" Pool", "").replace(" events", "ev") for r in reversed(pools)] + ["---"] + [r["subgroup"][:11] for r in reversed(conts)]
    vals_sg = [r["pr_auc"] for r in reversed(pools)] + [0.0] + [r["pr_auc"] for r in reversed(conts)]
    cols_sg = [TEAL if v >= 0.65 else (GOLD if v >= 0.55 else ERROR) for v in vals_sg]
    y_pos = np.arange(len(labels_sg))
    ax1.barh(y_pos, vals_sg, color=cols_sg, height=0.65)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels_sg, fontsize=7.2)
    ax1.set_xlim(0, 0.95)
    ax1.set_xlabel("OOF PR-AUC (Logistic Regression)", fontsize=8.0, fontweight="bold", color=NAVY)
    ax1.set_title("Subgroup Error Slices (n=2,059)", fontsize=9.5, fontweight="bold", color=NAVY, pad=8)
    ax1.grid(axis="x", color="#EAE8E5", linestyle="--", linewidth=0.7)
    ax1.set_axisbelow(True)
    ax1.spines[["top", "right"]].set_visible(False)
    for idx, (lbl, v) in enumerate(zip(labels_sg, vals_sg)):
        if lbl != "---":
            ax1.text(v + 0.015, idx, f"{v:.3f}", va="center", fontsize=6.7, color=NAVY, fontweight="bold")

    # Right Plot: Diverging OOF NOC Residuals
    audit = reg["oof_residual_audit"]
    top_pos = audit["top_noc_overperformers"][:5]
    top_neg = audit["top_noc_underperformers"][:5]
    combined = list(reversed(top_neg)) + list(reversed(top_pos))
    r_codes = [f"{r['country_code']} ({int(r['actual_medals'])}/{r['oof_expected_medals']:.0f})" for r in combined]
    r_vals = [float(r["net_residual"]) for r in combined]
    r_cols = [BRONZE if v < 0 else TEAL for v in r_vals]

    ax2 = fig.add_axes([0.60, 0.540, 0.33, 0.275])
    ax2.barh(r_codes, r_vals, color=r_cols, height=0.64)
    ax2.axvline(0.0, color=NAVY, linewidth=0.9)
    ax2.set_xlim(-34, 80)
    ax2.set_xlabel("Actual - OOF Expected Medals", fontsize=8.0, fontweight="bold", color=NAVY)
    ax2.set_title("OOF Over- & Under-Performers", fontsize=9.5, fontweight="bold", color=NAVY, pad=8)
    ax2.grid(axis="x", color="#EAE8E5", linestyle="--", linewidth=0.7)
    ax2.set_axisbelow(True)
    ax2.tick_params(axis="y", labelsize=7.3)
    ax2.spines[["top", "right"]].set_visible(False)
    for idx, v in enumerate(r_vals):
        ha = "left" if v >= 0 else "right"
        off = 2.0 if v >= 0 else -2.0
        ax2.text(v + off, idx, f"{v:+.1f}", va="center", ha=ha, fontsize=6.8, color=NAVY, fontweight="bold")

    # Table of Subgroup Slices
    fig.text(0.07, 0.470, "Subgroup OOF Metrics Summary (Logistic Regression @ Threshold 0.26)", fontsize=10.5, fontweight="bold", color=NAVY)
    rows_sg = [
        [
            r["subgroup"],
            f"{r['n_rows']}",
            f"{r['pos_rate']:.2%}",
            f"{r['pr_auc']:.4f}",
            f"{r['roc_auc']:.4f}",
            f"{r['brier_score']:.4f}",
            f"{r['f1']:.4f}",
        ]
        for r in (pools + conts)
    ]
    ax_t = fig.add_axes([0.07, 0.195, 0.86, 0.255])
    _add_table(
        ax_t,
        ["Subgroup Slice", "Rows", "Pos Rate", "PR-AUC", "ROC-AUC", "Brier", "F1 @ 0.26"],
        rows_sg,
        col_widths=[0.28, 0.09, 0.12, 0.13, 0.13, 0.12, 0.13],
        highlight_row=0,
        font_size=7.2,
    )

    insight = (
        "Diagnostic Takeaway: Discrimination peaks in large multi-event sports (PR-AUC 0.7627) and drops in 1-2 event\n"
        "single-elimination sports (0.4163). Across NOCs, USA (+65.05) and CHN (+40.68) beat roster-size expectations via\n"
        "elite podium concentration, while host FRA (-21.54 across all 45 sports) reflects universality quota breadth."
    )
    fig.text(0.07, 0.155, insight, fontsize=8.4, color=TEXT, va="top", linespacing=1.42)

    pdf.savefig(fig)
    plt.close(fig)


def _build_page_6_unsupervised_kmeans(pdf: PdfPages) -> None:
    fig = _new_a4_figure()
    _decorate_page(fig, "Section 6 · Unsupervised KMeans & PCA", 6)

    dna_df = build_noc_sports_dna_table()
    res = fit_noc_strategy_clusters(dna_df, n_clusters=4)
    pc1, pc2 = res.pca_variance_ratio
    tbl = res.noc_table

    fig.text(0.07, 0.905, "7. Unsupervised NOC Strategy Clustering (KMeans + 2D PCA)", fontsize=14, fontweight="bold", color=NAVY)
    fig.text(
        0.07,
        0.880,
        f"Clustered all {len(tbl)} NOCs strictly on pre-Games structural inputs (log_n_athletes, n_sports, log_athletes_per_sport,\n"
        f"gender_balance). Showing k={res.selected_k} strategy tiers (Silhouette = {res.selected_silhouette:.4f}; peak k={res.optimal_k} = {res.silhouette_by_k[res.optimal_k]:.4f}) "
        f"retaining {(pc1 + pc2) * 100.0:.1f}% 2D PCA variance.",
        fontsize=8.6,
        color=MUTED,
        va="top",
        linespacing=1.35,
    )

    # Left Plot: 2D PCA Cluster Scatter
    ax1 = fig.add_axes([0.09, 0.505, 0.48, 0.305])
    for lbl, color in res.cluster_colors.items():
        sub = tbl[tbl["cluster_label"] == lbl]
        sizes = np.clip(18.0 + 18.0 * np.log1p(sub["Total"].to_numpy(dtype=float)), 18.0, 150.0)
        ax1.scatter(sub["pca_1"], sub["pca_2"], s=sizes, c=color, alpha=0.82, edgecolors="#FFFFFF", linewidths=0.7, label=f"{lbl} ({len(sub)})")

    for code in ["USA", "CHN", "FRA", "KEN", "ALG"]:
        m = tbl[tbl["noc_code"] == code]
        if not m.empty:
            r = m.iloc[0]
            offset = (-22, 6) if code in {"USA", "FRA"} else (5, 4)
            ax1.annotate(
                code,
                (float(r["pca_1"]), float(r["pca_2"])),
                textcoords="offset points",
                xytext=offset,
                fontsize=7.0,
                fontweight="bold",
                color=NAVY,
            )

    ax1.set_xlim(float(tbl["pca_1"].min()) - 0.5, float(tbl["pca_1"].max()) + 0.6)
    ax1.set_xlabel(f"PC1 — Delegation Scale & Breadth ({pc1 * 100.0:.1f}%)", fontsize=8.0, fontweight="bold", color=NAVY)
    ax1.set_ylabel(f"PC2 — Gender Balance & Density ({pc2 * 100.0:.1f}%)", fontsize=8.0, fontweight="bold", color=NAVY)
    ax1.set_title("2D PCA Projection of Paris 2024 NOC Archetypes", fontsize=9.5, fontweight="bold", color=NAVY, pad=8)
    ax1.grid(True, color="#EAE8E5", linestyle="--", linewidth=0.7)
    ax1.set_axisbelow(True)
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.legend(fontsize=6.4, frameon=True, facecolor="#FFFFFF", framealpha=0.9, loc="lower left")

    # Right Plot: Silhouette Sweep k=2..6
    ax2 = fig.add_axes([0.67, 0.505, 0.25, 0.305])
    ks = sorted(res.silhouette_by_k.keys())
    s_vals = [res.silhouette_by_k[k] for k in ks]
    s_cols = [TEAL if k == res.selected_k else "#94A3B8" for k in ks]
    bars = ax2.bar([f"k={k}" for k in ks], s_vals, color=s_cols, width=0.58)
    ax2.set_ylim(0, max(s_vals) * 1.24)
    ax2.set_ylabel("Silhouette Score", fontsize=8.0, fontweight="bold", color=NAVY)
    ax2.set_title("Silhouette Validation", fontsize=9.5, fontweight="bold", color=NAVY, pad=8)
    ax2.grid(axis="y", color="#EAE8E5", linestyle="--", linewidth=0.7)
    ax2.set_axisbelow(True)
    ax2.tick_params(axis="x", labelsize=7.5)
    ax2.spines[["top", "right"]].set_visible(False)
    for b, v in zip(bars, s_vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", fontsize=6.9, fontweight="bold", color=NAVY)

    # Archetype Profile Table
    fig.text(0.07, 0.435, "Discovered Strategy Archetypes Profiled Against Post-Hoc Olympic Outcomes", fontsize=10.5, fontweight="bold", color=NAVY)
    sum_df = res.summary_table
    rows_k = [[str(v) for v in row] for row in sum_df.to_numpy()]
    ax_t = fig.add_axes([0.07, 0.205, 0.86, 0.215])
    _add_table(
        ax_t,
        ["Archetype", "NOCs", "Med. Ath", "Med. Sp", "Fem %", "Medalling", "Medals", "Representative NOCs"],
        rows_k,
        col_widths=[0.24, 0.06, 0.08, 0.08, 0.08, 0.13, 0.08, 0.25],
        highlight_row=0,
        font_size=6.8,
    )

    p0 = sum_df.iloc[0]
    p1 = sum_df.iloc[1]
    rem_nocs = int(sum_df.iloc[2:]["NOCs"].sum())
    rem_meds = int(sum_df.iloc[2:]["Total Medals"].sum())
    tot_meds = max(int(sum_df["Total Medals"].sum()), 1)
    note = (
        f"Key Unsupervised Finding: Purely from pre-Games delegation structure without seeing a single medal outcome,\n"
        f"KMeans (k=4) isolates {int(p0['NOCs'])} Global Multi-Sport Powerhouses winning {int(p0['Total Medals'])} of {tot_meds:,} medals "
        f"({int(p0['Total Medals']) / tot_meds:.1%}),\n"
        f"separated cleanly from {int(p1['NOCs'])} Mid-Size Contenders ({int(p1['Total Medals'])} medals) and {rem_nocs} Compact / Micro delegations ({rem_meds} medals)."
    )
    fig.text(0.07, 0.165, note, fontsize=8.4, color=TEXT, va="top", linespacing=1.42)

    pdf.savefig(fig)
    plt.close(fig)


def _build_page_7_product_mlops_conclusion(pdf: PdfPages) -> None:
    fig = _new_a4_figure()
    _decorate_page(fig, "Section 7 · Product, MLOps & Conclusion", 7)

    fig.text(0.07, 0.905, "8. Interactive Application, MLOps & Engineering Governance", fontsize=14, fontweight="bold", color=NAVY)

    ax_t1 = fig.add_axes([0.07, 0.635, 0.86, 0.235])
    _add_table(
        ax_t1,
        ["Gradio Tab", "Key Visuals & Engineering Highlights"],
        [
            ["1. Overview", "5 live KPIs (incl. INA tally note), Gold-Silver-Bronze donut, Gold-first Top 10 stacked bar"],
            ["2. Global Analysis", "ISO-3 world map, treemap, Head-to-Head NOC 'Sports DNA' + KMeans PCA Clusters, 202 SVG flags"],
            ["3. Athletes", "Unique-code search, initials avatar card, explicit 'Not reported' sentinels, age violin, gender parity"],
            ["4. Competition", "35/35 Paris/France/Tahiti geocoded map, Gantt timeline, Tab-4 quarantined 'Path to the Podium'"],
            ["5. AI Prediction", "Zero-country_code preset loader, 5-fold range + 80% conformal band, SHAP + sensitivity curve, slices"],
        ],
        col_widths=[0.20, 0.80],
        font_size=7.6,
    )

    fig.text(0.07, 0.585, "9. Weights & Biases MLOps, Testing & Governance", fontsize=12.5, fontweight="bold", color=NAVY)
    mlops_txt = (
        "• W&B Tracking (paris2024-olympics-ml): Reproducible training scripts (src/ml/train.py, src/ml/regression.py) log\n"
        "  dataset Parquet snapshots, fold metrics, calibration plots, bounded hyperparameter sweep configs (src/ml/sweep.py),\n"
        "  registered .joblib artifacts, and fail-safe live inference telemetry (src/monitoring/wandb_logger.py).\n"
        "• Automated Verification & CI: GitHub Actions (.github/workflows/ci.yml) enforces compileall syntax verification,\n"
        "  offline leakage & conformal-math guards, and full Kaggle-backed pytest suites (tests/test_smoke.py,\n"
        "  tests/test_milestone2.py, tests/test_ml_pipeline.py).\n"
        "• Documentation & Ethics: Governed by formal docs/MODEL_CARD.md, docs/ASSET_ATTRIBUTION.md, and docs/decisions.md."
    )
    fig.text(0.07, 0.562, mlops_txt, fontsize=8.4, color=TEXT, va="top", linespacing=1.42)

    fig.text(0.07, 0.370, "10. Limitations & Reproducibility", fontsize=12.5, fontweight="bold", color=NAVY)
    lim_txt = (
        "• Scope Boundaries: Cross-sectional Paris 2024 model — does not forecast Los Angeles 2028 or prove causality.\n"
        "• Structural Blind Spots: No external world rankings/GDP priors exist; 1-2 event knockout sports have high draw noise.\n"
        "• Reproduce End-to-End:\n"
        "    1. pip install -r requirements.txt  &&  python scripts/download_data.py\n"
        "    2. python -m src.ml.train  &&  python -m src.ml.regression\n"
        "    3. pytest -v  &&  python scripts/generate_report.py  &&  python app.py"
    )
    fig.text(0.07, 0.345, lim_txt, fontsize=8.4, color=TEXT, va="top", linespacing=1.42)

    footer_box = plt.Rectangle(
        (0.07, 0.085), 0.86, 0.085, transform=fig.transFigure,
        facecolor=NAVY, edgecolor=TEAL, linewidth=1.2,
    )
    fig.add_artist(footer_box)
    fig.text(0.09, 0.140, "PUBLIC REPOSITORY & DOCUMENTATION", fontsize=8.0, fontweight="bold", color="#6CE5D8")
    fig.text(0.09, 0.108, "https://github.com/Bouchraamd/paris2024-olympics-analytics-ml", fontsize=11, fontweight="bold", color="#FFFFFF")

    pdf.savefig(fig)
    plt.close(fig)


def generate_technical_report(output_path: Path = DEFAULT_PDF_OUT) -> Path:
    """Build the multi-page SEDS technical PDF report from live project artifacts."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    clf, reg = _load_reports()

    athletes_df = load_athletes(include_alternates=False)
    nocs_df = load_noc_reference(represented_only=True)
    events_df = load_events()
    medals_df = load_medals()
    res_summary = load_sport_results_summary()
    n_res_rows = int(res_summary["stage_entries"].sum()) if not res_summary.empty else 21316
    n_ml_rows = int(clf.get("dataset_validation", {}).get("n_rows", 2059))

    with PdfPages(output_path) as pdf:
        _build_page_1_cover(
            pdf,
            n_athletes=len(athletes_df),
            n_nocs=len(nocs_df),
            n_events=len(events_df),
            n_medals=len(medals_df),
            n_ml_rows=n_ml_rows,
        )
        _build_page_2_data_audit(pdf, n_res_rows=n_res_rows)
        _build_page_3_classification(pdf, clf=clf)
        _build_page_4_regression_conformal_shap(pdf, clf=clf, reg=reg)
        _build_page_5_subgroups_residuals(pdf, clf=clf, reg=reg)
        _build_page_6_unsupervised_kmeans(pdf)
        _build_page_7_product_mlops_conclusion(pdf)

    return output_path


if __name__ == "__main__":
    out = generate_technical_report()
    print(f"Generated technical report: {out} ({out.stat().st_size:,} bytes)")
