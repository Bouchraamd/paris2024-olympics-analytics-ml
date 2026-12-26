"""Athletes tab: search, profile card with initials avatar, athlete medals, age & gender plots."""

from __future__ import annotations

import html
import re
from typing import Any, Callable

import gradio as gr
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.data_loader import load_athletes, load_medallists
from src.filters import GlobalFilters, filter_athletes, normalize_filters
from src.tabs.ui_theme import GENDER_COLORS, MEDAL_COLORS, PALETTE, apply_editorial_layout, empty_figure
from src.tabs.visual_assets import render_flag_svg, render_sport_icon_svg, render_sport_with_icon_html


MAX_DROPDOWN_CHOICES = 100


def _empty_figure(title: str, message: str = "No athletes match current filters.") -> go.Figure:
    """Return a clean empty Plotly figure with an explanatory annotation."""
    return empty_figure(title, message, height=390)


def filter_athletes_local(
    filters: GlobalFilters,
    search_query: str = "",
    gender_choice: str = "All",
    include_alternates: bool = True,
) -> pd.DataFrame:
    """Apply global (NOC, Sport) and local (search, gender, alternates) filters."""
    df = filter_athletes(
        load_athletes(include_alternates=include_alternates),
        filters,
    )
    if gender_choice and gender_choice != "All":
        df = df[df["gender_normalized"] == gender_choice]

    query = (search_query or "").strip().lower()
    if query:
        name_mask = df["name"].astype(str).str.lower().str.contains(query, regex=False)
        tv_mask = df["name_tv"].fillna("").astype(str).str.lower().str.contains(query, regex=False)
        code_mask = df["code"].astype(str).str.contains(query, regex=False)
        df = df[name_mask | tv_mask | code_mask]

    return df.sort_values(["name", "code"]).reset_index(drop=True)


def format_athlete_choice(row: pd.Series) -> str:
    """Format a unique human-readable selector label including athlete code."""
    return f"{row['name']} ({row['country_code']} · {row['primary_sport']} · #{int(row['code'])})"


def parse_athlete_code(choice: str | None) -> int | None:
    """Extract unique integer athlete code from a formatted selector label."""
    if not choice or "#" not in choice:
        return None
    tail = choice.rsplit("#", 1)[-1].rstrip(") ").strip()
    return int(tail) if tail.isdigit() else None


def _athlete_initials(name: str) -> str:
    """Compute 2-character initials for the placeholder avatar."""
    tokens = [part for part in str(name).replace("-", " ").split() if part]
    if not tokens:
        return "OA"
    if len(tokens) == 1:
        return tokens[0][:2].upper()
    return (tokens[0][0] + tokens[-1][0]).upper()


def get_athlete_medal_records(athlete_code: int) -> pd.DataFrame:
    """Fetch athlete-level medal records from medallists.csv keyed by code_athlete."""
    medallists_df = load_medallists(medallists_only=False)
    matches = medallists_df[medallists_df["code_athlete"] == athlete_code].copy()
    return matches.sort_values("medal_date", kind="stable").reset_index(drop=True)


def _clean_plain_text(raw: object) -> str:
    """Strip source markup tags and normalize separators as escaped plain text."""
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return ""
    unescaped = html.unescape(str(raw))
    text = re.sub(r"<[^>]+>", "; ", unescaped)
    parts = [part.strip() for part in text.split(";") if part.strip()]
    return html.escape("; ".join(parts))


def render_profile_card_html(
    athlete_row: pd.Series | None,
    medal_records: pd.DataFrame | None = None,
) -> str:
    """Render a clean athlete profile card with initials avatar and missing-value clarity."""
    if athlete_row is None:
        return (
            '<div style="padding:18px;border-radius:10px;border:1px dashed rgba(128,128,128,0.35);">'
            "No athlete matches the active filters. Clear or broaden your search to inspect a profile."
            "</div>"
        )

    name = html.escape(str(athlete_row["name"]))
    code = int(athlete_row["code"])
    initials = html.escape(_athlete_initials(str(athlete_row["name"])))
    country = html.escape(str(athlete_row["country"]))
    country_code = html.escape(str(athlete_row["country_code"]))
    gender = html.escape(str(athlete_row["gender_normalized"]))
    role = html.escape(str(athlete_row["function"]))
    is_current = bool(athlete_row.get("current", True))
    current_badge = (
        '<span style="display:inline-block;padding:2px 8px;border-radius:999px;font-size:11px;'
        'background:rgba(47,133,90,0.14);color:#276749;font-weight:600;">Status: Current</span>'
        if is_current
        else '<span style="display:inline-block;padding:2px 8px;border-radius:999px;font-size:11px;'
        'background:rgba(214,158,46,0.2);color:#975A16;font-weight:600;">'
        'Status: Inactive / Non-current</span>'
    )

    disciplines_list = list(athlete_row["disciplines_list"])
    disciplines_html = (
        " · ".join(render_sport_with_icon_html(d, size=14) for d in disciplines_list)
        if disciplines_list
        else "Not reported"
    )
    events = ", ".join(athlete_row["events_list"]) or "Not reported"

    age_val = f"{athlete_row['age']:.1f} yrs" if pd.notna(athlete_row["age"]) else "Not reported"
    birth_val = html.escape(str(athlete_row["birth_date"])) if pd.notna(athlete_row["birth_date"]) else "Not reported"
    height_val = f"{athlete_row['height_cm']:.0f} cm" if pd.notna(athlete_row["height_cm"]) else "Not reported"
    weight_val = f"{athlete_row['weight_kg']:.0f} kg" if pd.notna(athlete_row["weight_kg"]) else "Not reported"
    coach_raw = athlete_row.get("coach")
    coach_cleaned = _clean_plain_text(coach_raw)
    coach_val = coach_cleaned if coach_cleaned else "Not available in dataset"

    if medal_records is None or medal_records.empty:
        medals_html = (
            "<div style='font-size:13px;color:#44474E;'>"
            "No medal record found "
            "(absence of a medal does not imply non-participation)."
            "</div>"
        )
    else:
        items = []
        for _, m in medal_records.iterrows():
            badge_color = MEDAL_COLORS.get(str(m["medal_type"]), PALETTE["subtle"])
            status_note = "" if bool(m["is_medallist"]) else " <em>(non-medallist squad entry)</em>"
            items.append(
                f"<li><span style='display:inline-block;width:10px;height:10px;border-radius:50%;"
                f"background:{badge_color};margin-right:6px;'></span>"
                f"<strong>{html.escape(str(m['medal_type']))}</strong> — "
                f"{render_sport_icon_svg(str(m['discipline']), size=14)} "
                f"{html.escape(str(m['discipline']))}: {html.escape(str(m['event']))} "
                f"(<span class='tabular-nums'>{html.escape(str(m['medal_date']))}</span>){status_note}</li>"
            )
        medals_html = f"<ul style='margin:6px 0 0 4px;padding:0;list-style:none;'>{''.join(items)}</ul>"

    flag_svg = render_flag_svg(str(athlete_row["country_code"]))
    return f"""
    <div style="border:1px solid {PALETTE['border_subtle']};border-top:2px solid {PALETTE['navy']};border-radius:8px;padding:20px;background:{PALETTE['surface']};color:{PALETTE['text']};">
      <div style="display:flex;gap:16px;align-items:center;flex-wrap:wrap;margin-bottom:16px;">
        <div style="width:60px;height:60px;border-radius:50%;display:flex;align-items:center;justify-content:center;
                    font-size:20px;font-weight:700;background:{PALETTE['navy']};color:#FFFFFF;flex-shrink:0;"
             title="Initials placeholder (no image column in dataset)">{initials}</div>
        <div>
          <div style="font-size:20px;font-weight:700;color:{PALETTE['navy']};display:flex;align-items:center;gap:10px;flex-wrap:wrap;">
            <span>{name}</span>{current_badge}
          </div>
          <div style="font-size:13px;color:{PALETTE['muted']};margin-top:2px;">
            NOC: {flag_svg} <strong>{country} ({country_code})</strong> · Code: <code class="tabular-nums">#{code}</code> · Role: {role} · Gender: {gender}
          </div>
          <div style="font-size:11px;color:{PALETTE['subtle']};margin-top:2px;">Profile avatar uses initials placeholder (athlete image unavailable in source data).</div>
        </div>
      </div>
      <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:10px;font-size:13px;padding:12px;border-radius:6px;background:{PALETTE['surface_low']};border:1px solid {PALETTE['border_subtle']};">
        <div><strong>Disciplines:</strong> {disciplines_html}</div>
        <div><strong>Events:</strong> {html.escape(events)}</div>
        <div><strong>Age / Birth Date:</strong> <span class="tabular-nums">{age_val} ({birth_val})</span></div>
        <div><strong>Height:</strong> <span class="tabular-nums">{height_val}</span></div>
        <div><strong>Weight:</strong> <span class="tabular-nums">{weight_val}</span></div>
        <div><strong>Coach:</strong> {coach_val}</div>
      </div>
      <div style="margin-top:14px;padding-top:12px;border-top:1px solid {PALETTE['border_subtle']};font-size:13px;">
        <strong style="color:{PALETTE['navy']};">Athlete-Level Medal Records:</strong>
        {medals_html}
      </div>
    </div>
    """


def _build_age_violin_plot(athletes_df: pd.DataFrame) -> go.Figure:
    """Create violin + box plot of athlete ages by gender."""
    valid = athletes_df.dropna(subset=["age"]).copy()
    if valid.empty:
        return _empty_figure("Age Distribution by Gender")

    fig = px.violin(
        valid,
        x="gender_normalized",
        y="age",
        color="gender_normalized",
        box=True,
        points="outliers",
        color_discrete_map=GENDER_COLORS,
        title=f"Age Distribution by Gender (n={len(valid):,})",
        labels={"gender_normalized": "Gender", "age": "Age (years)"},
    )
    return apply_editorial_layout(
        fig,
        height=400,
        show_legend=False,
        margin={"t": 55, "l": 24, "r": 20, "b": 44},
    )


def _build_gender_by_sport_plot(athletes_df: pd.DataFrame) -> go.Figure:
    """Create grouped gender bar chart across top 15 sports in filtered pool."""
    if athletes_df.empty:
        return _empty_figure("Gender Distribution Across Top Sports")

    top_sports = athletes_df["primary_sport"].value_counts().head(15).index.tolist()
    subset = athletes_df[athletes_df["primary_sport"].isin(top_sports)]
    grouped = (
        subset.groupby(["primary_sport", "gender_normalized"], as_index=False)
        .size()
        .rename(columns={"size": "athletes"})
    )
    fig = px.bar(
        grouped,
        x="primary_sport",
        y="athletes",
        color="gender_normalized",
        barmode="group",
        category_orders={"primary_sport": top_sports},
        color_discrete_map=GENDER_COLORS,
        title="Gender Split — Top 15 Sports",
        labels={"primary_sport": "Primary Sport", "athletes": "Athletes", "gender_normalized": "Gender"},
    )
    fig.update_layout(xaxis_tickangle=-30)
    return apply_editorial_layout(
        fig,
        height=400,
        legend_position="top",
        margin={"t": 72, "l": 24, "r": 20, "b": 70},
    )


def _render_pool_summary(df: pd.DataFrame) -> str:
    """Summarize filtered athlete count, non-current rows, and physical availability."""
    total = len(df)
    if total == 0:
        return "### Athletes Explorer\nNo athlete records match the current filters."

    actual = int((~df["is_alternate"]).sum())
    alternates = int(df["is_alternate"].sum())
    non_current = int((~df["current"].astype(bool)).sum())
    valid_h = int(df["height_cm"].notna().sum())
    valid_w = int(df["weight_kg"].notna().sum())
    shown = min(total, MAX_DROPDOWN_CHOICES)
    return (
        f"### Athletes Explorer\n"
        f"- **Matching records:** `{total:,}` (`{actual:,}` competing athletes, `{alternates:,}` alternates, `{non_current}` non-current) · "
        f"Dropdown shows top `{shown}` sorted by name.\n"
        f"- **Measurement availability:** Height reported for `{valid_h:,}` / `{total:,}` "
        f"(`{100*valid_h/total:.1f}%`); Weight reported for `{valid_w:,}` / `{total:,}` "
        f"(`{100*valid_w/total:.1f}%`). Unavailable measurements are shown as not reported. "
        f"Next, open **Competition** to see when and where these sports and medal events took place."
    )


def _refresh_view(
    filters: GlobalFilters,
    search_query: str,
    gender_choice: str,
    include_alternates: bool,
    selected_code: int | None = None,
) -> tuple[str, Any, str, go.Figure, go.Figure, int | None]:
    """Compute filtered athlete pool, selector choices, profile card, and charts."""
    filtered = filter_athletes_local(
        filters=filters,
        search_query=search_query,
        gender_choice=gender_choice,
        include_alternates=include_alternates,
    )
    summary_md = _render_pool_summary(filtered)
    age_fig = _build_age_violin_plot(filtered)
    gender_fig = _build_gender_by_sport_plot(filtered)

    if filtered.empty:
        dropdown_upd = gr.Dropdown(choices=[], value=None)
        profile_html = render_profile_card_html(None, None)
        return summary_md, dropdown_upd, profile_html, age_fig, gender_fig, None

    top_rows = filtered.head(MAX_DROPDOWN_CHOICES)
    choices = [format_athlete_choice(row) for _, row in top_rows.iterrows()]
    top_codes = [int(c) for c in top_rows["code"].tolist()]
    if selected_code in top_codes:
        idx = top_codes.index(selected_code)
        chosen = choices[idx]
        selected_row = top_rows.iloc[idx]
    else:
        chosen = choices[0]
        selected_row = top_rows.iloc[0]
    chosen_code = int(selected_row["code"])
    medals_for_athlete = get_athlete_medal_records(chosen_code)
    profile_html = render_profile_card_html(selected_row, medals_for_athlete)
    dropdown_upd = gr.Dropdown(choices=choices, value=chosen)
    return summary_md, dropdown_upd, profile_html, age_fig, gender_fig, chosen_code


def update(
    filters: GlobalFilters,
    search_query: str = "",
    gender_choice: str = "All",
    include_alternates: bool = True,
) -> tuple[Any, ...]:
    """Pure update entry point (also used directly in automated tests)."""
    summary_md, dropdown_upd, profile_html, age_fig, gender_fig, _ = _refresh_view(
        filters=filters,
        search_query=search_query,
        gender_choice=gender_choice,
        include_alternates=include_alternates,
        selected_code=None,
    )
    return summary_md, dropdown_upd, profile_html, age_fig, gender_fig


def _on_controls_or_global_change(
    search_query: str,
    gender_choice: str,
    include_alternates: bool,
    selected_code: int | None,
    nocs: list[str] | None,
    sports: list[str] | None,
    medal_types: list[str] | None,
) -> tuple[str, Any, str, go.Figure, go.Figure, int | None]:
    """Unified callback keeping local athlete controls and global filters synchronized."""
    filters = normalize_filters(nocs, sports, medal_types)
    return _refresh_view(
        filters=filters,
        search_query=search_query,
        gender_choice=gender_choice,
        include_alternates=include_alternates,
        selected_code=selected_code,
    )


def _on_athlete_selected(selected_choice: str | None) -> tuple[str, int | None]:
    """Render profile card when user selects a different athlete from the dropdown."""
    code = parse_athlete_code(selected_choice)
    if code is None:
        return render_profile_card_html(None, None), None
    all_athletes = load_athletes(include_alternates=True)
    match = all_athletes[all_athletes["code"] == code]
    if match.empty:
        return render_profile_card_html(None, None), None
    row = match.iloc[0]
    medals_for_athlete = get_athlete_medal_records(code)
    return render_profile_card_html(row, medals_for_athlete), code


def build(
    filter_inputs: list[Any] | None = None,
    demo: gr.Blocks | None = None,
) -> tuple[list[Any], Callable[[GlobalFilters], tuple[Any, ...]]]:
    """Build the Athletes tab and wire synchronized local + global controls."""
    selected_code_state = gr.State(None)
    summary_md = gr.Markdown()

    with gr.Row():
        search_box = gr.Textbox(
            label="Search Athlete Name or Code",
            placeholder="e.g. MARCHAND, BILES, DJOKOVIC, 1532872",
            lines=1,
            max_lines=1,
            scale=2,
        )
        gender_radio = gr.Radio(
            choices=["All", "Male", "Female"],
            value="All",
            label="Gender Filter",
            scale=1,
        )
        alternates_cb = gr.Checkbox(
            value=True,
            label="Include Alternates (189)",
            scale=1,
        )

    athlete_dropdown = gr.Dropdown(
        choices=[],
        allow_custom_value=True,
        label="Select Athlete Profile (Top 100 Matches)",
        interactive=True,
    )
    profile_html = gr.HTML()

    with gr.Row():
        age_plot = gr.Plot(label="Age Distribution", show_label=False)
        gender_sport_plot = gr.Plot(label="Gender by Sport", show_label=False)

    local_controls = [search_box, gender_radio, alternates_cb]
    local_outputs = [
        summary_md,
        athlete_dropdown,
        profile_html,
        age_plot,
        gender_sport_plot,
        selected_code_state,
    ]

    if filter_inputs is not None:
        all_inputs = local_controls + [selected_code_state] + list(filter_inputs)
        for ctrl in local_controls + list(filter_inputs):
            ctrl.change(
                fn=_on_controls_or_global_change,
                inputs=all_inputs,
                outputs=local_outputs,
            )
        if demo is not None:
            demo.load(
                fn=_on_controls_or_global_change,
                inputs=all_inputs,
                outputs=local_outputs,
            )
    else:
        for ctrl in local_controls:
            ctrl.change(
                fn=lambda q, g, alt, sc: _refresh_view(GlobalFilters(), q, g, alt, sc),
                inputs=local_controls + [selected_code_state],
                outputs=local_outputs,
            )

    athlete_dropdown.change(
        fn=_on_athlete_selected,
        inputs=[athlete_dropdown],
        outputs=[profile_html, selected_code_state],
    )

    return local_outputs[:-1], update
