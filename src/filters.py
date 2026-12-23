"""Global filter state and DataFrame filtering helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import pandas as pd


DEFAULT_MEDAL_TYPES: tuple[str, ...] = ("Gold Medal", "Silver Medal", "Bronze Medal")


@dataclass(frozen=True)
class GlobalFilters:
    """Global dashboard filter values propagated across analytic tabs.

    Empty lists for any field signify **no restriction** on that dimension.
    """

    nocs: list[str] = field(default_factory=list)
    sports: list[str] = field(default_factory=list)
    medal_types: list[str] = field(default_factory=lambda: list(DEFAULT_MEDAL_TYPES))


def normalize_filters(
    nocs: Iterable[str] | None,
    sports: Iterable[str] | None,
    medal_types: Iterable[str] | None,
) -> GlobalFilters:
    """Normalize Gradio component values into a typed ``GlobalFilters`` object."""
    return GlobalFilters(
        nocs=[str(x) for x in (nocs or []) if x],
        sports=[str(x) for x in (sports or []) if x],
        medal_types=[str(x) for x in (medal_types or []) if x],
    )


def filter_medals(df: pd.DataFrame, filters: GlobalFilters) -> pd.DataFrame:
    """Filter event-level medals or medallists DataFrame by NOC, sport, and medal type.

    Empty filter lists mean no restriction on that dimension.
    """
    filtered = df
    if filters.nocs and "country_code" in filtered.columns:
        filtered = filtered[filtered["country_code"].isin(filters.nocs)]

    sport_col = "sport" if "sport" in filtered.columns else "discipline"
    if filters.sports and sport_col in filtered.columns:
        filtered = filtered[filtered[sport_col].isin(filters.sports)]

    if filters.medal_types and "medal_type" in filtered.columns:
        filtered = filtered[filtered["medal_type"].isin(filters.medal_types)]

    return filtered.copy()


def filter_athletes(df: pd.DataFrame, filters: GlobalFilters) -> pd.DataFrame:
    """Filter athletes DataFrame by NOC and sport (disciplines list).

    Medal type filters are intentionally not applied because ``athletes.csv``
    does not carry a medal attribute.
    """
    filtered = df
    if filters.nocs and "country_code" in filtered.columns:
        filtered = filtered[filtered["country_code"].isin(filters.nocs)]

    if filters.sports:
        selected = set(filters.sports)
        if "disciplines_list" in filtered.columns:
            mask = filtered["disciplines_list"].apply(
                lambda items: bool(selected.intersection(items))
            )
            filtered = filtered[mask]
        elif "primary_sport" in filtered.columns:
            filtered = filtered[filtered["primary_sport"].isin(selected)]

    return filtered.copy()


def filter_schedules(df: pd.DataFrame, filters: GlobalFilters) -> pd.DataFrame:
    """Filter competition schedules DataFrame by sport only.

    NOC and medal type filters are intentionally not applied because
    ``schedules.csv`` represents session schedules rather than NOC or medal rows.
    """
    filtered = df
    sport_col = "sport" if "sport" in filtered.columns else "discipline"
    if filters.sports and sport_col in filtered.columns:
        filtered = filtered[filtered[sport_col].isin(filters.sports)]
    return filtered.copy()


def filter_events(df: pd.DataFrame, filters: GlobalFilters) -> pd.DataFrame:
    """Filter competition events catalog DataFrame by sport only.

    NOC and medal type filters are intentionally not applied because
    ``events.csv`` is a sport-event catalog independent of NOCs and medal tiers.
    """
    filtered = df
    sport_col = "sport" if "sport" in filtered.columns else "discipline"
    if filters.sports and sport_col in filtered.columns:
        filtered = filtered[filtered[sport_col].isin(filters.sports)]
    return filtered.copy()
