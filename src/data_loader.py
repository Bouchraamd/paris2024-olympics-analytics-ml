"""Shared cached data loading and cleaning utilities for Paris 2024 datasets."""

from __future__ import annotations

import ast
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
OLYMPICS_REFERENCE_DATE = pd.Timestamp("2024-07-26")


def _parse_list_column(value: Any) -> list[str]:
    """Safely parse stringified Python lists such as \"['Wrestling']\"."""
    if isinstance(value, list):
        return [str(item) for item in value]
    if pd.isna(value):
        return []
    text = str(value).strip()
    if not text:
        return []
    if text.startswith("[") and text.endswith("]"):
        try:
            parsed = ast.literal_eval(text)
            if isinstance(parsed, list):
                return [str(item) for item in parsed]
        except (ValueError, SyntaxError):
            pass
    return [text]


def _read_raw_csv(filename: str, data_dir: Path = DATA_RAW_DIR) -> pd.DataFrame:
    """Load a raw CSV from ``data/raw`` with an informative error if missing."""
    path = data_dir / filename
    if not path.exists():
        raise FileNotFoundError(
            f"Missing raw dataset file: {path}. "
            "Run `python scripts/download_data.py` first."
        )
    return pd.read_csv(path)


@lru_cache(maxsize=16)
def load_raw_table(table_name: str, data_dir: Path = DATA_RAW_DIR) -> pd.DataFrame:
    """Load and cache any raw CSV table by stem name (e.g. 'athletes')."""
    filename = table_name if table_name.endswith(".csv") else f"{table_name}.csv"
    return _read_raw_csv(filename, data_dir=data_dir)


@lru_cache(maxsize=1)
def load_athletes() -> pd.DataFrame:
    """Load cleaned athletes DataFrame with parsed disciplines and computed age."""
    df = load_raw_table("athletes").copy()
    df["disciplines_list"] = df["disciplines"].apply(_parse_list_column)
    df["events_list"] = df["events"].apply(_parse_list_column)
    df["primary_sport"] = df["disciplines_list"].apply(
        lambda items: items[0] if items else "Unknown"
    )
    df["birth_date_dt"] = pd.to_datetime(df["birth_date"], errors="coerce")
    df["age"] = (
        (OLYMPICS_REFERENCE_DATE - df["birth_date_dt"]).dt.days / 365.25
    ).round(1)
    # 0.0 represents unavailable height/weight in the Kaggle export
    df["height_cm"] = df["height"].replace(0.0, np.nan)
    df["weight_kg"] = df["weight"].replace(0.0, np.nan)
    return df


@lru_cache(maxsize=1)
def load_medals() -> pd.DataFrame:
    """Load cleaned event-level medals DataFrame."""
    df = load_raw_table("medals").copy()
    df["medal_date_dt"] = pd.to_datetime(df["medal_date"], errors="coerce")
    df["sport"] = df["discipline"]
    return df


@lru_cache(maxsize=1)
def load_medallists() -> pd.DataFrame:
    """Load cleaned athlete-level medallists DataFrame."""
    df = load_raw_table("medallists").copy()
    df["medal_date_dt"] = pd.to_datetime(df["medal_date"], errors="coerce")
    df["sport"] = df["discipline"]
    return df


@lru_cache(maxsize=1)
def load_medals_total() -> pd.DataFrame:
    """Load country-level medal tally DataFrame."""
    return load_raw_table("medals_total").copy()


@lru_cache(maxsize=1)
def load_nocs() -> pd.DataFrame:
    """Load NOC reference DataFrame."""
    return load_raw_table("nocs").copy()


@lru_cache(maxsize=1)
def load_events() -> pd.DataFrame:
    """Load competition events DataFrame."""
    return load_raw_table("events").copy()


@lru_cache(maxsize=1)
def load_schedules() -> pd.DataFrame:
    """Load competition schedule DataFrame with parsed timestamps."""
    df = load_raw_table("schedules").copy()
    df["start_date_dt"] = pd.to_datetime(df["start_date"], errors="coerce", utc=True)
    df["end_date_dt"] = pd.to_datetime(df["end_date"], errors="coerce", utc=True)
    df["sport"] = df["discipline"]
    return df


@lru_cache(maxsize=1)
def load_venues() -> pd.DataFrame:
    """Load venues DataFrame with parsed sports list."""
    df = load_raw_table("venues").copy()
    df["sports_list"] = df["sports"].apply(_parse_list_column)
    return df


def get_filter_options() -> dict[str, list[str]]:
    """Return sorted unique values for the global Gradio filter controls."""
    nocs_df = load_nocs()
    events_df = load_events()
    medals_df = load_medals()

    noc_options = sorted(
        nocs_df["code"].dropna().astype(str).unique().tolist()
    )
    sport_options = sorted(
        events_df["sport"].dropna().astype(str).unique().tolist()
    )
    medal_options = ["Gold Medal", "Silver Medal", "Bronze Medal"]
    if not medals_df.empty:
        available = medals_df["medal_type"].dropna().unique().tolist()
        medal_options = [m for m in medal_options if m in available] or sorted(available)

    return {
        "nocs": noc_options,
        "sports": sport_options,
        "medal_types": medal_options,
    }
