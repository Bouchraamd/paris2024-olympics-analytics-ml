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
DATA_REF_DIR = PROJECT_ROOT / "data" / "reference"
OLYMPICS_REFERENCE_DATE = pd.Timestamp("2024-07-26")

# Mapping from athlete/medal gender encodings to canonical analytical labels.
# Mixed ('X') and Open ('O') event gender codes are preserved explicitly.
GENDER_NORMALIZATION_MAP: dict[str, str] = {
    "Male": "Male",
    "Female": "Female",
    "M": "Male",
    "W": "Female",
    "X": "X",
    "O": "O",
}

# Verified mapping from schedules.csv venue names to canonical venues.csv names,
# established directly from schedules.location_description and venues.tag.
VERIFIED_VENUE_MAP: dict[str, str] = {
    "BMX Stadium": "Saint-Quentin-en-Yvelines BMX Stadium",
    "Champ-de-Mars Arena": "Champ de Mars Arena",
    "Chateauroux Shooting Ctr": "Chateauroux Shooting Centre",
    "La Chapelle Arena": "Porte de La Chapelle Arena",
    "La Concorde 1": "La Concorde",
    "La Concorde 2": "La Concorde",
    "La Concorde 3": "La Concorde",
    "La Concorde 4": "La Concorde",
    "Le Bourget Climbing Venue": "Le Bourget Sport Climbing Venue",
    "Le Golf National": "Golf National",
    "National Velodrome": "Saint-Quentin-en-Yvelines Velodrome",
    "Nautical St - Flat water": "Vaires-sur-Marne Nautical Stadium",
    "Nautical St - White water": "Vaires-sur-Marne Nautical Stadium",
    "Roland-Garros Stadium": "Stade Roland-Garros",
    "South Paris Arena 1": "South Paris Arena",
    "South Paris Arena 4": "South Paris Arena",
    "South Paris Arena 6": "South Paris Arena",
}

CEREMONY_DISCIPLINES: frozenset[str] = frozenset(
    {"Opening Ceremony", "Closing Ceremony"}
)

# Verified sport-name aliases in schedules_preliminary.csv -> events.csv['sport']
PRELIMINARY_SPORT_ALIAS_MAP: dict[str, str] = {
    "Basketball 3x3": "3x3 Basketball",
    "Trampoline": "Trampoline Gymnastics",
}


def _parse_list_column(value: Any) -> list[str]:
    """Safely parse stringified Python lists such as \"['Wrestling']\" or \"[Athletics]\"."""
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
            inner = text[1:-1].strip()
            if not inner:
                return []
            return [part.strip().strip("'\"") for part in inner.split(",") if part.strip()]
    return [text]


def normalize_gender_value(value: Any) -> Any:
    """Normalize athlete ('Male'/'Female') and medal ('M'/'W'/'X'/'O') gender values.

    Does not force 'X' (Mixed) or 'O' (Open) into binary categories.
    """
    if pd.isna(value):
        return np.nan
    key = str(value).strip()
    return GENDER_NORMALIZATION_MAP.get(key, key)


def _apply_canonical_country_labels(df: pd.DataFrame, nocs_df: pd.DataFrame) -> pd.DataFrame:
    """Normalize display country labels using nocs.csv while preserving raw values.

    Resolves known inconsistencies such as CAF ('Centr Afric Re' -> 'Centr Afric Rep').
    """
    if "country" not in df.columns or "country_code" not in df.columns:
        return df
    noc_country_map = nocs_df.set_index("code")["country"].to_dict()
    df["country_raw"] = df["country"]
    df["country"] = df["country_code"].map(noc_country_map).fillna(df["country"])
    return df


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


@lru_cache(maxsize=2)
def load_athletes(include_alternates: bool = True) -> pd.DataFrame:
    """Load cleaned athletes DataFrame preserving raw fields and adding analytical flags.

    Args:
        include_alternates: If True (default), returns all 11,113 records.
            If False, excludes 'Alternate Athlete' rows (returns 10,924 actual athletes).
    """
    df = load_raw_table("athletes").copy()
    nocs_df = load_raw_table("nocs")
    df = _apply_canonical_country_labels(df, nocs_df)

    df["is_alternate"] = df["function"] == "Alternate Athlete"
    df["gender_normalized"] = df["gender"].apply(normalize_gender_value)
    df["disciplines_list"] = df["disciplines"].apply(_parse_list_column)
    df["events_list"] = df["events"].apply(_parse_list_column)
    df["primary_sport"] = df["disciplines_list"].apply(
        lambda items: items[0] if items else "Unknown"
    )
    df["birth_date_dt"] = pd.to_datetime(df["birth_date"], errors="coerce")
    df["age"] = (
        (OLYMPICS_REFERENCE_DATE - df["birth_date_dt"]).dt.days / 365.25
    ).round(1)
    # 0.0 represents unavailable height/weight in the Kaggle export; retain all rows.
    df["height_cm"] = df["height"].replace(0.0, np.nan)
    df["weight_kg"] = df["weight"].replace(0.0, np.nan)

    if not include_alternates:
        df = df[~df["is_alternate"]].copy()
    return df


@lru_cache(maxsize=1)
def load_medals() -> pd.DataFrame:
    """Load cleaned event-level medals DataFrame (1,044 rows from medals.csv)."""
    df = load_raw_table("medals").copy()
    nocs_df = load_raw_table("nocs")
    df = _apply_canonical_country_labels(df, nocs_df)
    df["medal_date_dt"] = pd.to_datetime(df["medal_date"], errors="coerce")
    df["sport"] = df["discipline"]
    df["gender_normalized"] = df["gender"].apply(normalize_gender_value)
    return df


@lru_cache(maxsize=2)
def load_medallists(medallists_only: bool = False) -> pd.DataFrame:
    """Load athlete-level medallist records (kept separate from event-level medals).

    Args:
        medallists_only: If False (default), preserves all 2,315 rows including
            the 47 team-event rows with ``is_medallist == False``. If True,
            returns only rows with ``is_medallist == True`` (2,268 rows).
    """
    df = load_raw_table("medallists").copy()
    nocs_df = load_raw_table("nocs")
    df = _apply_canonical_country_labels(df, nocs_df)
    df["medal_date_dt"] = pd.to_datetime(df["medal_date"], errors="coerce")
    df["sport"] = df["discipline"]
    df["gender_normalized"] = df["gender"].apply(normalize_gender_value)
    if medallists_only:
        df = df[df["is_medallist"] == True].copy()  # noqa: E712
    return df


@lru_cache(maxsize=1)
def load_medals_total() -> pd.DataFrame:
    """Load country-level medal tally DataFrame (92 rows, 1,043 total medals)."""
    return load_raw_table("medals_total").copy()


def get_medal_tally_discrepancies() -> pd.DataFrame:
    """Return NOCs where medals.csv event counts differ from medals_total.csv."""
    medals_df = load_medals()
    tally_df = load_medals_total()

    by_noc = (
        medals_df.pivot_table(
            index="country_code",
            columns="medal_type",
            aggfunc="size",
            fill_value=0,
        )
        .reset_index()
    )
    for col in ("Gold Medal", "Silver Medal", "Bronze Medal"):
        if col not in by_noc.columns:
            by_noc[col] = 0
    by_noc["Total_medals"] = (
        by_noc["Gold Medal"] + by_noc["Silver Medal"] + by_noc["Bronze Medal"]
    )

    merged = tally_df.merge(
        by_noc,
        on="country_code",
        how="outer",
        suffixes=("_tally", "_medals"),
    )
    mask = (
        (merged["Total"].fillna(-1) != merged["Total_medals"].fillna(-1))
        | (merged["Gold Medal_tally"].fillna(-1) != merged["Gold Medal_medals"].fillna(-1))
        | (merged["Silver Medal_tally"].fillna(-1) != merged["Silver Medal_medals"].fillna(-1))
        | (merged["Bronze Medal_tally"].fillna(-1) != merged["Bronze Medal_medals"].fillna(-1))
    )
    return merged.loc[mask].reset_index(drop=True)


@lru_cache(maxsize=2)
def load_nocs(represented_only: bool = False) -> pd.DataFrame:
    """Load NOC reference DataFrame distinguishing the 206 represented NOCs from 224 total.

    Args:
        represented_only: If False (default), returns all 224 reference NOCs with
            an ``is_represented`` flag. If True, returns only the 206 NOCs
            represented in ``athletes.csv``.
    """
    df = load_raw_table("nocs").copy()
    athletes_raw = load_raw_table("athletes")
    represented_codes = set(athletes_raw["country_code"].dropna().astype(str))
    df["is_represented"] = df["code"].isin(represented_codes)
    if represented_only:
        df = df[df["is_represented"]].copy()
    return df


@lru_cache(maxsize=1)
def load_events() -> pd.DataFrame:
    """Load competition events catalog DataFrame (329 events across 45 sports)."""
    return load_raw_table("events").copy()


@lru_cache(maxsize=8)
def load_schedules(
    deduplicate: bool = True,
    include_cancelled: bool = True,
    include_ceremonies: bool = True,
) -> pd.DataFrame:
    """Load competition schedule DataFrame with explicit duplicate and status handling.

    Args:
        deduplicate: If True (default), drops the 8 exact duplicate rows in
            ``schedules.csv`` (all cancelled Sailing sessions at Marseille Marina),
            keeping the first occurrence. Set False to retain all 3,895 raw rows.
        include_cancelled: If False, excludes rows with ``status == 'CANCELLED'``.
        include_ceremonies: If False, excludes Opening/Closing Ceremony rows.
    """
    df = load_raw_table("schedules").copy()
    if deduplicate:
        df = df.drop_duplicates(keep="first").copy()

    df["start_date_dt"] = pd.to_datetime(df["start_date"], errors="coerce", utc=True)
    df["end_date_dt"] = pd.to_datetime(df["end_date"], errors="coerce", utc=True)
    df["sport"] = df["discipline"]
    df["is_cancelled"] = df["status"] == "CANCELLED"
    df["is_ceremony"] = df["discipline"].isin(CEREMONY_DISCIPLINES)
    df["venue_raw"] = df["venue"]
    df["venue_canonical"] = df["venue"].replace(VERIFIED_VENUE_MAP)

    if not include_cancelled:
        df = df[~df["is_cancelled"]].copy()
    if not include_ceremonies:
        df = df[~df["is_ceremony"]].copy()
    return df


@lru_cache(maxsize=1)
def load_venues() -> pd.DataFrame:
    """Load venues DataFrame with parsed sports list."""
    df = load_raw_table("venues").copy()
    df["sports_list"] = df["sports"].apply(_parse_list_column)
    return df


@lru_cache(maxsize=2)
def load_noc_reference(
    represented_only: bool = False,
    ref_dir: Path = DATA_REF_DIR,
) -> pd.DataFrame:
    """Load static NOC -> ISO-3 & Continent reference dataset."""
    path = ref_dir / "noc_country_continent.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing reference dataset: {path}")
    df = pd.read_csv(path, keep_default_na=False)
    df["is_represented_2024"] = df["is_represented_2024"].astype(bool)
    if represented_only:
        df = df[df["is_represented_2024"]].copy()
    return df


@lru_cache(maxsize=1)
def load_venue_coordinates(ref_dir: Path = DATA_REF_DIR) -> pd.DataFrame:
    """Load verified Paris 2024 venue coordinates reference dataset."""
    path = ref_dir / "venue_coordinates.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing reference dataset: {path}")
    return pd.read_csv(path)


@lru_cache(maxsize=1)
def load_venues_with_coordinates() -> pd.DataFrame:
    """Merge venues.csv with verified coordinates, preserving unmapped venues."""
    venues_df = load_venues()
    coords_df = load_venue_coordinates()
    merged = venues_df.merge(
        coords_df[["venue", "latitude", "longitude", "cluster_zone", "city", "coord_status"]],
        on="venue",
        how="left",
    )
    merged["has_coordinates"] = (
        merged["latitude"].notna() & merged["longitude"].notna()
    )
    return merged


@lru_cache(maxsize=2)
def load_preliminary_schedules(deduplicate: bool = True) -> pd.DataFrame:
    """Load preliminary UTC schedule table with optional exact deduplication."""
    df = load_raw_table("schedules_preliminary").copy()
    if deduplicate:
        df = df.drop_duplicates(keep="first").copy()
    df["date_start_utc_dt"] = pd.to_datetime(
        df["date_start_utc"], errors="coerce", utc=True
    )
    df["date_end_utc_dt"] = pd.to_datetime(
        df["date_end_utc"], errors="coerce", utc=True
    )
    df["sport_clean"] = (
        df["sport"].astype(str).str.strip().replace(PRELIMINARY_SPORT_ALIAS_MAP)
    )
    return df


def get_filter_options(represented_only: bool = True) -> dict[str, list[str]]:
    """Return sorted unique values for the global Gradio filter controls.

    By default, ``nocs`` includes only the 206 represented NOCs rather than
    all 224 reference NOC rows.
    """
    nocs_df = load_nocs(represented_only=represented_only)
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


@lru_cache(maxsize=1)
def load_sport_results_summary() -> pd.DataFrame:
    """Summarize tournament stage depth across all 45 sport results CSVs.

    Intended strictly for descriptive competition analytics (never ML features,
    as ``results/*.csv`` records mid-tournament and final outcomes).
    """
    results_dir = DATA_RAW_DIR / "results"
    if not results_dir.exists():
        return pd.DataFrame(
            columns=[
                "sport",
                "events",
                "stage_entries",
                "participants",
                "distinct_stages",
                "multi_stage_events",
                "avg_rounds_per_entry",
            ]
        )

    files = sorted(results_dir.glob("*.csv"))
    if not files:
        return pd.DataFrame()

    frames = [
        pd.read_csv(
            fp,
            usecols=["discipline_name", "event_name", "stage", "participant_code"],
            low_memory=False,
        )
        for fp in files
    ]
    df = pd.concat(frames, ignore_index=True)
    df["entry_key"] = df["event_name"].astype(str) + "::" + df["participant_code"].astype(str)

    ev_stages = (
        df.groupby(["discipline_name", "event_name"], as_index=False)["stage"]
        .nunique()
        .rename(columns={"stage": "n_event_stages"})
    )
    ev_summary = ev_stages.groupby("discipline_name", as_index=False).agg(
        multi_stage_events=("n_event_stages", lambda s: int((s >= 2).sum())),
    )
    sport_agg = df.groupby("discipline_name", as_index=False).agg(
        events=("event_name", "nunique"),
        stage_entries=("entry_key", "size"),
        participants=("entry_key", "nunique"),
        distinct_stages=("stage", "nunique"),
    )
    merged = sport_agg.merge(ev_summary, on="discipline_name", how="left").rename(
        columns={"discipline_name": "sport"}
    )
    merged["avg_rounds_per_entry"] = (
        merged["stage_entries"] / merged["participants"].clip(lower=1)
    ).round(2)
    return merged.sort_values(
        ["avg_rounds_per_entry", "stage_entries"], ascending=[False, False]
    ).reset_index(drop=True)
