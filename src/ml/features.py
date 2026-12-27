"""Dataset construction, target validation, and leakage-safe feature selection.

Implements the Milestone 3B NOC x Sport binary medal classification dataset:
- Unit of observation: one participating country's delegation in one sport
  (n = 2,059 across 206 represented NOCs and 45 sports).
- Authoritative target: medals.csv (1,044 event-level medals, preserving INA's
  Badminton Women's Singles Bronze).
- Strict pre-event feature rules: excludes ``country_code``, excludes
  ``n_unique_events_entered`` from primary features (available only for explicit
  ablation), and forbids all post-event/MNAR/administrative leakage columns.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.data_loader import (
    load_athletes,
    load_events,
    load_medals,
    load_noc_reference,
    load_nocs,
)
from src.ml.config import (
    ABLATION_EXTRA_FEATURE,
    ABLATION_FEATURES,
    FORBIDDEN_LEAKAGE_COLUMNS,
    GROUP_COLUMN,
    PRIMARY_FEATURES,
    RANDOM_STATE,
    TARGET_COLUMN,
)


@dataclass(frozen=True)
class DelegationValidationSummary:
    """Audit record confirming all 2,059 observations are real delegations."""

    n_rows: int
    n_nocs: int
    n_disciplines: int
    n_positive: int
    n_negative: int
    positive_rate: float
    total_medals_covered: int
    alternate_only_delegations: int
    unmatched_medal_delegations: int


def _normalize_discipline_name(val: object) -> str:
    """Normalize bracketed discipline artifacts (e.g., '[Athletics]' -> 'Athletics')."""
    return str(val).strip().strip("[]").strip()


def get_sport_event_counts() -> dict[str, int]:
    """Return official pre-Games event count per sport from events.csv."""
    events_df = load_events()
    counts = events_df.groupby("sport", sort=True).size().to_dict()
    return {str(k): int(v) for k, v in counts.items()}


def validate_participating_delegations(df: pd.DataFrame | None = None) -> DelegationValidationSummary:
    """Validate the 2,059 NOC x Sport observations against athletes and medals tables."""
    athletes_actual = load_athletes(include_alternates=False)
    athletes_all = load_athletes(include_alternates=True)
    medals_df = load_medals()

    actual_pairs = {
        (str(r.country_code), _normalize_discipline_name(d))
        for r in athletes_actual.itertuples()
        for d in r.disciplines_list
        if _normalize_discipline_name(d)
    }
    all_pairs = {
        (str(r.country_code), _normalize_discipline_name(d))
        for r in athletes_all.itertuples()
        for d in r.disciplines_list
        if _normalize_discipline_name(d)
    }
    medal_pairs = {
        (str(r.country_code), _normalize_discipline_name(r.discipline))
        for r in medals_df.itertuples()
    }

    alt_only = len(all_pairs - actual_pairs)
    unmatched_medals = len(medal_pairs - actual_pairs)

    if alt_only != 0:
        raise ValueError(f"Found {alt_only} delegations represented only by alternates.")
    if unmatched_medals != 0:
        raise ValueError(f"Found {unmatched_medals} medal delegations missing from athletes_actual.")

    if df is None:
        df = build_noc_sport_dataset(validate=False)

    if len(df) != len(actual_pairs):
        raise ValueError(f"Dataset length mismatch: {len(df)} vs {len(actual_pairs)} unique pairs.")
    if df[["country_code", "discipline"]].duplicated().any():
        raise ValueError("Duplicate (country_code, discipline) rows detected.")

    n_pos = int(df[TARGET_COLUMN].sum())
    n_neg = int(len(df) - n_pos)
    return DelegationValidationSummary(
        n_rows=int(len(df)),
        n_nocs=int(df["country_code"].nunique()),
        n_disciplines=int(df["discipline"].nunique()),
        n_positive=n_pos,
        n_negative=n_neg,
        positive_rate=float(n_pos / len(df)),
        total_medals_covered=int(df["n_medals"].sum()),
        alternate_only_delegations=alt_only,
        unmatched_medal_delegations=unmatched_medals,
    )


def build_noc_sport_dataset(validate: bool = True) -> pd.DataFrame:
    """Build the 2,059-row Paris 2024 NOC x Sport delegation classification dataset."""
    athletes = load_athletes(include_alternates=False).copy()
    medals = load_medals().copy()
    nocs = load_nocs(represented_only=True)[["code", "country"]].rename(
        columns={"code": "country_code", "country": "noc_country"}
    )
    noc_ref = load_noc_reference()[["noc_code", "continent"]].rename(
        columns={"noc_code": "country_code"}
    )

    athletes["disciplines_clean"] = athletes["disciplines_list"].apply(
        lambda lst: [_normalize_discipline_name(x) for x in lst if _normalize_discipline_name(x)]
    )

    # NOC-level pre-Games scale features computed across each NOC's actual roster
    noc_summary = (
        athletes.groupby("country_code", sort=True)
        .agg(
            noc_total_athletes=("code", "nunique"),
            noc_n_sports=(
                "disciplines_clean",
                lambda s: len({d for lst in s for d in lst}),
            ),
        )
        .reset_index()
    )

    exploded = athletes[
        ["code", "country_code", "gender", "age", "disciplines_clean", "events_list"]
    ].explode("disciplines_clean")
    exploded = exploded.rename(columns={"disciplines_clean": "discipline"})
    exploded = exploded[exploded["discipline"].notna() & (exploded["discipline"] != "")].copy()

    # Deterministic aggregation per (country_code, discipline)
    delegations = (
        exploded.groupby(["country_code", "discipline"], sort=True)
        .agg(
            n_athletes=("code", "nunique"),
            pct_female=("gender", lambda s: float((s == "Female").mean())),
            mean_age=("age", "mean"),
            std_age=("age", lambda s: float(np.std(s.dropna(), ddof=0)) if s.notna().any() else 0.0),
            n_unique_events_entered=(
                "events_list",
                lambda s: int(len({str(ev).strip() for lst in s for ev in lst if str(ev).strip()})),
            ),
        )
        .reset_index()
    )
    delegations["is_host"] = (delegations["country_code"] == "FRA").astype(int)
    sport_event_counts = get_sport_event_counts()
    delegations["sport_n_events"] = delegations["discipline"].map(sport_event_counts)
    if delegations["sport_n_events"].isna().any():
        missing_sports = sorted(
            delegations.loc[delegations["sport_n_events"].isna(), "discipline"].unique().tolist()
        )
        raise ValueError(f"Missing events.csv sport event counts for: {missing_sports}")
    delegations["sport_n_events"] = delegations["sport_n_events"].astype(int)

    delegations = delegations.merge(noc_summary, on="country_code", how="left")
    delegations = delegations.merge(noc_ref, on="country_code", how="left")
    delegations = delegations.merge(nocs, on="country_code", how="left")
    delegations["continent"] = delegations["continent"].fillna("Unmapped")
    delegations["country"] = delegations["noc_country"].fillna(delegations["country_code"])
    delegations = delegations.drop(columns=["noc_country"])

    # Target construction from authoritative medals.csv (1,044 rows)
    medal_counts = (
        medals.groupby(["country_code", "discipline"], sort=True)
        .size()
        .rename("n_medals")
        .reset_index()
    )
    delegations = delegations.merge(
        medal_counts, on=["country_code", "discipline"], how="left"
    )
    delegations["n_medals"] = delegations["n_medals"].fillna(0).astype(int)
    delegations[TARGET_COLUMN] = (delegations["n_medals"] >= 1).astype(int)

    ordered_cols = [
        "country_code",
        "country",
        "discipline",
        "continent",
        "is_host",
        "sport_n_events",
        "n_athletes",
        "noc_total_athletes",
        "noc_n_sports",
        "pct_female",
        "mean_age",
        "std_age",
        ABLATION_EXTRA_FEATURE,
        "n_medals",
        TARGET_COLUMN,
    ]
    delegations = (
        delegations[ordered_cols]
        .sort_values(["country_code", "discipline"])
        .reset_index(drop=True)
    )

    if validate:
        validate_participating_delegations(delegations)
    return delegations


def assert_no_leakage_columns(
    columns: Sequence[str],
    allow_ablation: bool = False,
) -> None:
    """Raise ValueError if any forbidden or non-approved column is requested."""
    col_set = set(columns)
    leaked = sorted(col_set & FORBIDDEN_LEAKAGE_COLUMNS)
    if leaked:
        raise ValueError(f"Forbidden leakage/identifier columns in features: {leaked}")
    if not allow_ablation and ABLATION_EXTRA_FEATURE in col_set:
        raise ValueError(
            f"'{ABLATION_EXTRA_FEATURE}' is restricted to ablation experiments only."
        )
    allowed = set(ABLATION_FEATURES if allow_ablation else PRIMARY_FEATURES)
    unexpected = sorted(col_set - allowed)
    if unexpected:
        raise ValueError(f"Unapproved feature columns requested: {unexpected}")


def prepare_features(
    df: pd.DataFrame,
    feature_columns: Sequence[str] | None = None,
    allow_ablation: bool = False,
) -> tuple[pd.DataFrame, pd.Series | None]:
    """Validate and extract feature matrix X and optional target series y."""
    cols = list(feature_columns or (ABLATION_FEATURES if allow_ablation else PRIMARY_FEATURES))
    assert_no_leakage_columns(cols, allow_ablation=allow_ablation)

    missing = [col for col in cols if col not in df.columns]
    if missing:
        raise ValueError(f"Missing expected feature columns: {missing}")

    X = df[cols].copy()
    if X.isna().any().any():
        bad = X.columns[X.isna().any()].tolist()
        raise ValueError(f"Unexpected missing values in pre-event features: {bad}")

    y = df[TARGET_COLUMN].astype(int).copy() if TARGET_COLUMN in df.columns else None
    return X, y


def make_country_grouped_holdout(
    df: pd.DataFrame,
    n_splits: int = 5,
    holdout_fold: int = 0,
    random_state: int = RANDOM_STATE,
    group_col: str = GROUP_COLUMN,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create a deterministic country-grouped 80/20 stratified train/holdout split."""
    sgkf = StratifiedGroupKFold(
        n_splits=n_splits, shuffle=True, random_state=random_state
    )
    splits = list(sgkf.split(df, df[TARGET_COLUMN], groups=df[group_col]))
    train_idx, holdout_idx = splits[holdout_fold]
    train_df = df.iloc[train_idx].reset_index(drop=True)
    holdout_df = df.iloc[holdout_idx].reset_index(drop=True)
    assert_group_isolation(train_df, holdout_df, group_col=group_col)
    return train_df, holdout_df


def assert_group_isolation(
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    group_col: str = GROUP_COLUMN,
) -> None:
    """Assert zero overlap of group identifiers between train and eval partitions."""
    train_groups = set(train_df[group_col].astype(str))
    eval_groups = set(eval_df[group_col].astype(str))
    overlap = train_groups & eval_groups
    if overlap:
        raise AssertionError(
            f"Group leakage detected on '{group_col}': {len(overlap)} overlapping groups."
        )


def build_ui_lookup_tables(df: pd.DataFrame | None = None) -> tuple[dict[str, dict], dict[tuple[str, str], dict]]:
    """Build NOC metadata and (NOC, Sport) pre-event defaults for the Gradio UI."""
    if df is None:
        df = build_noc_sport_dataset(validate=False)

    noc_meta: dict[str, dict] = {}
    for noc, grp in df.groupby("country_code", sort=True):
        row0 = grp.iloc[0]
        noc_meta[str(noc)] = {
            "country": str(row0["country"]),
            "continent": str(row0["continent"]),
            "is_host": int(row0["is_host"]),
            "noc_total_athletes": int(row0["noc_total_athletes"]),
            "noc_n_sports": int(row0["noc_n_sports"]),
            "sports": sorted(grp["discipline"].astype(str).unique().tolist()),
        }

    pair_defaults: dict[tuple[str, str], dict] = {}
    for row in df.itertuples():
        pair_defaults[(str(row.country_code), str(row.discipline))] = {
            "discipline": str(row.discipline),
            "continent": str(row.continent),
            "is_host": int(row.is_host),
            "sport_n_events": int(row.sport_n_events),
            "n_athletes": int(row.n_athletes),
            "noc_total_athletes": int(row.noc_total_athletes),
            "noc_n_sports": int(row.noc_n_sports),
            "pct_female": round(float(row.pct_female), 3),
            "mean_age": round(float(row.mean_age), 2),
            "std_age": round(float(row.std_age), 2),
            "actual_participated": True,
        }
    return noc_meta, pair_defaults
