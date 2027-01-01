"""Unsupervised KMeans + 2D PCA delegation strategy clustering across all 206 Paris 2024 NOCs.

Clusters are fit strictly on leak-free pre-Games delegation structure features
(roster scale, sport breadth, athletes per sport, and gender parity), then
profiled post-hoc against actual medal outcomes and OOF conformal surprises.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.ml.config import RANDOM_STATE


CLUSTER_FEATURE_NAMES: tuple[str, ...] = (
    "log_n_athletes",
    "n_sports",
    "log_athletes_per_sport",
    "gender_balance",
)

CLUSTER_K_RANGE: tuple[int, ...] = (2, 3, 4, 5, 6)
DEFAULT_N_CLUSTERS: int = 4

CLUSTER_PALETTE: list[str] = [
    "#001432",  # Parisian Navy (largest scale tier)
    "#006A63",  # Olympic Teal (mid-size contenders)
    "#B58516",  # Podium Gold (balanced compact)
    "#5B6573",  # Cool Slate (micro / skewed compact)
    "#9B5A2E",  # Warm Bronze
    "#6B46C1",  # Accent Violet
]


@dataclass(frozen=True)
class NocClusteringResult:
    """Bundled output of unsupervised KMeans + 2D PCA NOC strategy clustering."""

    noc_table: pd.DataFrame
    summary_table: pd.DataFrame
    silhouette_by_k: dict[int, float]
    selected_k: int
    optimal_k: int
    selected_silhouette: float
    pca_variance_ratio: tuple[float, float]
    cluster_colors: dict[str, str]


def build_clustering_feature_matrix(noc_df: pd.DataFrame) -> pd.DataFrame:
    """Construct the leak-free pre-Games structural matrix for NOC clustering."""
    if noc_df.empty:
        return pd.DataFrame(columns=list(CLUSTER_FEATURE_NAMES))

    n_athletes = noc_df["n_athletes"].astype(float).clip(lower=0.0)
    n_sports = noc_df["n_sports"].astype(float).clip(lower=0.0)
    pct_female = noc_df["pct_female"].astype(float).clip(0.0, 1.0)
    ath_per_sport = n_athletes / np.maximum(n_sports, 1.0)
    gender_balance = 1.0 - 2.0 * np.abs(pct_female - 0.5)

    return pd.DataFrame(
        {
            "log_n_athletes": np.log1p(n_athletes),
            "n_sports": n_sports,
            "log_athletes_per_sport": np.log1p(ath_per_sport),
            "gender_balance": gender_balance,
        },
        index=noc_df.index,
    )


def _assign_archetype_labels(
    summary_raw: pd.DataFrame,
    n_clusters: int,
) -> dict[int, str]:
    """Deterministically name each raw KMeans cluster from its structural centroid."""
    ordered = summary_raw.sort_values(
        by=["median_athletes", "median_sports", "mean_gender_balance", "raw_cluster"],
        ascending=[False, False, False, True],
    ).reset_index(drop=True)

    preset_names: dict[int, list[str]] = {
        2: ["Broad & Mid-Size Delegations", "Compact / Specialty Delegations"],
        3: [
            "Multi-Sport & Contender Powers",
            "Balanced Compact Delegations",
            "Micro / Skewed Delegations",
        ],
        4: [
            "Global Multi-Sport Powerhouses",
            "Mid-Size & Specialist Contenders",
            "Balanced Compact Delegations",
            "Micro / Skewed Delegations",
        ],
    }

    labels: dict[int, str] = {}
    names = preset_names.get(n_clusters)
    for rank_idx, row in ordered.iterrows():
        raw_id = int(row["raw_cluster"])
        if names is not None and rank_idx < len(names):
            labels[raw_id] = names[rank_idx]
        else:
            labels[raw_id] = f"Tier {rank_idx + 1} ({int(round(row['median_athletes']))} med. ath.)"
    return labels


def fit_noc_strategy_clusters(
    dna_df: pd.DataFrame,
    n_clusters: int = DEFAULT_N_CLUSTERS,
    k_candidates: Sequence[int] = CLUSTER_K_RANGE,
    random_state: int = RANDOM_STATE,
) -> NocClusteringResult:
    """Fit Standardized KMeans + 2D PCA across all represented NOCs cleanly."""
    if dna_df.empty:
        return NocClusteringResult(
            noc_table=pd.DataFrame(),
            summary_table=pd.DataFrame(),
            silhouette_by_k={},
            selected_k=n_clusters,
            optimal_k=n_clusters,
            selected_silhouette=0.0,
            pca_variance_ratio=(0.0, 0.0),
            cluster_colors={},
        )

    work = dna_df.copy().reset_index(drop=True)
    X_df = build_clustering_feature_matrix(work)
    X_scaled = StandardScaler().fit_transform(X_df.to_numpy(dtype=float))

    pca = PCA(n_components=2, random_state=random_state)
    coords = pca.fit_transform(X_scaled)
    var_ratio = (float(pca.explained_variance_ratio_[0]), float(pca.explained_variance_ratio_[1]))

    work["pca_1"] = np.round(coords[:, 0], 4)
    work["pca_2"] = np.round(coords[:, 1], 4)
    work["athletes_per_sport"] = np.round(
        work["n_athletes"].astype(float) / np.maximum(work["n_sports"].astype(float), 1.0),
        2,
    )
    work["gender_balance"] = np.round(
        np.clip(1.0 - 2.0 * np.abs(work["pct_female"].astype(float) - 0.5), 0.0, 1.0),
        3,
    )

    n_samples = len(work)
    valid_ks = [k for k in sorted(set(k_candidates)) if 2 <= k < n_samples]
    k_eff = int(max(2, min(int(n_clusters), n_samples - 1)))
    if k_eff not in valid_ks:
        valid_ks = sorted(set(valid_ks + [k_eff]))

    sil_scores: dict[int, float] = {}
    models_by_k: dict[int, np.ndarray] = {}
    for k in valid_ks:
        km = KMeans(n_clusters=k, n_init=20, random_state=random_state)
        raw_labels = km.fit_predict(X_scaled)
        models_by_k[k] = raw_labels
        sil_scores[k] = round(float(silhouette_score(X_scaled, raw_labels)), 4)

    optimal_k = max(sil_scores, key=lambda k: (sil_scores[k], -k))
    work["raw_cluster"] = models_by_k[k_eff].astype(int)

    summary_raw = (
        work.groupby("raw_cluster", as_index=False)
        .agg(
            nocs=("noc_code", "count"),
            median_athletes=("n_athletes", "median"),
            max_athletes=("n_athletes", "max"),
            median_sports=("n_sports", "median"),
            mean_gender_balance=("gender_balance", "mean"),
            mean_pct_female=("pct_female", "mean"),
            median_medals=("Total", "median"),
            total_medals=("Total", "sum"),
            medalling_nocs=("Total", lambda s: int((s > 0).sum())),
        )
    )

    label_map = _assign_archetype_labels(summary_raw, k_eff)
    work["cluster_label"] = work["raw_cluster"].map(label_map)

    summary_raw["Archetype"] = summary_raw["raw_cluster"].map(label_map)
    summary_raw = summary_raw.sort_values(
        by=["median_athletes", "median_sports", "mean_gender_balance"],
        ascending=[False, False, False],
    ).reset_index(drop=True)

    ordered_labels = summary_raw["Archetype"].tolist()
    color_map = {
        lbl: CLUSTER_PALETTE[idx % len(CLUSTER_PALETTE)]
        for idx, lbl in enumerate(ordered_labels)
    }

    examples_by_label: dict[str, str] = {}
    for lbl in ordered_labels:
        sub = work[work["cluster_label"] == lbl].sort_values(
            by=["Total", "n_athletes", "country"],
            ascending=[False, False, True],
        )
        examples_by_label[lbl] = ", ".join(sub["noc_code"].head(5).tolist())

    summary_display = pd.DataFrame(
        {
            "Strategy Archetype": summary_raw["Archetype"],
            "NOCs": summary_raw["nocs"].astype(int),
            "Med. Athletes": np.round(summary_raw["median_athletes"], 1),
            "Med. Sports": np.round(summary_raw["median_sports"], 1),
            "Mean Female %": [f"{v:.1%}" for v in summary_raw["mean_pct_female"]],
            "Medalling NOCs": [
                f"{int(m)}/{int(n)} ({(m / max(n, 1)):.0%})"
                for m, n in zip(summary_raw["medalling_nocs"], summary_raw["nocs"])
            ],
            "Total Medals": summary_raw["total_medals"].astype(int),
            "Representative NOCs": [examples_by_label[lbl] for lbl in ordered_labels],
        }
    )

    return NocClusteringResult(
        noc_table=work,
        summary_table=summary_display,
        silhouette_by_k=sil_scores,
        selected_k=k_eff,
        optimal_k=optimal_k,
        selected_silhouette=sil_scores.get(k_eff, 0.0),
        pca_variance_ratio=var_ratio,
        cluster_colors=color_map,
    )
