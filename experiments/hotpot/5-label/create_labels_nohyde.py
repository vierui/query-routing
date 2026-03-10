#!/usr/bin/env python3
"""
Re-labeling for no-HyDE config space: {C0, C2, C3, C6}.

Reads existing aggregated_sessions.parquet, filters to non-HyDE configs,
and creates new labels + features using the same cheapest-acceptable logic.

Usage:
    cd src/lkc-llm
    uv run python scripts/experiments/hotpot/5-label/create_labels_nohyde.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).parent.resolve()
HOTPOT_DIR = SCRIPT_DIR.parent
OUTPUT_DIR = HOTPOT_DIR / "output" / "label"

QUALITY_METRIC_PRIMARY = "factual_correctness"
QUALITY_METRIC_SECONDARY = "faithfulness"

DEFAULT_TAU_PRIMARY = 0.7
DEFAULT_TAU_SECONDARY = 0.7

NOHYDE_CONFIG_IDS = ["C0", "C2", "C3", "C6"]

DECISION_FEATURES = [
    "q_len_tokens", "q_len_chars", "num_sentences",
    "q_qword", "q_has_date_entity", "q_has_number_entity",
    "q_ner_count", "q_ner_type_diversity",
    "q_is_definition", "q_is_list_request",
    "q_has_logical_operator", "has_math", "has_code",
    "constraint_count", "reasoning_marker",
    "q_emb_norm", "q_emb_top1_sim_to_centroid",
    "q_emb_top2_sim_to_centroid", "q_emb_sim_gap_top1_top2",
    "q_sem_cluster_id", "q_np_count", "q_content_word_ratio", "q_multi_entity",
]


def pick_cheapest(configs_df: pd.DataFrame) -> str:
    if configs_df.empty:
        return None
    return configs_df.sort_values("energy_total_j").iloc[0]["config_id"]


def pick_best_quality(configs_df: pd.DataFrame) -> str:
    if configs_df.empty:
        return None
    sorted_df = configs_df.sort_values(
        [QUALITY_METRIC_PRIMARY, QUALITY_METRIC_SECONDARY],
        ascending=[False, False]
    )
    return sorted_df.iloc[0]["config_id"]


def create_labels(
    df: pd.DataFrame,
    tau_primary: float = DEFAULT_TAU_PRIMARY,
    tau_secondary: float = DEFAULT_TAU_SECONDARY,
) -> pd.DataFrame:
    print(f"\n=== Creating No-HyDE Labels ({QUALITY_METRIC_PRIMARY}>={tau_primary}, "
          f"{QUALITY_METRIC_SECONDARY}>={tau_secondary}) ===")
    print(f"    Config space: {NOHYDE_CONFIG_IDS}\n")

    df_valid = df[
        df[QUALITY_METRIC_PRIMARY].notna() &
        df[QUALITY_METRIC_SECONDARY].notna()
    ].copy()
    if df_valid.empty:
        print("  No sessions with quality data!")
        return pd.DataFrame()

    df_valid["passes"] = (
        (df_valid[QUALITY_METRIC_PRIMARY] >= tau_primary) &
        (df_valid[QUALITY_METRIC_SECONDARY] >= tau_secondary)
    )

    labels = []
    for query_id in df_valid["query_id"].unique():
        query_configs = df_valid[df_valid["query_id"] == query_id]
        query_type = query_configs.iloc[0]["query_type"]

        configs_evaluated = query_configs["config_id"].unique().tolist()
        num_configs = len(configs_evaluated)

        passing = query_configs[query_configs["passes"]]
        num_pass = len(passing)
        num_fail = len(query_configs) - num_pass

        if num_pass > 0:
            label_config = pick_cheapest(passing)
            label_session = passing[passing["config_id"] == label_config]
            if label_session.empty:
                label_session = passing.sort_values("energy_total_j").iloc[[0]]
        else:
            label_config = pick_best_quality(query_configs)
            label_session = query_configs[query_configs["config_id"] == label_config]
            if label_session.empty:
                label_session = query_configs.iloc[[0]]

        # Reference energy: C6 is the most expensive non-HyDE config
        c6_energy = df[
            (df["config_id"] == "C6") & (df["query_id"] == query_id)
        ]["energy_total_j"].mean()
        label_energy = label_session.iloc[0].get("energy_total_j", 0)
        if c6_energy and c6_energy > 0 and label_energy:
            energy_savings_pct = (1 - label_energy / c6_energy) * 100
        else:
            energy_savings_pct = 0

        labels.append({
            "query_id": query_id,
            "query_type": query_type,
            "label_config_id": label_config,
            "num_configs_evaluated": num_configs,
            "configs_evaluated": configs_evaluated,
            "num_passing": num_pass,
            "num_failing": num_fail,
            "energy_savings_pct": energy_savings_pct,
            "session_id": label_session.iloc[0]["session_id"],
            QUALITY_METRIC_SECONDARY: label_session.iloc[0].get(QUALITY_METRIC_SECONDARY),
            QUALITY_METRIC_PRIMARY: label_session.iloc[0].get(QUALITY_METRIC_PRIMARY),
        })

    labels_df = pd.DataFrame(labels)

    print(f"  Created labels for {len(labels_df)} queries")
    print(f"\n  Label distribution:")
    dist = labels_df["label_config_id"].value_counts().sort_index()
    for config_id in NOHYDE_CONFIG_IDS:
        count = (labels_df["label_config_id"] == config_id).sum()
        pct = count / len(labels_df) * 100 if len(labels_df) > 0 else 0
        print(f"    {config_id}: {count:4d} ({pct:5.1f}%)")
    print(f"\n  Mean energy savings vs C6: {labels_df['energy_savings_pct'].mean():.1f}%")
    print(f"  Queries with passing config: {labels_df['num_passing'].gt(0).sum()} "
          f"({labels_df['num_passing'].gt(0).mean()*100:.1f}%)")

    return labels_df


def compute_oracle_metrics(df: pd.DataFrame, labels_df: pd.DataFrame) -> None:
    """Compute and print oracle analysis for {C0, C2, C3, C6}."""
    print("\n=== Oracle Analysis (No-HyDE Space) ===\n")

    labeled_qids = labels_df["query_id"].unique()
    n_queries = len(labeled_qids)

    # Oracle pass rate
    oracle_pass = labels_df["num_passing"].gt(0).mean()
    print(f"  Oracle pass rate: {oracle_pass:.3f} ({oracle_pass*100:.1f}%)")

    # Oracle energy (mean energy of oracle-selected configs)
    oracle_energy = labels_df.merge(
        df[["session_id", "energy_total_j"]], on="session_id", how="left"
    )["energy_total_j"].mean()

    # Static config energies
    for cid in NOHYDE_CONFIG_IDS:
        static_energy = df[
            df["config_id"] == cid
        ]["energy_total_j"].mean()
        static_pass = df[
            (df["config_id"] == cid) &
            (df["factual_correctness"] >= DEFAULT_TAU_PRIMARY) &
            (df["faithfulness"] >= DEFAULT_TAU_SECONDARY)
        ].shape[0] / df[df["config_id"] == cid].shape[0]
        print(f"  Static {cid}: energy={static_energy:.1f} J, pass_rate={static_pass:.3f}")

    print(f"  Oracle:     energy={oracle_energy:.1f} J")

    c6_energy = df[df["config_id"] == "C6"]["energy_total_j"].mean()
    if c6_energy > 0:
        savings = (1 - oracle_energy / c6_energy) * 100
        print(f"  Oracle savings vs Static C6: {savings:.1f}%")

    # Query decomposition
    all_pass = labels_df[labels_df["num_passing"] == len(NOHYDE_CONFIG_IDS)]
    all_fail = labels_df[labels_df["num_passing"] == 0]
    config_diverse = labels_df[
        (labels_df["num_passing"] > 0) &
        (labels_df["num_passing"] < len(NOHYDE_CONFIG_IDS))
    ]

    print(f"\n  Query decomposition:")
    print(f"    All-pass (any config acceptable):  {len(all_pass):4d} ({len(all_pass)/n_queries*100:.1f}%)")
    print(f"    All-fail (no config acceptable):   {len(all_fail):4d} ({len(all_fail)/n_queries*100:.1f}%)")
    print(f"    Config-diverse (routing valuable):  {len(config_diverse):4d} ({len(config_diverse)/n_queries*100:.1f}%)")

    # Label distribution among config-diverse queries
    if len(config_diverse) > 0:
        diverse_dist = labels_df[labels_df["query_id"].isin(config_diverse["query_id"])]["label_config_id"].value_counts()
        print(f"\n  Label distribution (config-diverse queries only):")
        for cid in NOHYDE_CONFIG_IDS:
            count = diverse_dist.get(cid, 0)
            pct = count / len(config_diverse) * 100
            print(f"    {cid}: {count:4d} ({pct:5.1f}%)")


def load_prefeatures() -> pd.DataFrame:
    prefeatures_path = HOTPOT_DIR / "4-prefeatures" / "query_prefeatures.jsonl"
    print(f"Loading {prefeatures_path}...")
    rows = []
    with open(prefeatures_path) as f:
        for line in f:
            rows.append(json.loads(line))
    df = pd.DataFrame(rows)
    if "q_emb" in df.columns:
        df = df.drop(columns=["q_emb"])
    print(f"  Loaded {len(df)} query features")
    return df


def separate_features(
    df: pd.DataFrame,
    labels_df: pd.DataFrame,
) -> pd.DataFrame:
    """Create decision-time features merged with labels."""
    print("\n=== Separating Features ===\n")

    labeled_queries = labels_df["query_id"].unique()
    prefeatures = load_prefeatures()
    prefeatures_labeled = prefeatures[prefeatures["query_id"].isin(labeled_queries)]

    decision_cols = ["query_id", "query_type"] + [
        c for c in DECISION_FEATURES if c in prefeatures_labeled.columns
    ]
    features_decision = prefeatures_labeled[decision_cols].copy()
    features_decision = features_decision.merge(
        labels_df[["query_id", "label_config_id"]],
        on="query_id"
    )

    print(f"  Decision-time features: {len(features_decision)} rows, "
          f"{len(decision_cols)-1} features + label")

    return features_decision


def main():
    print("=" * 60)
    print("No-HyDE Re-labeling Pipeline (HotpotQA)")
    print(f"  Config space: {NOHYDE_CONFIG_IDS}")
    print(f"  Primary metric:   {QUALITY_METRIC_PRIMARY} >= {DEFAULT_TAU_PRIMARY}")
    print(f"  Secondary metric: {QUALITY_METRIC_SECONDARY} >= {DEFAULT_TAU_SECONDARY}")
    print("=" * 60)

    # 1. Load aggregated sessions
    parquet_path = OUTPUT_DIR / "aggregated_sessions.parquet"
    print(f"\nLoading {parquet_path}...")
    df = pd.read_parquet(parquet_path)
    print(f"  Loaded {len(df)} sessions ({df['query_id'].nunique()} queries × "
          f"{df['config_id'].nunique()} configs)")

    # 2. Filter to non-HyDE configs
    df_nohyde = df[df["config_id"].isin(NOHYDE_CONFIG_IDS)].copy()
    print(f"  Filtered to non-HyDE: {len(df_nohyde)} sessions ({df_nohyde['query_id'].nunique()} queries × "
          f"{df_nohyde['config_id'].nunique()} configs)")

    # 3. Create labels
    labels_df = create_labels(df_nohyde)

    # 4. Oracle analysis
    compute_oracle_metrics(df_nohyde, labels_df)

    # 5. Feature separation
    features_decision = separate_features(df_nohyde, labels_df)

    # 6. Save
    print("\n=== Saving Outputs ===\n")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    labels_df.to_parquet(OUTPUT_DIR / "labels_nohyde.parquet", index=False)
    print(f"  Saved labels_nohyde.parquet ({len(labels_df)} rows)")

    features_decision.to_parquet(OUTPUT_DIR / "features_decision_nohyde.parquet", index=False)
    print(f"  Saved features_decision_nohyde.parquet ({len(features_decision)} rows)")

    print("\nDone.")


if __name__ == "__main__":
    main()
