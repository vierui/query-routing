#!/usr/bin/env python3
"""
Labeling Pipeline for HotpotQA.

Reads aggregated_sessions.parquet and query_prefeatures.jsonl, creates:
- Per-query labels at all threshold combinations (threshold_labels)
- Per-query labels at default thresholds with full metadata (labels)
- Threshold sensitivity aggregate statistics
- Feature separation (decision-time vs oracle)

Usage:
    cd src/lkc-llm
    uv run python scripts/experiments/hotpot/dataset/src/create_labels.py

Requires:
    aggregate_sessions.py must be run first (aggregated_sessions.parquet)
    build_prefeatures.py must be run first (query_prefeatures.jsonl)
"""

import json
from enum import Enum
from itertools import product
from pathlib import Path

import pandas as pd
from tqdm import tqdm

# =============================================================================
# Configuration
# =============================================================================

SCRIPT_DIR = Path(__file__).parent.resolve()   # hotpot/5-label/
HOTPOT_DIR = SCRIPT_DIR.parent                 # hotpot/
OUTPUT_DIR = HOTPOT_DIR / "output" / "label"

# Quality gate — change based on model 27 diagnostic results
QUALITY_METRIC_PRIMARY = "factual_correctness"
QUALITY_METRIC_SECONDARY = "faithfulness"

# Threshold grid for sensitivity analysis
THRESHOLD_GRID = {
    "tau_primary": [0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0],
    "tau_secondary": [0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0],
}

DEFAULT_TAU_PRIMARY = 0.7
DEFAULT_TAU_SECONDARY = 0.7

CONFIGS = {
    "C0": {"hyde": False, "reranking": False, "search_type": "dense"},
    "C1": {"hyde": True, "reranking": False, "search_type": "dense"},
    "C2": {"hyde": False, "reranking": True, "search_type": "dense"},
    "C3": {"hyde": False, "reranking": False, "search_type": "hybrid"},
    "C4": {"hyde": True, "reranking": True, "search_type": "dense"},
    "C5": {"hyde": True, "reranking": False, "search_type": "hybrid"},
    "C6": {"hyde": False, "reranking": True, "search_type": "hybrid"},
    "C7": {"hyde": True, "reranking": True, "search_type": "hybrid"},
}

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


class LabelQuality(str, Enum):
    COMPLETE = "complete"
    PARTIAL = "partial"
    SINGLE = "single"
    MISSING = "missing"


# =============================================================================
# Quality Filtering
# =============================================================================

def passes_quality(primary: float, secondary: float,
                   tau_primary: float, tau_secondary: float) -> bool:
    if pd.isna(primary) or pd.isna(secondary):
        return False
    return primary >= tau_primary and secondary >= tau_secondary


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


# =============================================================================
# Internal Labeling (per threshold combo)
# =============================================================================

def create_labels_internal(
    df: pd.DataFrame,
    tau_primary: float,
    tau_secondary: float,
) -> pd.DataFrame:
    df_valid = df[
        df[QUALITY_METRIC_PRIMARY].notna() &
        df[QUALITY_METRIC_SECONDARY].notna()
    ].copy()
    if df_valid.empty:
        return pd.DataFrame()

    df_valid["passes"] = (
        (df_valid[QUALITY_METRIC_PRIMARY] >= tau_primary) &
        (df_valid[QUALITY_METRIC_SECONDARY] >= tau_secondary)
    )

    labels = []
    for query_id in df_valid["query_id"].unique():
        query_configs = df_valid[df_valid["query_id"] == query_id]
        passing = query_configs[query_configs["passes"]]
        num_passing = len(passing)

        if num_passing > 0:
            label_config = pick_cheapest(passing)
        else:
            label_config = pick_best_quality(query_configs)

        label_session = query_configs[query_configs["config_id"] == label_config]
        if label_session.empty:
            label_session = query_configs.iloc[[0]]

        labels.append({
            "query_id": query_id,
            "session_id": label_session.iloc[0]["session_id"],
            "label_config_id": label_config,
            "num_passing": num_passing,
            "had_passing_config": num_passing > 0,
        })

    return pd.DataFrame(labels)


# =============================================================================
# Threshold Sensitivity
# =============================================================================

def run_threshold_sensitivity(
    df: pd.DataFrame,
    threshold_grid: dict[str, list],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    print("\n=== Threshold Sensitivity Analysis ===\n")

    results = []
    all_labels = []

    df_valid = df[
        df[QUALITY_METRIC_PRIMARY].notna() &
        df[QUALITY_METRIC_SECONDARY].notna()
    ]

    # C7 energy per query (reference)
    c7_energy = (
        df[df["config_id"] == "C7"]
        .groupby("query_id")["energy_total_j"]
        .mean()
        .rename("c7_energy_j")
    )
    c7_energy_global = df[df["config_id"] == "C7"]["energy_total_j"].mean()

    combos = list(product(threshold_grid["tau_primary"],
                          threshold_grid["tau_secondary"]))

    for tau_p, tau_s in tqdm(combos, desc="Threshold combos"):
        df_iter = df_valid.copy()
        df_iter["passes"] = (
            (df_iter[QUALITY_METRIC_PRIMARY] >= tau_p) &
            (df_iter[QUALITY_METRIC_SECONDARY] >= tau_s)
        )

        num_pass = df_iter["passes"].sum()
        num_fail = len(df_iter) - num_pass

        labels = create_labels_internal(df_iter, tau_p, tau_s)
        labels["tau_primary"] = tau_p
        labels["tau_secondary"] = tau_s
        all_labels.append(labels)

        label_dist = labels["label_config_id"].value_counts(normalize=True).to_dict()

        if c7_energy_global and c7_energy_global > 0:
            labeled_energy = df_iter[
                df_iter["session_id"].isin(labels["session_id"])
            ].groupby("query_id")["energy_total_j"].first().mean()
            energy_savings = (1 - labeled_energy / c7_energy_global) * 100 if labeled_energy else 0
        else:
            energy_savings = 0

        result = {
            "tau_primary": tau_p,
            "tau_secondary": tau_s,
            "num_pass": num_pass,
            "num_fail": num_fail,
            "pct_pass": num_pass / len(df_iter) * 100,
            "energy_savings_vs_c7_pct": energy_savings,
        }
        for config_id in ["C0", "C1", "C2", "C3", "C4", "C5", "C6", "C7"]:
            result[f"label_{config_id}_pct"] = label_dist.get(config_id, 0) * 100
        results.append(result)

    sensitivity_df = pd.DataFrame(results)

    print(f"\nSample results (tau_primary={DEFAULT_TAU_PRIMARY}, varying tau_secondary):")
    sample = sensitivity_df[sensitivity_df["tau_primary"] == DEFAULT_TAU_PRIMARY]
    for _, row in sample.iterrows():
        print(f"  tau_s={row['tau_secondary']:.2f}: pass={row['num_pass']}, "
              f"fail={row['num_fail']}, savings={row['energy_savings_vs_c7_pct']:.1f}%")

    # Build per-query threshold labels (enriched)
    threshold_labels_df = pd.concat(all_labels, ignore_index=True)

    session_cols = df[["session_id", "query_type", "energy_total_j",
                       QUALITY_METRIC_SECONDARY, QUALITY_METRIC_PRIMARY]].copy()
    threshold_labels_df = threshold_labels_df.merge(session_cols, on="session_id", how="left")
    threshold_labels_df = threshold_labels_df.rename(columns={
        "energy_total_j": "label_energy_j",
        QUALITY_METRIC_SECONDARY: "label_secondary",
        QUALITY_METRIC_PRIMARY: "label_primary",
    })

    threshold_labels_df = threshold_labels_df.merge(c7_energy, on="query_id", how="left")
    threshold_labels_df["energy_savings_vs_c7_pct"] = (
        (1 - threshold_labels_df["label_energy_j"] / threshold_labels_df["c7_energy_j"]) * 100
    ).fillna(0)

    print(f"\n  Threshold labels: {len(threshold_labels_df)} rows "
          f"({threshold_labels_df['query_id'].nunique()} queries x {len(combos)} combos)")

    return sensitivity_df, threshold_labels_df


# =============================================================================
# Default Labels (detailed, single threshold)
# =============================================================================

def create_labels(
    df: pd.DataFrame,
    tau_primary: float = DEFAULT_TAU_PRIMARY,
    tau_secondary: float = DEFAULT_TAU_SECONDARY,
) -> pd.DataFrame:
    print(f"\n=== Creating Labels ({QUALITY_METRIC_PRIMARY}>={tau_primary}, "
          f"{QUALITY_METRIC_SECONDARY}>={tau_secondary}) ===\n")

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
    for query_id in tqdm(df_valid["query_id"].unique(), desc="Creating labels"):
        query_configs = df_valid[df_valid["query_id"] == query_id]
        query_type = query_configs.iloc[0]["query_type"]

        configs_evaluated = query_configs["config_id"].unique().tolist()
        num_configs = len(configs_evaluated)

        if num_configs == 8:
            label_quality = LabelQuality.COMPLETE
        elif num_configs >= 2:
            label_quality = LabelQuality.PARTIAL
        else:
            label_quality = LabelQuality.SINGLE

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

        c7_energy = df[
            (df["config_id"] == "C7") & (df["query_id"] == query_id)
        ]["energy_total_j"].mean()
        label_energy = label_session.iloc[0].get("energy_total_j", 0)
        if c7_energy and c7_energy > 0 and label_energy:
            energy_savings_pct = (1 - label_energy / c7_energy) * 100
        else:
            energy_savings_pct = 0

        labels.append({
            "query_id": query_id,
            "query_type": query_type,
            "label_config_id": label_config,
            "label_quality": label_quality.value,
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
    print(f"\n  Label quality distribution:")
    print(labels_df["label_quality"].value_counts().to_string())
    print(f"\n  Label distribution:")
    print(labels_df["label_config_id"].value_counts().sort_index().to_string())
    print(f"\n  Mean energy savings vs C7: {labels_df['energy_savings_pct'].mean():.1f}%")

    return labels_df


# =============================================================================
# Feature Separation
# =============================================================================

def load_prefeatures() -> pd.DataFrame:
    """Load query prefeatures."""
    print("Loading query_prefeatures.jsonl...")
    prefeatures_path = HOTPOT_DIR / "4-prefeatures" / "query_prefeatures.jsonl"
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
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Separate features into decision-time and oracle sets."""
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
          f"{len(decision_cols)-1} features")

    labeled_sessions = labels_df["session_id"].unique()
    df_labeled = df[df["session_id"].isin(labeled_sessions)].copy()

    features_oracle = df_labeled.merge(
        prefeatures_labeled,
        on=["query_id", "query_type"],
        how="left"
    )
    features_oracle = features_oracle.merge(
        labels_df[["query_id", "label_config_id", "label_quality", "num_passing"]],
        on="query_id"
    )

    print(f"  Oracle features: {len(features_oracle)} rows, "
          f"{len(features_oracle.columns)} features")

    return features_decision, features_oracle


# =============================================================================
# Main
# =============================================================================

def main():
    print("=" * 60)
    print("Labeling Pipeline (HotpotQA)")
    print(f"  Primary metric:   {QUALITY_METRIC_PRIMARY}")
    print(f"  Secondary metric: {QUALITY_METRIC_SECONDARY}")
    print("=" * 60)

    # 1. Load aggregated sessions
    parquet_path = OUTPUT_DIR / "aggregated_sessions.parquet"
    print(f"\nLoading {parquet_path}...")
    df = pd.read_parquet(parquet_path)
    print(f"  Loaded {len(df)} sessions")

    # 2. Threshold sensitivity
    sensitivity_df, threshold_labels_df = run_threshold_sensitivity(
        df, THRESHOLD_GRID)

    # 3. Default-threshold labels
    labels_df = create_labels(df)

    # 4. Feature separation
    features_decision, features_oracle = separate_features(df, labels_df)

    # 5. Save
    print("\n=== Saving Outputs ===\n")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    threshold_labels_df.to_parquet(
        OUTPUT_DIR / "threshold_labels.parquet", index=False)
    print(f"  Saved threshold_labels.parquet ({len(threshold_labels_df)} rows)")

    sensitivity_df.to_csv(
        OUTPUT_DIR / "threshold_sensitivity.csv", index=False)
    print(f"  Saved threshold_sensitivity.csv ({len(sensitivity_df)} rows)")

    labels_df.to_parquet(OUTPUT_DIR / "labels.parquet", index=False)
    print(f"  Saved labels.parquet ({len(labels_df)} rows)")

    features_decision.to_parquet(
        OUTPUT_DIR / "features_decision.parquet", index=False)
    print(f"  Saved features_decision.parquet ({len(features_decision)} rows)")

    features_oracle.to_parquet(
        OUTPUT_DIR / "features_oracle.parquet", index=False)
    print(f"  Saved features_oracle.parquet ({len(features_oracle)} rows)")

    # 6. Report
    print("\n" + "=" * 60)
    print("Labeling Report")
    print("=" * 60)

    n_queries = labels_df["query_id"].nunique()
    total_queries = df["query_id"].nunique()
    print(f"\nCoverage:")
    print(f"  Total queries: {total_queries}")
    print(f"  With quality data: {n_queries} ({n_queries/total_queries*100:.1f}%)")

    print(f"\nLabel distribution (default thresholds):")
    for config_id in ["C0", "C1", "C2", "C3", "C4", "C5", "C6", "C7"]:
        count = (labels_df["label_config_id"] == config_id).sum()
        pct = count / len(labels_df) * 100 if len(labels_df) > 0 else 0
        print(f"  {config_id}: {count} ({pct:.1f}%)")

    print(f"\nThreshold labels: {len(threshold_labels_df)} rows "
          f"({threshold_labels_df['query_id'].nunique()} queries x "
          f"{len(sensitivity_df)} threshold combos)")

    print("\nDone.")


if __name__ == "__main__":
    main()
