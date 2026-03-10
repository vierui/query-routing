#!/usr/bin/env python3
"""
Labeling Pipeline

Reads aggregated_sessions.parquet (produced by aggregate_sessions.py) and creates:
- Per-query labels at all threshold combinations (threshold_labels)
- Per-query labels at default thresholds with full metadata (labels)
- Threshold sensitivity aggregate statistics
- Feature separation (decision-time vs oracle)

Usage:
    cd src/lkc-llm
    uv run python scripts/experiments/kilt/dataset/src/create_labels.py

Requires:
    aggregate_sessions.py must be run first to produce aggregated_sessions.parquet

Outputs (in output/label/):
    - threshold_labels.parquet / .csv: Per-query labels for all threshold combos
    - threshold_sensitivity.csv: Aggregate label distributions per threshold combo
    - labels.parquet: Per-query labels at default thresholds (detailed)
    - features_decision.parquet: Router-safe features
    - features_oracle.parquet: All features for analysis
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

SCRIPT_DIR = Path(__file__).parent   # kilt/dataset/src/
DATASET_DIR = SCRIPT_DIR.parent      # kilt/dataset/
KILT_DIR = DATASET_DIR.parent        # kilt/

PREFEATURES_DIR = DATASET_DIR        # Where query_prefeatures.jsonl is
OUTPUT_DIR = KILT_DIR / "output" / "label"

# Threshold grid for sensitivity analysis
THRESHOLD_GRID = {
    "tau_c": [0.5, 0.55, 0.6, 0.65, 0.7, 0.75],  # factual_correctness
    "tau_f": [0.6, 0.65, 0.7, 0.75, 0.8],          # faithfulness
}

DEFAULT_TAU_C = 0.6
DEFAULT_TAU_F = 0.7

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

def passes_quality(fc: float, faith: float, tau_c: float, tau_f: float) -> bool:
    if pd.isna(fc) or pd.isna(faith):
        return False
    return fc >= tau_c and faith >= tau_f


def pick_cheapest(configs_df: pd.DataFrame) -> str:
    if configs_df.empty:
        return None
    return configs_df.sort_values("energy_total_j").iloc[0]["config_id"]


def pick_best_quality(configs_df: pd.DataFrame) -> str:
    if configs_df.empty:
        return None
    sorted_df = configs_df.sort_values(
        ["factual_correctness", "faithfulness"],
        ascending=[False, False]
    )
    return sorted_df.iloc[0]["config_id"]


# =============================================================================
# Internal Labeling (per threshold combo)
# =============================================================================

def create_labels_internal(
    df: pd.DataFrame,
    tau_c: float,
    tau_f: float,
) -> pd.DataFrame:
    """
    Label each query: cheapest passing config, or best quality if none pass.

    Returns DataFrame with: query_id, session_id, label_config_id, num_passing,
    had_passing_config.
    """
    df_ragas = df[df["faithfulness"].notna() & df["factual_correctness"].notna()].copy()
    if df_ragas.empty:
        return pd.DataFrame()

    if "passes" not in df_ragas.columns:
        df_ragas["passes"] = (
            (df_ragas["factual_correctness"] >= tau_c) &
            (df_ragas["faithfulness"] >= tau_f)
        )

    labels = []
    for query_id in df_ragas["query_id"].unique():
        query_configs = df_ragas[df_ragas["query_id"] == query_id]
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
# Threshold Sensitivity + Per-Query Labels
# =============================================================================

def run_threshold_sensitivity(
    df: pd.DataFrame,
    threshold_grid: dict[str, list],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Run sensitivity analysis across threshold combinations.

    Returns:
        sensitivity_df: Aggregate stats per threshold combo
        threshold_labels_df: Per-query labels for all combos (enriched)
    """
    print("\n=== Threshold Sensitivity Analysis ===\n")

    results = []
    all_labels = []

    df_with_ragas = df[df["faithfulness"].notna() & df["factual_correctness"].notna()]

    # Precompute C7 energy per query (reference for savings)
    c7_energy = (
        df[df["config_id"] == "C7"]
        .groupby("query_id")["energy_total_j"]
        .mean()
        .rename("c7_energy_j")
    )
    c7_energy_global = df[df["config_id"] == "C7"]["energy_total_j"].mean()

    combos = list(product(threshold_grid["tau_c"], threshold_grid["tau_f"]))

    for tau_c, tau_f in tqdm(combos, desc="Threshold combos"):
        df_iter = df_with_ragas.copy()
        df_iter["passes"] = (
            (df_iter["factual_correctness"] >= tau_c) &
            (df_iter["faithfulness"] >= tau_f)
        )

        num_pass = df_iter["passes"].sum()
        num_fail = len(df_iter) - num_pass

        # Per-query labels
        labels = create_labels_internal(df_iter, tau_c, tau_f)
        labels["tau_c"] = tau_c
        labels["tau_f"] = tau_f
        all_labels.append(labels)

        # Aggregate stats
        label_dist = labels["label_config_id"].value_counts(normalize=True).to_dict()

        if c7_energy_global and c7_energy_global > 0:
            labeled_energy = df_iter[
                df_iter["session_id"].isin(labels["session_id"])
            ].groupby("query_id")["energy_total_j"].first().mean()
            energy_savings = (1 - labeled_energy / c7_energy_global) * 100 if labeled_energy else 0
        else:
            energy_savings = 0

        result = {
            "tau_c": tau_c,
            "tau_f": tau_f,
            "num_pass": num_pass,
            "num_fail": num_fail,
            "pct_pass": num_pass / len(df_iter) * 100,
            "pct_fail": num_fail / len(df_iter) * 100,
            "energy_savings_vs_c7_pct": energy_savings,
        }
        for config_id in ["C0", "C1", "C2", "C3", "C4", "C5", "C6", "C7"]:
            result[f"label_{config_id}_pct"] = label_dist.get(config_id, 0) * 100
        results.append(result)

    sensitivity_df = pd.DataFrame(results)

    # Print sample
    print("\nSample results (tau_c=0.6, varying tau_f):")
    sample = sensitivity_df[sensitivity_df["tau_c"] == 0.6]
    for _, row in sample.iterrows():
        print(f"  tau_f={row['tau_f']:.2f}: pass={row['num_pass']}, fail={row['num_fail']}")

    # Build per-query threshold labels (enriched)
    threshold_labels_df = pd.concat(all_labels, ignore_index=True)

    # Enrich with session metrics via merge
    session_cols = df[["session_id", "query_type", "energy_total_j",
                       "faithfulness", "factual_correctness"]].copy()
    threshold_labels_df = threshold_labels_df.merge(session_cols, on="session_id", how="left")
    threshold_labels_df = threshold_labels_df.rename(columns={
        "energy_total_j": "label_energy_j",
        "faithfulness": "label_faith",
        "factual_correctness": "label_fc",
    })

    # Add C7 reference energy + savings
    threshold_labels_df = threshold_labels_df.merge(c7_energy, on="query_id", how="left")
    threshold_labels_df["energy_savings_vs_c7_pct"] = (
        (1 - threshold_labels_df["label_energy_j"] / threshold_labels_df["c7_energy_j"]) * 100
    ).fillna(0)

    # Reorder columns
    threshold_labels_df = threshold_labels_df[[
        "query_id", "query_type", "tau_c", "tau_f",
        "label_config_id", "session_id",
        "had_passing_config", "num_passing",
        "label_energy_j", "label_fc", "label_faith",
        "c7_energy_j", "energy_savings_vs_c7_pct",
    ]]

    print(f"\n  Threshold labels: {len(threshold_labels_df)} rows "
          f"({threshold_labels_df['query_id'].nunique()} queries x {len(combos)} combos)")

    return sensitivity_df, threshold_labels_df


# =============================================================================
# Default Labels (detailed, single threshold)
# =============================================================================

def create_labels(
    df: pd.DataFrame,
    tau_c: float = DEFAULT_TAU_C,
    tau_f: float = DEFAULT_TAU_F,
) -> pd.DataFrame:
    """Create labels with full metadata at default thresholds."""
    print(f"\n=== Creating Labels (tau_c={tau_c}, tau_f={tau_f}) ===\n")

    df_ragas = df[df["faithfulness"].notna() & df["factual_correctness"].notna()].copy()
    if df_ragas.empty:
        print("  No sessions with RAGAS data!")
        return pd.DataFrame()

    df_ragas["passes"] = (
        (df_ragas["factual_correctness"] >= tau_c) &
        (df_ragas["faithfulness"] >= tau_f)
    )

    labels = []
    for query_id in tqdm(df_ragas["query_id"].unique(), desc="Creating labels"):
        query_configs = df_ragas[df_ragas["query_id"] == query_id]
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
            "faithfulness": label_session.iloc[0].get("faithfulness"),
            "factual_correctness": label_session.iloc[0].get("factual_correctness"),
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
    prefeatures_path = PREFEATURES_DIR / "query_prefeatures.jsonl"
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

    print(f"  Decision-time features: {len(features_decision)} rows, {len(decision_cols)-1} features")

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

    print(f"  Oracle features: {len(features_oracle)} rows, {len(features_oracle.columns)} features")

    return features_decision, features_oracle


# =============================================================================
# Main
# =============================================================================

def main():
    print("=" * 60)
    print("Labeling Pipeline")
    print("=" * 60)

    # 1. Load aggregated sessions
    parquet_path = OUTPUT_DIR / "aggregated_sessions.parquet"
    print(f"\nLoading {parquet_path}...")
    df = pd.read_parquet(parquet_path)
    print(f"  Loaded {len(df)} sessions")

    # 2. Threshold sensitivity + per-query threshold labels
    sensitivity_df, threshold_labels_df = run_threshold_sensitivity(df, THRESHOLD_GRID)

    # 3. Default-threshold labels (detailed)
    labels_df = create_labels(df)

    # 4. Feature separation
    features_decision, features_oracle = separate_features(df, labels_df)

    # 5. Save
    print("\n=== Saving Outputs ===\n")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    threshold_labels_df.to_parquet(OUTPUT_DIR / "threshold_labels.parquet", index=False)
    print(f"  Saved threshold_labels.parquet ({len(threshold_labels_df)} rows)")

    threshold_labels_df.to_csv(OUTPUT_DIR / "threshold_labels.csv", index=False)
    print(f"  Saved threshold_labels.csv ({len(threshold_labels_df)} rows)")

    sensitivity_df.to_csv(OUTPUT_DIR / "threshold_sensitivity.csv", index=False)
    print(f"  Saved threshold_sensitivity.csv ({len(sensitivity_df)} rows)")

    labels_df.to_parquet(OUTPUT_DIR / "labels.parquet", index=False)
    print(f"  Saved labels.parquet ({len(labels_df)} rows)")

    features_decision.to_parquet(OUTPUT_DIR / "features_decision.parquet", index=False)
    print(f"  Saved features_decision.parquet ({len(features_decision)} rows)")

    features_oracle.to_parquet(OUTPUT_DIR / "features_oracle.parquet", index=False)
    print(f"  Saved features_oracle.parquet ({len(features_oracle)} rows)")

    # 6. Report
    print("\n" + "=" * 60)
    print("Labeling Report")
    print("=" * 60)

    print(f"\nCoverage:")
    print(f"  Total queries: 750")
    print(f"  With RAGAS data: {labels_df['query_id'].nunique()} ({labels_df['query_id'].nunique()/750*100:.1f}%)")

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
