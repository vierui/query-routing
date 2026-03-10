#!/usr/bin/env python3
"""
Stage-Level Energy Attribution Analysis

Computes stage-level energy attribution and analyzes relationships between:
- Pipeline configurations (C0-C7) and energy consumption
- Individual features (HyDE, reranking, hybrid search) and energy impacts
- Stage-wise energy breakdown (embedding, retrieval, rerank, generation)

Usage:
    cd src/lkc-llm
    uv run python scripts/experiments/kilt/dataset/src/analyze_stage_energy.py
"""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from tqdm import tqdm

# =============================================================================
# Configuration
# =============================================================================

SCRIPT_DIR = Path(__file__).parent
DATASET_DIR = SCRIPT_DIR.parent
KILT_DIR = DATASET_DIR.parent
INPUT_DIR = KILT_DIR / "output"
OUTPUT_DIR = DATASET_DIR / "output"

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

# Stage to node mapping
STAGE_NODE_MAP = {
    "embedding": "embedding",       # BGE-M3 on embedding node
    "prompt_augmenting": "vllm",    # HyDE uses LLM on vllm node
    "retrieval_db": "milvus",       # Milvus retrieval
    "rerank": "embedding",          # Reranking uses embedding node
    "generation": "vllm",           # LLM generation on vllm node
}


# =============================================================================
# Data Loading
# =============================================================================

def load_sessions() -> pd.DataFrame:
    """Load sessions.json into DataFrame."""
    print("Loading sessions.json...")
    sessions_path = INPUT_DIR / "sessions.json"
    with open(sessions_path) as f:
        sessions = [json.loads(line) for line in f]

    rows = []
    for s in sessions:
        row = {
            "session_id": s["session_id"],
            "config_id": s["config_id"],
            "query_id": s["query_id"],
            "query_type": s["query_type"],
            "run_number": s.get("run_number", 1),
            "ttft_ms": s["ttft_ms"],
            "total_time_ms": s["total_time_ms"],
        }
        # Flatten tokens
        for k, v in s.get("tokens", {}).items():
            row[f"tokens_{k}"] = v
        # Add config features
        config = CONFIGS.get(s["config_id"], {})
        row["hyde"] = config.get("hyde", False)
        row["reranking"] = config.get("reranking", False)
        row["search_type"] = config.get("search_type", "dense")
        row["is_hybrid"] = row["search_type"] == "hybrid"
        rows.append(row)

    df = pd.DataFrame(rows)
    print(f"  Loaded {len(df)} sessions")
    return df


def load_stages() -> dict[str, dict]:
    """Load stages.jsonl into dict keyed by session_id."""
    print("Loading stages.jsonl...")
    stages_path = INPUT_DIR / "stages.jsonl"
    stages = {}
    with open(stages_path) as f:
        for line in f:
            row = json.loads(line)
            stages[row["session_id"]] = row["stages"]
    print(f"  Loaded {len(stages)} stage records")
    return stages


def load_energy_data() -> dict[str, pd.DataFrame]:
    """Load energy CSV files and index by session_id."""
    print("Loading energy files...")
    energy_dir = INPUT_DIR / "energy"

    energy_files = {
        "cpu_embedding": ("cpu-node-embedding.csv", "cpu_energy_uj", 1e-6),
        "gpu_embedding": ("gpu-node-embedding.csv", "gpu_energy_mj", 1e-3),
        "cpu_milvus": ("cpu-node-milvus.csv", "cpu_energy_uj", 1e-6),
        "gpu_milvus": ("gpu-node-milvus.csv", "gpu_energy_mj", 1e-3),
        "cpu_vllm": ("cpu-node-vllm.csv", "cpu_energy_uj", 1e-6),
        "gpu_vllm": ("gpu-node-vllm.csv", "gpu_energy_mj", 1e-3),
    }

    energy_data = {}
    for name, (filename, energy_col, conversion) in energy_files.items():
        path = energy_dir / filename
        df = pd.read_csv(path)
        df["energy_j"] = df[energy_col] * conversion
        df = df.sort_values(["session_id", "t_mono"])
        energy_data[name] = df
        print(f"  {name}: {len(df)} rows")

    return energy_data


# =============================================================================
# Stage Energy Attribution
# =============================================================================

def compute_energy_for_interval(
    df: pd.DataFrame,
    session_id: str,
    start: float,
    end: float
) -> float:
    """Compute energy delta for a time interval within a session."""
    session_df = df[df["session_id"] == session_id]
    if session_df.empty:
        return 0.0

    # Find samples within or bracketing the interval
    samples = session_df[(session_df["t_mono"] >= start - 0.5) &
                         (session_df["t_mono"] <= end + 0.5)]

    if len(samples) < 2:
        return 0.0

    # Energy delta
    delta = samples["energy_j"].iloc[-1] - samples["energy_j"].iloc[0]

    # Handle counter wraparound
    if delta < 0:
        return 0.0

    return delta


def attribute_stage_energy(
    session_id: str,
    stages: dict,
    energy_data: dict[str, pd.DataFrame],
) -> dict[str, float]:
    """
    Attribute energy to each stage for a session.

    Returns dict with:
    - energy_<stage>_j for each stage
    - energy_<node>_j for each node
    - energy_total_j
    """
    result = {
        # Stage energy
        "energy_embedding_j": 0.0,
        "energy_prompt_augmenting_j": 0.0,  # HyDE
        "energy_retrieval_j": 0.0,
        "energy_rerank_j": 0.0,
        "energy_generation_j": 0.0,
        # Node energy (total per node)
        "energy_embedding_node_j": 0.0,
        "energy_milvus_node_j": 0.0,
        "energy_vllm_node_j": 0.0,
        # Total
        "energy_total_j": 0.0,
    }

    session_stages = stages.get(session_id, {})

    # Compute total energy per node (full session)
    for source_name, df in energy_data.items():
        session_df = df[df["session_id"] == session_id]
        if len(session_df) < 2:
            continue

        delta = session_df["energy_j"].iloc[-1] - session_df["energy_j"].iloc[0]
        if delta < 0:
            delta = 0.0

        result["energy_total_j"] += delta

        if "embedding" in source_name:
            result["energy_embedding_node_j"] += delta
        elif "milvus" in source_name:
            result["energy_milvus_node_j"] += delta
        elif "vllm" in source_name:
            result["energy_vllm_node_j"] += delta

    # Compute stage-level energy using time intervals
    for stage_name, intervals in session_stages.items():
        if not intervals:
            continue

        # Get the primary node for this stage
        node = STAGE_NODE_MAP.get(stage_name)
        if not node:
            continue

        stage_energy = 0.0
        for interval in intervals:
            start, end = interval["start"], interval["end"]

            # Sum CPU + GPU for this node during this interval
            for source_name, df in energy_data.items():
                if node in source_name:
                    stage_energy += compute_energy_for_interval(
                        df, session_id, start, end
                    )

        # Map to result key
        if stage_name == "embedding":
            result["energy_embedding_j"] = stage_energy
        elif stage_name == "prompt_augmenting":
            result["energy_prompt_augmenting_j"] = stage_energy
        elif stage_name == "retrieval_db":
            result["energy_retrieval_j"] = stage_energy
        elif stage_name == "rerank":
            result["energy_rerank_j"] = stage_energy
        elif stage_name == "generation":
            result["energy_generation_j"] = stage_energy

    return result


def compute_all_stage_energy(
    sessions_df: pd.DataFrame,
    stages: dict[str, dict],
    energy_data: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """Compute stage-level energy for all sessions."""
    print("\nComputing stage-level energy attribution...")

    rows = []
    for session_id in tqdm(sessions_df["session_id"].unique(), desc="Stage energy"):
        result = attribute_stage_energy(session_id, stages, energy_data)
        result["session_id"] = session_id
        rows.append(result)

    energy_df = pd.DataFrame(rows)
    print(f"  Computed energy for {len(energy_df)} sessions")

    return energy_df


# =============================================================================
# Analysis Functions
# =============================================================================

def analyze_config_energy(df: pd.DataFrame) -> pd.DataFrame:
    """Analyze energy consumption by configuration."""
    print("\n" + "=" * 60)
    print("ENERGY BY CONFIGURATION")
    print("=" * 60)

    # Group by config
    config_stats = df.groupby("config_id").agg({
        "energy_total_j": ["mean", "std", "count"],
        "energy_embedding_j": "mean",
        "energy_prompt_augmenting_j": "mean",
        "energy_retrieval_j": "mean",
        "energy_rerank_j": "mean",
        "energy_generation_j": "mean",
        "total_time_ms": "mean",
    }).round(4)

    config_stats.columns = ["_".join(col).strip("_") for col in config_stats.columns]
    config_stats = config_stats.reset_index()

    # Add config features
    for config_id in config_stats["config_id"]:
        cfg = CONFIGS[config_id]
        config_stats.loc[config_stats["config_id"] == config_id, "hyde"] = cfg["hyde"]
        config_stats.loc[config_stats["config_id"] == config_id, "reranking"] = cfg["reranking"]
        config_stats.loc[config_stats["config_id"] == config_id, "is_hybrid"] = cfg["search_type"] == "hybrid"

    print("\nMean energy (Joules) by config:")
    print(config_stats[["config_id", "energy_total_j_mean", "energy_total_j_std", "energy_total_j_count"]].to_string(index=False))

    # Relative to C0 baseline
    c0_energy = config_stats[config_stats["config_id"] == "C0"]["energy_total_j_mean"].values[0]
    config_stats["energy_vs_c0_pct"] = ((config_stats["energy_total_j_mean"] / c0_energy) - 1) * 100

    print("\n\nEnergy change vs C0 baseline:")
    for _, row in config_stats.sort_values("config_id").iterrows():
        sign = "+" if row["energy_vs_c0_pct"] >= 0 else ""
        print(f"  {row['config_id']}: {sign}{row['energy_vs_c0_pct']:.1f}%")

    return config_stats


def analyze_feature_impact(df: pd.DataFrame) -> dict[str, Any]:
    """Analyze impact of individual features on energy."""
    print("\n" + "=" * 60)
    print("FEATURE IMPACT ANALYSIS")
    print("=" * 60)

    results = {}

    # HyDE impact
    print("\n--- HyDE Impact ---")
    hyde_on = df[df["hyde"] == True]["energy_total_j"].mean()
    hyde_off = df[df["hyde"] == False]["energy_total_j"].mean()
    hyde_diff_pct = ((hyde_on / hyde_off) - 1) * 100

    hyde_augm_on = df[df["hyde"] == True]["energy_prompt_augmenting_j"].mean()
    hyde_augm_off = df[df["hyde"] == False]["energy_prompt_augmenting_j"].mean()

    print(f"  HyDE ON:  {hyde_on:.4f} J (mean total)")
    print(f"  HyDE OFF: {hyde_off:.4f} J (mean total)")
    print(f"  ▶ HyDE increases total energy by {hyde_diff_pct:+.1f}%")
    print(f"  ▶ HyDE adds {hyde_augm_on:.4f} J for prompt augmentation (vs {hyde_augm_off:.4f} J without)")

    results["hyde"] = {
        "energy_on": hyde_on,
        "energy_off": hyde_off,
        "diff_pct": hyde_diff_pct,
        "augmentation_cost": hyde_augm_on,
    }

    # Reranking impact
    print("\n--- Reranking Impact ---")
    rerank_on = df[df["reranking"] == True]["energy_total_j"].mean()
    rerank_off = df[df["reranking"] == False]["energy_total_j"].mean()
    rerank_diff_pct = ((rerank_on / rerank_off) - 1) * 100

    rerank_stage_on = df[df["reranking"] == True]["energy_rerank_j"].mean()
    rerank_stage_off = df[df["reranking"] == False]["energy_rerank_j"].mean()

    print(f"  Reranking ON:  {rerank_on:.4f} J (mean total)")
    print(f"  Reranking OFF: {rerank_off:.4f} J (mean total)")
    print(f"  ▶ Reranking increases total energy by {rerank_diff_pct:+.1f}%")
    print(f"  ▶ Reranking stage costs {rerank_stage_on:.4f} J (vs {rerank_stage_off:.4f} J without)")

    results["reranking"] = {
        "energy_on": rerank_on,
        "energy_off": rerank_off,
        "diff_pct": rerank_diff_pct,
        "stage_cost": rerank_stage_on,
    }

    # Hybrid search impact
    print("\n--- Hybrid Search Impact ---")
    hybrid_on = df[df["is_hybrid"] == True]["energy_total_j"].mean()
    hybrid_off = df[df["is_hybrid"] == False]["energy_total_j"].mean()
    hybrid_diff_pct = ((hybrid_on / hybrid_off) - 1) * 100

    hybrid_retrieval_on = df[df["is_hybrid"] == True]["energy_retrieval_j"].mean()
    hybrid_retrieval_off = df[df["is_hybrid"] == False]["energy_retrieval_j"].mean()
    hybrid_retrieval_diff_pct = ((hybrid_retrieval_on / hybrid_retrieval_off) - 1) * 100 if hybrid_retrieval_off > 0 else 0

    print(f"  Hybrid ON:  {hybrid_on:.4f} J (mean total)")
    print(f"  Hybrid OFF: {hybrid_off:.4f} J (mean total)")
    print(f"  ▶ Hybrid search changes total energy by {hybrid_diff_pct:+.1f}%")
    print(f"  ▶ Retrieval stage: {hybrid_retrieval_on:.6f} J (hybrid) vs {hybrid_retrieval_off:.6f} J (dense) = {hybrid_retrieval_diff_pct:+.1f}%")

    results["hybrid"] = {
        "energy_on": hybrid_on,
        "energy_off": hybrid_off,
        "diff_pct": hybrid_diff_pct,
        "retrieval_on": hybrid_retrieval_on,
        "retrieval_off": hybrid_retrieval_off,
    }

    return results


def analyze_stage_breakdown(df: pd.DataFrame) -> pd.DataFrame:
    """Analyze energy breakdown by stage."""
    print("\n" + "=" * 60)
    print("STAGE ENERGY BREAKDOWN")
    print("=" * 60)

    stage_cols = [
        "energy_embedding_j",
        "energy_prompt_augmenting_j",
        "energy_retrieval_j",
        "energy_rerank_j",
        "energy_generation_j",
    ]

    # Overall breakdown
    print("\n--- Overall Stage Breakdown ---")
    total_energy = df["energy_total_j"].sum()

    stage_totals = {}
    for col in stage_cols:
        stage_total = df[col].sum()
        stage_pct = (stage_total / total_energy) * 100 if total_energy > 0 else 0
        stage_name = col.replace("energy_", "").replace("_j", "")
        stage_totals[stage_name] = {
            "total_j": stage_total,
            "pct": stage_pct,
            "mean_j": df[col].mean(),
        }
        print(f"  {stage_name:20s}: {stage_total:10.2f} J ({stage_pct:5.1f}%) - mean: {df[col].mean():.4f} J")

    # By config
    print("\n--- Stage Breakdown by Config ---")
    for config_id in sorted(df["config_id"].unique()):
        cfg_df = df[df["config_id"] == config_id]
        cfg_total = cfg_df["energy_total_j"].mean()
        print(f"\n{config_id} (mean total: {cfg_total:.4f} J):")
        for col in stage_cols:
            stage_mean = cfg_df[col].mean()
            stage_pct = (stage_mean / cfg_total) * 100 if cfg_total > 0 else 0
            stage_name = col.replace("energy_", "").replace("_j", "")
            print(f"  {stage_name:20s}: {stage_mean:.4f} J ({stage_pct:5.1f}%)")

    return pd.DataFrame(stage_totals).T


def analyze_node_contribution(df: pd.DataFrame) -> dict:
    """Analyze energy contribution by node."""
    print("\n" + "=" * 60)
    print("NODE ENERGY CONTRIBUTION")
    print("=" * 60)

    node_cols = [
        "energy_embedding_node_j",
        "energy_milvus_node_j",
        "energy_vllm_node_j",
    ]

    total_energy = df["energy_total_j"].sum()

    results = {}
    for col in node_cols:
        node_total = df[col].sum()
        node_pct = (node_total / total_energy) * 100 if total_energy > 0 else 0
        node_name = col.replace("energy_", "").replace("_node_j", "")
        results[node_name] = {
            "total_j": node_total,
            "pct": node_pct,
            "mean_j": df[col].mean(),
        }
        print(f"  {node_name:15s}: {node_total:12.2f} J ({node_pct:5.1f}%) - mean per session: {df[col].mean():.4f} J")

    return results


def analyze_feature_interactions(df: pd.DataFrame) -> None:
    """Analyze interactions between features."""
    print("\n" + "=" * 60)
    print("FEATURE INTERACTION ANALYSIS")
    print("=" * 60)

    # Compare HyDE effect with/without reranking
    print("\n--- HyDE effect conditioned on reranking ---")

    # HyDE effect when reranking=False
    no_rerank = df[df["reranking"] == False]
    hyde_on_no_rerank = no_rerank[no_rerank["hyde"] == True]["energy_total_j"].mean()
    hyde_off_no_rerank = no_rerank[no_rerank["hyde"] == False]["energy_total_j"].mean()
    hyde_effect_no_rerank = ((hyde_on_no_rerank / hyde_off_no_rerank) - 1) * 100

    # HyDE effect when reranking=True
    with_rerank = df[df["reranking"] == True]
    hyde_on_with_rerank = with_rerank[with_rerank["hyde"] == True]["energy_total_j"].mean()
    hyde_off_with_rerank = with_rerank[with_rerank["hyde"] == False]["energy_total_j"].mean()
    hyde_effect_with_rerank = ((hyde_on_with_rerank / hyde_off_with_rerank) - 1) * 100

    print(f"  Without reranking: HyDE adds {hyde_effect_no_rerank:+.1f}% energy")
    print(f"  With reranking:    HyDE adds {hyde_effect_with_rerank:+.1f}% energy")

    # Compare reranking effect with/without HyDE
    print("\n--- Reranking effect conditioned on HyDE ---")

    no_hyde = df[df["hyde"] == False]
    rerank_on_no_hyde = no_hyde[no_hyde["reranking"] == True]["energy_total_j"].mean()
    rerank_off_no_hyde = no_hyde[no_hyde["reranking"] == False]["energy_total_j"].mean()
    rerank_effect_no_hyde = ((rerank_on_no_hyde / rerank_off_no_hyde) - 1) * 100

    with_hyde = df[df["hyde"] == True]
    rerank_on_with_hyde = with_hyde[with_hyde["reranking"] == True]["energy_total_j"].mean()
    rerank_off_with_hyde = with_hyde[with_hyde["reranking"] == False]["energy_total_j"].mean()
    rerank_effect_with_hyde = ((rerank_on_with_hyde / rerank_off_with_hyde) - 1) * 100

    print(f"  Without HyDE: Reranking adds {rerank_effect_no_hyde:+.1f}% energy")
    print(f"  With HyDE:    Reranking adds {rerank_effect_with_hyde:+.1f}% energy")

    # Full feature cost matrix
    print("\n--- Full Feature Cost Matrix (mean energy in J) ---")
    print("\n         │ Dense          │ Hybrid         │")
    print("─────────┼────────────────┼────────────────┤")

    for hyde in [False, True]:
        for rerank in [False, True]:
            row_label = f"H{'1' if hyde else '0'}R{'1' if rerank else '0'}"
            dense_df = df[(df["hyde"] == hyde) & (df["reranking"] == rerank) & (df["is_hybrid"] == False)]
            hybrid_df = df[(df["hyde"] == hyde) & (df["reranking"] == rerank) & (df["is_hybrid"] == True)]

            dense_val = dense_df["energy_total_j"].mean() if len(dense_df) > 0 else float('nan')
            hybrid_val = hybrid_df["energy_total_j"].mean() if len(hybrid_df) > 0 else float('nan')

            print(f" {row_label:7s} │ {dense_val:14.4f} │ {hybrid_val:14.4f} │")


def generate_summary_facts(df: pd.DataFrame, feature_impact: dict) -> list[str]:
    """Generate summary facts for thesis/reporting."""
    print("\n" + "=" * 60)
    print("SUMMARY FACTS")
    print("=" * 60)

    facts = []

    # Baseline energy
    c0_energy = df[df["config_id"] == "C0"]["energy_total_j"].mean()
    c7_energy = df[df["config_id"] == "C7"]["energy_total_j"].mean()
    c7_vs_c0 = ((c7_energy / c0_energy) - 1) * 100

    facts.append(f"Baseline (C0) mean energy: {c0_energy:.4f} J per query")
    facts.append(f"Full pipeline (C7) mean energy: {c7_energy:.4f} J per query ({c7_vs_c0:+.1f}% vs C0)")

    # HyDE
    hyde = feature_impact["hyde"]
    facts.append(f"HyDE increases total energy by {hyde['diff_pct']:+.1f}% (adds {hyde['augmentation_cost']:.4f} J for prompt augmentation)")

    # Reranking
    rerank = feature_impact["reranking"]
    facts.append(f"Reranking increases total energy by {rerank['diff_pct']:+.1f}% (stage costs {rerank['stage_cost']:.4f} J)")

    # Hybrid
    hybrid = feature_impact["hybrid"]
    facts.append(f"Hybrid search changes total energy by {hybrid['diff_pct']:+.1f}%")

    # Stage breakdown
    gen_energy = df["energy_generation_j"].mean()
    total_energy = df["energy_total_j"].mean()
    gen_pct = (gen_energy / total_energy) * 100 if total_energy > 0 else 0
    facts.append(f"Generation stage accounts for ~{gen_pct:.0f}% of total energy ({gen_energy:.4f} J mean)")

    # Node breakdown
    vllm_energy = df["energy_vllm_node_j"].mean()
    vllm_pct = (vllm_energy / total_energy) * 100 if total_energy > 0 else 0
    facts.append(f"vLLM node (generation + HyDE) contributes ~{vllm_pct:.0f}% of total energy")

    print("\n")
    for i, fact in enumerate(facts, 1):
        print(f"{i}. {fact}")

    return facts


# =============================================================================
# Main
# =============================================================================

def main():
    print("=" * 60)
    print("Stage-Level Energy Attribution Analysis")
    print("=" * 60)

    # Load data
    sessions_df = load_sessions()
    stages = load_stages()
    energy_data = load_energy_data()

    # Compute stage-level energy
    energy_df = compute_all_stage_energy(sessions_df, stages, energy_data)

    # Merge with sessions
    df = sessions_df.merge(energy_df, on="session_id", how="left")

    # Run analyses
    config_stats = analyze_config_energy(df)
    feature_impact = analyze_feature_impact(df)
    stage_breakdown = analyze_stage_breakdown(df)
    node_contrib = analyze_node_contribution(df)
    analyze_feature_interactions(df)
    facts = generate_summary_facts(df, feature_impact)

    # Save merged dataset with stage energy
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / "sessions_with_stage_energy.parquet"
    df.to_parquet(output_path, index=False)
    print(f"\nSaved: {output_path}")

    # Save summary stats
    config_stats.to_csv(OUTPUT_DIR / "config_energy_stats.csv", index=False)
    print(f"Saved: {OUTPUT_DIR / 'config_energy_stats.csv'}")

    # Save facts
    with open(OUTPUT_DIR / "energy_facts.txt", "w") as f:
        f.write("Stage-Level Energy Attribution Facts\n")
        f.write("=" * 40 + "\n\n")
        for i, fact in enumerate(facts, 1):
            f.write(f"{i}. {fact}\n")
    print(f"Saved: {OUTPUT_DIR / 'energy_facts.txt'}")

    print("\nDone.")


if __name__ == "__main__":
    main()