#!/usr/bin/env python3
"""
Session Aggregation Pipeline

Loads raw experiment data (sessions, stages, RAGAS, energy), computes per-session
energy in Joules, joins everything into a single DataFrame, and analyzes RAGAS
metric distributions.

Usage:
    cd src/lkc-llm
    uv run python scripts/experiments/kilt/dataset/src/aggregate_sessions.py

Outputs (in output/label/):
    - aggregated_sessions.parquet: All sessions with normalized energy + RAGAS
    - ragas_distribution.csv: RAGAS metric statistics
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

# =============================================================================
# Configuration
# =============================================================================

SCRIPT_DIR = Path(__file__).parent   # kilt/dataset/src/
DATASET_DIR = SCRIPT_DIR.parent      # kilt/dataset/
KILT_DIR = DATASET_DIR.parent        # kilt/

INPUT_DIR = KILT_DIR / "output"      # Where sessions.json, energy/, etc. are
OUTPUT_DIR = INPUT_DIR / "label"     # Where we write outputs


# =============================================================================
# Data Loading
# =============================================================================

def load_sessions() -> pd.DataFrame:
    """Load sessions.json into DataFrame."""
    print("Loading sessions.json...")
    sessions_path = INPUT_DIR / "metadata" / "sessions.json"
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
            "expected_answer": s.get("expected_answer", ""),
        }
        for k, v in s.get("tokens", {}).items():
            row[f"tokens_{k}"] = v
        for k, v in s.get("retrieval_stats_pre", {}).items():
            row[f"retrieval_pre_{k}"] = v
        for k, v in s.get("retrieval_stats_post", {}).items():
            row[f"retrieval_post_{k}"] = v
        for k, v in s.get("context_stats", {}).items():
            row[f"context_{k}"] = v
        for k, v in s.get("quality_proxy", {}).items():
            row[f"quality_proxy_{k}"] = v
        rows.append(row)

    df = pd.DataFrame(rows)
    print(f"  Loaded {len(df)} sessions")
    return df


def load_stages() -> dict[str, dict]:
    """Load stages.jsonl into dict keyed by session_id."""
    print("Loading stages.jsonl...")
    stages_path = INPUT_DIR / "metadata" / "stages.jsonl"
    stages = {}
    with open(stages_path) as f:
        for line in f:
            row = json.loads(line)
            stages[row["session_id"]] = row["stages"]
    print(f"  Loaded {len(stages)} stage records")
    return stages


def load_ragas() -> pd.DataFrame:
    """Load RAGAS evaluation checkpoint."""
    print("Loading ragas_evaluation.csv...")
    ragas_path = INPUT_DIR / "quality" / "ragas_evaluation.csv"
    df = pd.read_csv(ragas_path)
    print(f"  Loaded {len(df)} RAGAS evaluations")
    print(f"  Unique queries: {df['query_id'].nunique()}")
    return df


def load_energy_files() -> dict[str, pd.DataFrame]:
    """Load all energy CSV files."""
    print("Loading energy files...")
    energy_dir = INPUT_DIR / "energy"
    energy_files = {
        "cpu_embedding": energy_dir / "cpu-node-embedding.csv",
        "gpu_embedding": energy_dir / "gpu-node-embedding.csv",
        "cpu_milvus": energy_dir / "cpu-node-milvus.csv",
        "gpu_milvus": energy_dir / "gpu-node-milvus.csv",
        "cpu_vllm": energy_dir / "cpu-node-vllm.csv",
        "gpu_vllm": energy_dir / "gpu-node-vllm.csv",
    }

    energy_data = {}
    for name, path in energy_files.items():
        df = pd.read_csv(path)
        energy_data[name] = df
        print(f"  {name}: {len(df)} rows")

    return energy_data


# =============================================================================
# Energy Normalization
# =============================================================================

def aggregate_energy_for_session(
    session_id: str,
    stages: dict,
    energy_data: dict[str, pd.DataFrame],
) -> dict[str, float]:
    """
    Aggregate energy for a single session.

    Returns energy in Joules for total, per-stage, and per-node.
    """
    result = {
        "energy_total_j": 0.0,
        "energy_embedding_stage_j": 0.0,
        "energy_generation_stage_j": 0.0,
        "energy_rerank_stage_j": 0.0,
        "energy_prompt_augmenting_stage_j": 0.0,
        "energy_retrieval_db_stage_j": 0.0,
        "energy_embedding_node_j": 0.0,
        "energy_milvus_node_j": 0.0,
        "energy_vllm_node_j": 0.0,
    }

    session_stages = stages.get(session_id, {})

    for source_name, df in energy_data.items():
        session_df = df[df["session_id"] == session_id]
        if session_df.empty:
            continue

        if "cpu_energy_uj" in session_df.columns:
            energy_col = "cpu_energy_uj"
            conversion = 1e-6  # µJ to J
        elif "gpu_energy_mj" in session_df.columns:
            energy_col = "gpu_energy_mj"
            conversion = 1e-3  # mJ to J
        else:
            continue

        energy_delta = (session_df[energy_col].iloc[-1] - session_df[energy_col].iloc[0]) * conversion

        if energy_delta < 0:
            energy_delta = 0.0

        result["energy_total_j"] += energy_delta

        if "embedding" in source_name:
            result["energy_embedding_node_j"] += energy_delta
        elif "milvus" in source_name:
            result["energy_milvus_node_j"] += energy_delta
        elif "vllm" in source_name:
            result["energy_vllm_node_j"] += energy_delta

    return result


def aggregate_energy(
    energy_data: dict[str, pd.DataFrame],
    stages: dict[str, dict],
    sessions_df: pd.DataFrame,
) -> pd.DataFrame:
    """Aggregate energy for all sessions."""
    print("Aggregating energy per session...")

    energy_rows = []
    for session_id in tqdm(sessions_df["session_id"].unique(), desc="Energy aggregation"):
        row = aggregate_energy_for_session(session_id, stages, energy_data)
        row["session_id"] = session_id
        energy_rows.append(row)

    energy_df = pd.DataFrame(energy_rows)
    print(f"  Aggregated energy for {len(energy_df)} sessions")
    print(f"  Mean total energy: {energy_df['energy_total_j'].mean():.4f} J")
    return energy_df


# =============================================================================
# RAGAS Distribution Analysis
# =============================================================================

def analyze_ragas_distribution(ragas_df: pd.DataFrame) -> pd.DataFrame:
    """Analyze RAGAS metric distributions."""
    print("\n=== RAGAS Distribution Analysis ===\n")

    metrics = ["faithfulness", "factual_correctness",
               "llm_context_precision_with_reference", "context_recall"]

    stats = []
    for metric in metrics:
        if metric not in ragas_df.columns:
            continue
        col = ragas_df[metric]
        stat = {
            "metric": metric,
            "count": col.count(),
            "mean": col.mean(),
            "std": col.std(),
            "min": col.min(),
            "p25": col.quantile(0.25),
            "p50": col.quantile(0.50),
            "p75": col.quantile(0.75),
            "max": col.max(),
            "saturated_1": (col == 1.0).sum(),
            "saturated_1_pct": (col == 1.0).mean() * 100,
            "floor_0": (col == 0.0).sum(),
            "floor_0_pct": (col == 0.0).mean() * 100,
        }
        stats.append(stat)

        print(f"{metric}:")
        print(f"  mean: {stat['mean']:.3f}, std: {stat['std']:.3f}")
        print(f"  percentiles: p25={stat['p25']:.3f}, p50={stat['p50']:.3f}, p75={stat['p75']:.3f}")
        print(f"  saturated (=1.0): {stat['saturated_1']} ({stat['saturated_1_pct']:.1f}%)")
        print(f"  floor (=0.0): {stat['floor_0']} ({stat['floor_0_pct']:.1f}%)")
        print()

    return pd.DataFrame(stats)


# =============================================================================
# Main
# =============================================================================

def main():
    print("=" * 60)
    print("Session Aggregation Pipeline")
    print("=" * 60)

    # 1. Load raw data
    sessions_df = load_sessions()
    stages = load_stages()
    ragas_df = load_ragas()
    energy_data = load_energy_files()

    # 2. Compute energy per session
    energy_df = aggregate_energy(energy_data, stages, sessions_df)

    # 3. Join everything
    print("\nJoining data sources...")
    df = sessions_df.merge(energy_df, on="session_id", how="left")
    df = df.merge(
        ragas_df[["session_id", "faithfulness", "factual_correctness",
                  "llm_context_precision_with_reference", "context_recall"]],
        on="session_id",
        how="left"
    )
    print(f"  Joined dataset: {len(df)} rows")

    # 4. RAGAS distribution analysis
    ragas_stats = analyze_ragas_distribution(ragas_df)

    # 5. Save
    print("\n=== Saving Outputs ===\n")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df.to_parquet(OUTPUT_DIR / "aggregated_sessions.parquet", index=False)
    print(f"  Saved aggregated_sessions.parquet ({len(df)} rows)")

    ragas_stats.to_csv(OUTPUT_DIR / "ragas_distribution.csv", index=False)
    print(f"  Saved ragas_distribution.csv")

    # Summary
    print(f"\n  Energy: mean={df['energy_total_j'].mean():.4f} J, "
          f"range=[{df['energy_total_j'].min():.4f}, {df['energy_total_j'].max():.4f}] J")
    print("\nDone.")


if __name__ == "__main__":
    main()
