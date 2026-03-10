#!/usr/bin/env python3
"""
Performance Aggregation for HotpotQA batch results.

Joins session metadata (identity, latency, tokens, retrieval stats, context stats)
with stage energy data into a single parquet. Performance only — no quality metrics.

Usage:
    cd src/lkc-llm
    uv run python scripts/experiments/hotpot/2-output/aggregate.py

Depends on: energy_stages.py must be run first (produces stage_energy.csv).
"""

import json
from pathlib import Path

import pandas as pd

# =============================================================================
# Configuration
# =============================================================================

SCRIPT_DIR = Path(__file__).parent.resolve()  # hotpot/2-output/
OUTPUT_FILE = SCRIPT_DIR / "performance.parquet"

STAGE_ENERGY_FILE = SCRIPT_DIR / "stage_energy.csv"

# Rename stage energy columns: drop _j suffix, add _stage_j (aligns with KILT)
ENERGY_STAGE_RENAME = {
    "energy_embedding_j": "energy_embedding_stage_j",
    "energy_prompt_augmenting_j": "energy_prompt_augmenting_stage_j",
    "energy_retrieval_j": "energy_retrieval_stage_j",
    "energy_rerank_j": "energy_rerank_stage_j",
    "energy_generation_j": "energy_generation_stage_j",
}

# Columns to keep from stage_energy.csv (after rename)
ENERGY_COLS = [
    "session_id",
    # Stage energy
    "energy_embedding_stage_j",
    "energy_retrieval_stage_j",
    "energy_rerank_stage_j",
    "energy_prompt_augmenting_stage_j",
    "energy_generation_stage_j",
    # Node energy
    "energy_embedding_node_j",
    "energy_milvus_node_j",
    "energy_vllm_node_j",
    "energy_total_j",
]

# Final column order
COLUMN_ORDER = [
    # Identity
    "session_id", "config_id", "query_id", "query_type", "run_number",
    # Latency
    "ttft_ms", "total_time_ms",
    # Tokens
    "tokens_query_tokens", "tokens_augm_tokens", "tokens_context_tokens",
    "tokens_answer_tokens", "tokens_total_tokens",
    # Retrieval pre
    "retrieval_pre_top1_score", "retrieval_pre_topk_mean_score",
    "retrieval_pre_topk_std_score", "retrieval_pre_score_gap_1_2",
    "retrieval_pre_num_unique_sources",
    # Retrieval post (NaN for non-reranking configs)
    "retrieval_post_top1_score", "retrieval_post_score_gap_1_2",
    # Context
    "context_len_tokens", "context_num_docs_in_context", "context_truncation_ratio",
    # Energy per stage (J)
    "energy_embedding_stage_j", "energy_retrieval_stage_j",
    "energy_rerank_stage_j", "energy_prompt_augmenting_stage_j",
    "energy_generation_stage_j",
    # Energy per node (J)
    "energy_embedding_node_j", "energy_milvus_node_j",
    "energy_vllm_node_j", "energy_total_j",
]


# =============================================================================
# Data Loading
# =============================================================================

def load_sessions() -> pd.DataFrame:
    """Load sessions.json — identity, latency, tokens, retrieval stats, context stats."""
    print("Loading sessions.json...")
    with open(SCRIPT_DIR / "sessions.json") as f:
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
        for k, v in s.get("tokens", {}).items():
            row[f"tokens_{k}"] = v
        # Retrieval pre (drop k and retrieved_empty — constant/low-value)
        for k, v in s.get("retrieval_stats_pre", {}).items():
            if k not in ("k", "retrieved_empty"):
                row[f"retrieval_pre_{k}"] = v
        # Retrieval post (NaN for non-reranking configs)
        for k, v in s.get("retrieval_stats_post", {}).items():
            row[f"retrieval_post_{k}"] = v
        # Context stats
        for k, v in s.get("context_stats", {}).items():
            row[f"context_{k}"] = v
        rows.append(row)

    df = pd.DataFrame(rows)
    print(f"  Loaded {len(df)} sessions")
    return df


def load_stage_energy() -> pd.DataFrame:
    """Load stage_energy.csv and rename columns to KILT convention."""
    print(f"Loading {STAGE_ENERGY_FILE.name}...")
    df = pd.read_csv(STAGE_ENERGY_FILE)
    df = df.rename(columns=ENERGY_STAGE_RENAME)
    print(f"  Loaded {len(df)} rows")
    return df


# =============================================================================
# Main
# =============================================================================

def main():
    print("=" * 60)
    print("Performance Aggregation (HotpotQA)")
    print("=" * 60)

    sessions_df = load_sessions()
    energy_df = load_stage_energy()

    # Join sessions + energy on session_id
    print("\nJoining sessions + stage energy...")
    df = sessions_df.merge(energy_df[ENERGY_COLS], on="session_id", how="left")
    print(f"  Joined: {len(df)} rows, {len(df.columns)} columns")

    # Reorder columns
    present = [c for c in COLUMN_ORDER if c in df.columns]
    df = df[present]

    # Save
    df.to_parquet(OUTPUT_FILE, index=False)
    print(f"\nSaved {len(df)} rows to {OUTPUT_FILE.name}")

    # Summary
    print(f"\n=== Summary ===")
    print(f"  Sessions: {len(df)}")
    print(f"  Queries: {df['query_id'].nunique()}")
    print(f"  Configs: {sorted(df['config_id'].unique())}")
    print(f"  Columns: {len(df.columns)}")

    print(f"\n  Energy (mean J):")
    for col in ["energy_total_j", "energy_embedding_node_j", "energy_milvus_node_j", "energy_vllm_node_j"]:
        if col in df.columns:
            print(f"    {col}: {df[col].mean():.4f}")

    print(f"\n  Latency (mean ms):")
    print(f"    ttft_ms: {df['ttft_ms'].mean():.1f}")
    print(f"    total_time_ms: {df['total_time_ms'].mean():.1f}")

    print("\nDone.")


if __name__ == "__main__":
    main()
