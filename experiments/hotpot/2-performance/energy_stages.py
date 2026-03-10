#!/usr/bin/env python3
"""
Energy + Latency Aggregation for HotpotQA batch results.

Computes per-session:
- Per-node energy (embedding, milvus, vllm) via MAX-MIN delta
- Per-stage energy via interval matching + proportional redistribution
- Latency and token counts

Usage:
    cd src/lkc-llm
    uv run python scripts/experiments/hotpot/2-output/energy_stages.py
"""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

# =============================================================================
# Configuration
# =============================================================================

SCRIPT_DIR = Path(__file__).parent.resolve()   # hotpot/2-output/
OUTPUT_FILE = SCRIPT_DIR / "stage_energy.csv"

# Stage-to-node mapping
STAGE_NODE_MAP = {
    "embedding": "embedding",
    "prompt_augmenting": "vllm",
    "retrieval_db": "milvus",
    "rerank": "embedding",
    "generation": "vllm",
}

STAGE_NAMES = ["embedding", "prompt_augmenting", "retrieval_db", "rerank", "generation"]

ENERGY_FILES = {
    "cpu_embedding": ("cpu-node-embedding.csv", "cpu_energy_uj", 1e-6),
    "gpu_embedding": ("gpu-node-embedding.csv", "gpu_energy_mj", 1e-3),
    "cpu_milvus":    ("cpu-node-milvus.csv",    "cpu_energy_uj", 1e-6),
    "gpu_milvus":    ("gpu-node-milvus.csv",    "gpu_energy_mj", 1e-3),
    "cpu_vllm":      ("cpu-node-vllm.csv",      "cpu_energy_uj", 1e-6),
    "gpu_vllm":      ("gpu-node-vllm.csv",      "gpu_energy_mj", 1e-3),
}


# =============================================================================
# Data Loading
# =============================================================================

def load_sessions() -> pd.DataFrame:
    """Load sessions.json — identity, latency, tokens."""
    print("Loading sessions.json...")
    with open(SCRIPT_DIR / "sessions.json") as f:
        sessions = [json.loads(line) for line in f]

    rows = []
    for s in sessions:
        row = {
            "session_id": s["session_id"],
            "config_id": s["config_id"],
            "query_id": s["query_id"],
            "ttft_ms": s["ttft_ms"],
            "total_time_ms": s["total_time_ms"],
        }
        for k, v in s.get("tokens", {}).items():
            row[f"tokens_{k}"] = v
        rows.append(row)

    df = pd.DataFrame(rows)
    print(f"  Loaded {len(df)} sessions")
    return df


def load_stages() -> dict[str, dict]:
    """Load stages.jsonl keyed by session_id."""
    print("Loading stages.jsonl...")
    stages = {}
    with open(SCRIPT_DIR / "stages.jsonl") as f:
        for line in f:
            row = json.loads(line)
            stages[row["session_id"]] = row["stages"]
    print(f"  Loaded {len(stages)} stage records")
    return stages


def load_energy_data() -> dict[str, pd.DataFrame]:
    """Load energy CSVs, convert to Joules, index by (session_id, t_mono)."""
    print("Loading energy files...")
    energy_data = {}
    for name, (filename, energy_col, conversion) in ENERGY_FILES.items():
        path = SCRIPT_DIR / filename
        df = pd.read_csv(path)
        df["energy_j"] = df[energy_col] * conversion
        df = df.sort_values(["session_id", "t_mono"])
        energy_data[name] = df
        print(f"  {name}: {len(df)} rows")
    return energy_data


# =============================================================================
# Per-Node Energy (MAX-MIN delta per session)
# =============================================================================

def compute_node_energy(
    session_id: str,
    energy_data: dict[str, pd.DataFrame],
) -> dict[str, float]:
    """Compute total energy per node for a session."""
    result = {
        "energy_embedding_node_j": 0.0,
        "energy_milvus_node_j": 0.0,
        "energy_vllm_node_j": 0.0,
        "energy_total_j": 0.0,
    }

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

    return result


# =============================================================================
# Per-Stage Energy (interval matching)
# =============================================================================

def compute_interval_energy(
    df: pd.DataFrame,
    session_id: str,
    start: float,
    end: float,
) -> float:
    """Compute energy delta for a time interval within a session."""
    session_df = df[df["session_id"] == session_id]
    if session_df.empty:
        return 0.0

    # Find samples bracketing the interval (±0.5s tolerance)
    samples = session_df[
        (session_df["t_mono"] >= start - 0.5) &
        (session_df["t_mono"] <= end + 0.5)
    ]

    if len(samples) < 2:
        return 0.0

    delta = samples["energy_j"].iloc[-1] - samples["energy_j"].iloc[0]
    return max(delta, 0.0)


def compute_raw_stage_energy(
    session_id: str,
    session_stages: dict,
    energy_data: dict[str, pd.DataFrame],
) -> dict[str, float]:
    """Compute raw per-stage energy via interval matching (before redistribution)."""
    result = {}

    for stage_name in STAGE_NAMES:
        col = f"energy_{stage_name}_j"
        intervals = session_stages.get(stage_name, [])

        if not intervals:
            result[col] = 0.0
            continue

        node = STAGE_NODE_MAP.get(stage_name)
        if not node:
            result[col] = 0.0
            continue

        stage_energy = 0.0
        for interval in intervals:
            start, end = interval["start"], interval["end"]
            # Sum CPU + GPU for this node during this interval
            for source_name, df in energy_data.items():
                if node in source_name:
                    stage_energy += compute_interval_energy(df, session_id, start, end)

        result[col] = stage_energy

    return result


# =============================================================================
# Proportional Redistribution
# =============================================================================

def redistribute_stage_energy(row: dict) -> dict:
    """
    Scale raw stage energies so they sum to node totals.

    Node totals (MAX-MIN) are ground truth. Raw stage energies give proportions.
    For each node: stage_energy = (raw_stage / sum_raw_on_node) * node_total.
    """
    # Build node → stage columns mapping
    node_stages = defaultdict(list)
    for stage, node in STAGE_NODE_MAP.items():
        col = f"energy_{stage}_j"
        node_stages[node].append(col)

    node_col_map = {
        "embedding": "energy_embedding_node_j",
        "milvus": "energy_milvus_node_j",
        "vllm": "energy_vllm_node_j",
    }

    for node, stage_cols in node_stages.items():
        node_total = row.get(node_col_map.get(node, ""), 0.0)
        raw_sum = sum(row.get(col, 0.0) for col in stage_cols)

        if raw_sum > 0 and node_total > 0:
            for col in stage_cols:
                row[col] = (row[col] / raw_sum) * node_total
        elif node_total > 0:
            # No stage data but node has energy — distribute equally
            for col in stage_cols:
                row[col] = node_total / len(stage_cols)

    return row


# =============================================================================
# Main
# =============================================================================

def main():
    print("=" * 60)
    print("Energy + Latency Aggregation (HotpotQA)")
    print("=" * 60)

    # Load data
    sessions_df = load_sessions()
    stages = load_stages()
    energy_data = load_energy_data()

    # Compute energy for each session
    print("\nComputing per-session energy...")
    rows = []
    session_ids = sessions_df["session_id"].unique()

    for sid in tqdm(session_ids, desc="Energy attribution"):
        # Identity + latency + tokens from sessions
        session_row = sessions_df[sessions_df["session_id"] == sid].iloc[0].to_dict()

        # Per-node energy
        node_energy = compute_node_energy(sid, energy_data)

        # Per-stage energy (raw)
        session_stages = stages.get(sid, {})
        stage_energy = compute_raw_stage_energy(sid, session_stages, energy_data)

        # Merge
        row = {**session_row, **node_energy, **stage_energy}

        # Proportional redistribution
        row = redistribute_stage_energy(row)

        rows.append(row)

    df = pd.DataFrame(rows)

    # Rename retrieval_db column for consistency
    if "energy_retrieval_db_j" in df.columns:
        df = df.rename(columns={"energy_retrieval_db_j": "energy_retrieval_j"})

    # Save
    df.to_csv(OUTPUT_FILE, index=False)
    print(f"\nSaved {len(df)} rows to {OUTPUT_FILE}")

    # Summary
    print(f"\n=== Summary ===")
    print(f"  Sessions: {len(df)}")

    print(f"\n  Per-node energy (mean J):")
    for col in ["energy_embedding_node_j", "energy_milvus_node_j", "energy_vllm_node_j", "energy_total_j"]:
        if col in df.columns:
            print(f"    {col}: {df[col].mean():.4f}")

    print(f"\n  Per-stage energy (mean J):")
    stage_cols = [f"energy_{s}_j" for s in ["embedding", "prompt_augmenting", "retrieval", "rerank", "generation"]]
    for col in stage_cols:
        if col in df.columns:
            print(f"    {col}: {df[col].mean():.4f}")

    # Verify redistribution: stage sums should match node totals
    print(f"\n  Redistribution check (mean diff node_total vs sum_stages):")
    for node, node_col in [("embedding", "energy_embedding_node_j"),
                            ("milvus", "energy_milvus_node_j"),
                            ("vllm", "energy_vllm_node_j")]:
        s_cols = []
        for stage, n in STAGE_NODE_MAP.items():
            if n == node:
                col = f"energy_{stage}_j"
                if stage == "retrieval_db":
                    col = "energy_retrieval_j"
                if col in df.columns:
                    s_cols.append(col)
        if s_cols and node_col in df.columns:
            diff = (df[node_col] - df[s_cols].sum(axis=1)).abs().mean()
            print(f"    {node}: {diff:.6f} J")

    print("\nDone.")


if __name__ == "__main__":
    main()
