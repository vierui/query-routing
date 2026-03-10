#!/usr/bin/env python3
"""
Quality Aggregation for HotpotQA batch results.

Joins RAGAS and HotpotQA evaluation metrics into a single parquet.
Pure quality scores only — no pipeline observations (retrieval stats, context,
energy, latency). Those live in 2-output/performance.parquet.

Usage:
    cd src/lkc-llm
    uv run python scripts/experiments/hotpot/3-quality/aggregate.py
"""

import json
from pathlib import Path

import pandas as pd

# =============================================================================
# Configuration
# =============================================================================

SCRIPT_DIR = Path(__file__).parent.resolve()       # hotpot/3-quality/
DATA_DIR = SCRIPT_DIR.parent / "2-output"
OUTPUT_FILE = SCRIPT_DIR / "quality.parquet"

RAGAS_FILE = SCRIPT_DIR / "ragas_evaluation.csv"
HOTPOT_FILE = SCRIPT_DIR / "hotpot_evaluation.csv"

RAGAS_METRICS = [
    "faithfulness", "factual_correctness",
    "llm_context_precision_with_reference", "context_recall",
]

HOTPOT_METRICS = [
    "ans_p", "ans_r", "ans_f1",
    "sup_p", "sup_r", "sup_f1",
    "joint_p", "joint_r", "joint_f1",
]

# Final column order
COLUMN_ORDER = [
    "session_id", "config_id", "query_id", "query_type", "run_number",
] + RAGAS_METRICS + HOTPOT_METRICS


# =============================================================================
# Data Loading
# =============================================================================

def load_session_index() -> pd.DataFrame:
    """Load thin index from sessions.json — only identity columns."""
    print("Loading session index from sessions.json...")
    with open(DATA_DIR / "sessions.json") as f:
        sessions = [json.loads(line) for line in f]

    rows = [
        {
            "session_id": s["session_id"],
            "config_id": s["config_id"],
            "query_id": s["query_id"],
            "query_type": s["query_type"],
            "run_number": s.get("run_number", 1),
        }
        for s in sessions
    ]
    df = pd.DataFrame(rows)
    print(f"  Loaded {len(df)} sessions")
    return df


def load_ragas() -> pd.DataFrame:
    """Load RAGAS evaluation results."""
    print(f"Loading {RAGAS_FILE.name}...")
    df = pd.read_csv(RAGAS_FILE)
    print(f"  Loaded {len(df)} RAGAS evaluations")
    return df


def load_hotpot() -> pd.DataFrame:
    """Load HotpotQA evaluation results."""
    print(f"Loading {HOTPOT_FILE.name}...")
    df = pd.read_csv(HOTPOT_FILE)
    print(f"  Loaded {len(df)} HotpotQA evaluations")
    return df


# =============================================================================
# RAGAS Distribution Analysis
# =============================================================================

def analyze_ragas_distribution(ragas_df: pd.DataFrame) -> pd.DataFrame:
    """Analyze RAGAS metric distributions."""
    print("\n=== RAGAS Distribution Analysis ===\n")

    stats = []
    for metric in RAGAS_METRICS:
        if metric not in ragas_df.columns:
            continue
        col = ragas_df[metric]
        stat = {
            "metric": metric,
            "count": col.count(),
            "nan_count": col.isna().sum(),
            "nan_pct": col.isna().mean() * 100,
            "mean": col.mean(),
            "std": col.std(),
            "min": col.min(),
            "p25": col.quantile(0.25),
            "p50": col.quantile(0.50),
            "p75": col.quantile(0.75),
            "max": col.max(),
            "saturated_1_pct": (col == 1.0).mean() * 100,
            "floor_0_pct": (col == 0.0).mean() * 100,
        }
        stats.append(stat)
        print(f"{metric}:")
        print(f"  mean={stat['mean']:.3f}, std={stat['std']:.3f}, NaN={stat['nan_count']} ({stat['nan_pct']:.1f}%)")
        print(f"  p25={stat['p25']:.3f}, p50={stat['p50']:.3f}, p75={stat['p75']:.3f}")
        print()

    return pd.DataFrame(stats)


# =============================================================================
# Main
# =============================================================================

def main():
    print("=" * 60)
    print("Quality Aggregation (HotpotQA)")
    print("=" * 60)

    session_idx = load_session_index()
    ragas_df = load_ragas()
    hotpot_df = load_hotpot()

    # Select metric columns from each source
    ragas_cols = ["session_id"] + [m for m in RAGAS_METRICS if m in ragas_df.columns]
    hotpot_cols = ["session_id"] + [m for m in HOTPOT_METRICS if m in hotpot_df.columns]

    # Join: session index + RAGAS + HotpotQA
    print("\nJoining data sources...")
    df = session_idx.merge(ragas_df[ragas_cols], on="session_id", how="left")
    df = df.merge(hotpot_df[hotpot_cols], on="session_id", how="left")
    print(f"  Joined: {len(df)} rows, {len(df.columns)} columns")

    # Reorder columns
    present = [c for c in COLUMN_ORDER if c in df.columns]
    df = df[present]

    # RAGAS distribution analysis
    ragas_stats = analyze_ragas_distribution(ragas_df)

    # Save
    df.to_parquet(OUTPUT_FILE, index=False)
    print(f"\nSaved {len(df)} rows to {OUTPUT_FILE.name}")

    ragas_stats.to_csv(SCRIPT_DIR / "ragas_distribution.csv", index=False)
    print(f"Saved ragas_distribution.csv")

    # Summary
    print(f"\n=== Summary ===")
    print(f"  Sessions: {len(df)}")
    print(f"  Queries: {df['query_id'].nunique()}")
    print(f"  Configs: {sorted(df['config_id'].unique())}")
    print(f"  Columns: {len(df.columns)}")

    for metric in ["faithfulness", "factual_correctness", "ans_f1", "sup_f1", "joint_f1"]:
        if metric in df.columns:
            print(f"  {metric}: mean={df[metric].mean():.3f}, NaN={df[metric].isna().sum()}")

    print("\nDone.")


if __name__ == "__main__":
    main()
