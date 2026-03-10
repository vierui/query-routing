#!/usr/bin/env python3
"""
Session Aggregation for HotpotQA.

Joins performance.parquet (sessions + energy + retrieval stats) with
quality.parquet (RAGAS + HotpotQA metrics) into a single
aggregated_sessions.parquet for the labeling pipeline.

Usage:
    cd src/lkc-llm
    uv run python scripts/experiments/hotpot/dataset/src/aggregate_sessions.py

Requires:
    - hotpot/2-output/energy_stages.py  → stage_energy.csv
    - hotpot/2-output/aggregate.py      → performance.parquet
    - hotpot/3-quality/aggregate.py     → quality.parquet
"""

from pathlib import Path

import pandas as pd

# =============================================================================
# Configuration
# =============================================================================

SCRIPT_DIR = Path(__file__).parent.resolve()       # hotpot/dataset/src/
HOTPOT_DIR = SCRIPT_DIR.parents[1]                 # hotpot/
OUTPUT_DIR = HOTPOT_DIR / "output" / "label"

PERFORMANCE_FILE = HOTPOT_DIR / "2-output" / "performance.parquet"
QUALITY_FILE = HOTPOT_DIR / "3-quality" / "quality.parquet"

QUALITY_METRICS = [
    # RAGAS
    "faithfulness", "factual_correctness",
    "llm_context_precision_with_reference", "context_recall",
    # HotpotQA deterministic
    "ans_p", "ans_r", "ans_f1",
    "sup_p", "sup_r", "sup_f1",
    "joint_p", "joint_r", "joint_f1",
]


# =============================================================================
# Main
# =============================================================================

def main():
    print("=" * 60)
    print("Session Aggregation (HotpotQA)")
    print("=" * 60)

    # Load performance data
    print(f"\nLoading {PERFORMANCE_FILE.name}...")
    perf = pd.read_parquet(PERFORMANCE_FILE)
    print(f"  {len(perf)} rows, {len(perf.columns)} columns")

    # Load quality data
    print(f"Loading {QUALITY_FILE.name}...")
    qual = pd.read_parquet(QUALITY_FILE)
    print(f"  {len(qual)} rows, {len(qual.columns)} columns")

    # Select only quality metric columns + session_id (avoid duplicating identity cols)
    qual_cols = ["session_id"] + [m for m in QUALITY_METRICS if m in qual.columns]
    qual_slim = qual[qual_cols]

    # Join on session_id
    print("\nJoining performance + quality...")
    df = perf.merge(qual_slim, on="session_id", how="left")
    print(f"  Joined: {len(df)} rows, {len(df.columns)} columns")

    # Sanity checks
    n_queries = df["query_id"].nunique()
    n_configs = df["config_id"].nunique()
    print(f"\n  Queries: {n_queries}")
    print(f"  Configs: {n_configs} ({sorted(df['config_id'].unique())})")
    print(f"  Expected sessions: {n_queries} × {n_configs} = {n_queries * n_configs}")
    print(f"  Actual sessions:   {len(df)}")

    # Quality metric summary
    print("\n  Quality metrics:")
    for m in QUALITY_METRICS:
        if m in df.columns:
            nan = df[m].isna().sum()
            mean = df[m].mean()
            print(f"    {m:45s}  mean={mean:.3f}  NaN={nan}")

    # Save
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / "aggregated_sessions.parquet"
    df.to_parquet(out_path, index=False)
    print(f"\nSaved {len(df)} rows to {out_path}")

    # Also print RAGAS distribution for reference
    print("\n  RAGAS distribution:")
    for m in ["faithfulness", "factual_correctness",
              "llm_context_precision_with_reference", "context_recall"]:
        if m in df.columns:
            col = df[m].dropna()
            print(f"    {m}: p25={col.quantile(.25):.3f}  p50={col.quantile(.50):.3f}  "
                  f"p75={col.quantile(.75):.3f}  sat@1={( col == 1.0).mean()*100:.1f}%  "
                  f"floor@0={(col == 0.0).mean()*100:.1f}%")

    print("\nDone.")


if __name__ == "__main__":
    main()
