"""
Data Processing Module

Transforms raw data into analysis-ready format:
- Assign config_id from (hyde, reranking, search_type) tuples
- Compute per-session energy totals (MAX-MIN method)
- Pivot to wide format
- Add derived metrics (per-token, per-second, etc.)
"""

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from .loaders import RawData

logger = logging.getLogger(__name__)


@dataclass
class ProcessedData:
    """Container for processed analysis data."""

    sessions: pd.DataFrame  # With config_id assigned
    per_session_energy: pd.DataFrame  # node×device totals per session
    analysis_df: pd.DataFrame  # Wide format with all metrics


def normalize_config(cfg: dict) -> tuple[bool, bool, str]:
    """
    Normalize config dict to comparable tuple.

    Args:
        cfg: Config dict with 'hyde', 'reranking', and 'search_type' keys

    Returns:
        (hyde, reranking, search_type) tuple with boolean values and search_type string

    Examples:
        {'hyde': True, 'reranking': False, 'search_type': 'dense'} → (True, False, 'dense')
        {'hyde': 'true', 'reranking': false, 'search_type': 'hybrid'} → (True, False, 'hybrid')
    """
    hyde = bool(cfg.get("hyde", False))
    reranking = bool(cfg.get("reranking", False))
    search_type = cfg.get("search_type", "dense")
    return (hyde, reranking, search_type)


def assign_config_ids(sessions: pd.DataFrame, config_map: dict) -> pd.DataFrame:
    """
    Map (hyde, reranking, search_type) tuple to config_id.

    Automatically detects configs not in config_map and assigns "C_unknown_X".

    Args:
        sessions: DataFrame with 'config' column (dict)
        config_map: Config mapping from config.yaml configs section

    Returns:
        DataFrame with new 'config_id' column

    Side effects:
        Logs warnings for unknown configs
    """
    logger.info("Assigning config_ids...")

    # Build lookup table from config_map
    lookup = {}
    for cid, spec in config_map.items():
        key = normalize_config(spec)
        lookup[key] = cid

    logger.debug(f"Known configs: {lookup}")

    # Assign config_id to each session
    def map_row(row):
        # Build config dict from flattened columns (hyde, reranking, search_type)
        cfg = {
            "hyde": row.get("hyde", False),
            "reranking": row.get("reranking", False),
            "search_type": row.get("search_type", "dense"),
        }

        key = normalize_config(cfg)
        config_id = lookup.get(key, f"C_unknown_{hash(key) % 1000}")

        if config_id.startswith("C_unknown"):
            logger.debug(f"Unknown config {key} → {config_id}")

        return config_id

    sessions = sessions.copy()
    sessions["config_id"] = sessions.apply(map_row, axis=1)

    # Log unknown configs summary
    unknown = sessions[sessions["config_id"].str.startswith("C_unknown")]
    if not unknown.empty:
        logger.warning(f"Found {len(unknown)} sessions with unknown configs")
        logger.warning(f"  Unknown config IDs: {unknown['config_id'].unique().tolist()}")

    # Log config distribution
    logger.info(f"Config distribution:\n{sessions['config_id'].value_counts().to_string()}")

    return sessions


def compute_per_session_energy(
    energy: pd.DataFrame, cpu_factor: float, gpu_factor: float
) -> pd.DataFrame:
    """
    Compute MAX-MIN energy totals per session×node×device.

    This method is robust to:
    - Missing samples (just needs min and max)
    - Clock domain differences (no alignment required)
    - Counter resets (assumes monotonic within session)

    Args:
        energy: Raw energy DataFrame (session_id, node, device, t_mono, energy_raw)
        cpu_factor: Conversion factor for CPU energy (µJ → J)
        gpu_factor: Conversion factor for GPU energy (mJ → J)

    Returns:
        DataFrame with columns: session_id, node, device, energy_J, sample_count
    """
    logger.info("Computing per-session energy totals (MAX-MIN method)...")

    rows = []
    for (sid, node, device), g in energy.groupby(["session_id", "node", "device"]):
        mn = g["energy_raw"].min()
        mx = g["energy_raw"].max()
        diff = mx - mn

        # Convert to Joules based on device type
        if device == "cpu":
            energy_J = diff / cpu_factor
        elif device == "gpu":
            energy_J = diff / gpu_factor
        else:
            logger.warning(f"Unknown device '{device}' for session {sid}, node {node}")
            energy_J = 0.0

        rows.append(
            {
                "session_id": sid,
                "node": node,
                "device": device,
                "energy_J": energy_J,
                "counter_min": mn,
                "counter_max": mx,
                "sample_count": len(g),
            }
        )

    df = pd.DataFrame(rows)
    logger.info(f"✓ Computed energy for {df['session_id'].nunique()} sessions")
    logger.info(f"  Total groups (session×node×device): {len(df)}")

    return df


def pivot_energy_wide(per_session: pd.DataFrame, nodes: list[str]) -> pd.DataFrame:
    """
    Pivot energy to wide format: session_id, {node}_{device}, totals.

    Adds columns:
    - {node}_cpu, {node}_gpu for each node
    - {node}_total_J for each node
    - cpu_total_J, gpu_total_J across all nodes
    - total_energy_J across everything

    Args:
        per_session: Per-session energy DataFrame
        nodes: List of node names

    Returns:
        Wide format DataFrame with energy columns
    """
    logger.info("Pivoting energy to wide format...")

    # Pivot node×device to columns
    pivot = per_session.pivot_table(
        index="session_id", columns=["node", "device"], values="energy_J", fill_value=0.0
    )

    # Flatten multi-level column names: (node, device) → "node_device"
    pivot.columns = ["_".join(c) for c in pivot.columns]
    pivot = pivot.reset_index()

    # Add per-node totals
    for node in nodes:
        cpu_col = f"{node}_cpu"
        gpu_col = f"{node}_gpu"
        cols = [c for c in [cpu_col, gpu_col] if c in pivot.columns]
        if cols:
            pivot[f"{node}_total_J"] = pivot[cols].sum(axis=1)

    # Add device totals (CPU vs GPU across all nodes)
    cpu_cols = [c for c in pivot.columns if c.endswith("_cpu")]
    gpu_cols = [c for c in pivot.columns if c.endswith("_gpu")]
    pivot["cpu_total_J"] = pivot[cpu_cols].sum(axis=1) if cpu_cols else 0.0
    pivot["gpu_total_J"] = pivot[gpu_cols].sum(axis=1) if gpu_cols else 0.0

    # Add total energy across everything
    energy_cols = [c for c in pivot.columns if c != "session_id" and c.endswith("_J")]
    pivot["total_energy_J"] = pivot[energy_cols].sum(axis=1)

    logger.info(f"✓ Pivoted energy: {len(pivot)} sessions × {len(pivot.columns)} columns")

    return pivot


def add_derived_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add derived metrics to analysis DataFrame.

    New columns:
    - energy_per_token_J: total_energy_J / tokens_total_tokens
    - energy_per_second_J: total_energy_J / (total_time_ms / 1000)
    - total_energy_Wh: total_energy_J / 3600
    - throughput_tokens_per_sec: tokens_total_tokens / (total_time_ms / 1000)

    Args:
        df: Analysis DataFrame (must have total_energy_J, tokens_*, total_time_ms)

    Returns:
        DataFrame with new derived metric columns
    """
    logger.info("Adding derived metrics...")

    df = df.copy()

    # Fix TTFT: recorded ttft_ms only measures final LLM generation call,
    # not full pipeline. Proxy: pipeline_ttft = total_time - generation_time
    if "ttft_ms" in df.columns and "total_time_ms" in df.columns:
        df["ttft_generation_ms"] = df["ttft_ms"]
        df["ttft_ms"] = df["total_time_ms"] - df["ttft_generation_ms"]

    # Energy per token (J/token)
    if "tokens_total_tokens" in df.columns:
        df["energy_per_token_J"] = df["total_energy_J"] / df["tokens_total_tokens"].replace(
            0, np.nan
        )

    # Energy per second (J/s, similar to power)
    if "total_time_ms" in df.columns:
        df["energy_per_second_J"] = df["total_energy_J"] / (
            df["total_time_ms"] / 1000.0
        ).replace(0, np.nan)

    # Total energy in Wh (for easier interpretation)
    df["total_energy_Wh"] = df["total_energy_J"] / 3600.0

    # Throughput (tokens/sec)
    if "tokens_total_tokens" in df.columns and "total_time_ms" in df.columns:
        df["throughput_tokens_per_sec"] = df["tokens_total_tokens"] / (
            df["total_time_ms"] / 1000.0
        ).replace(0, np.nan)

    # Token breakdown percentages (if tokens are available)
    token_cols = [
        "tokens_query_tokens",
        "tokens_augm_tokens",
        "tokens_context_tokens",
        "tokens_answer_tokens",
    ]
    if all(col in df.columns for col in token_cols):
        total_tokens = df["tokens_total_tokens"].replace(0, np.nan)
        df["pct_query_tokens"] = 100 * df["tokens_query_tokens"] / total_tokens
        df["pct_augm_tokens"] = 100 * df["tokens_augm_tokens"] / total_tokens
        df["pct_context_tokens"] = 100 * df["tokens_context_tokens"] / total_tokens
        df["pct_answer_tokens"] = 100 * df["tokens_answer_tokens"] / total_tokens

    logger.info(f"✓ Added {len([c for c in df.columns if c not in df.columns])} derived metrics")

    return df


STAGE_NAMES = ["embedding", "prompt_augmenting", "retrieval_db", "rerank", "generation"]

STAGE_NODE_MAP = {
    "embedding": "embedding",
    "prompt_augmenting": "vllm",
    "retrieval_db": "milvus",
    "rerank": "embedding",
    "generation": "vllm",
}


def compute_stage_energy(
    energy: pd.DataFrame,
    stages_df: pd.DataFrame,
    cpu_factor: float,
    gpu_factor: float,
    stage_node_map: Optional[dict[str, str]] = None,
) -> pd.DataFrame:
    """
    Compute per-session stage-level energy attribution.

    For each session and pipeline stage, finds energy samples on the stage's
    node bracketing the time interval and computes MAX-MIN delta in Joules.

    Args:
        energy: Raw energy DataFrame (session_id, node, device, t_mono, energy_raw)
        stages_df: Stages DataFrame (session_id, stages dict)
        cpu_factor: Conversion divisor for CPU energy (raw units → J)
        gpu_factor: Conversion divisor for GPU energy (raw units → J)
        stage_node_map: Override for stage-to-node mapping

    Returns:
        DataFrame with session_id + stage_energy_*_J columns
    """
    logger.info("Computing stage-level energy attribution...")

    snmap = stage_node_map or STAGE_NODE_MAP

    # Pre-group energy by (session_id, node, device) for fast lookup
    energy_groups = {}
    for (sid, node, device), g in energy.groupby(["session_id", "node", "device"]):
        energy_groups[(sid, node, device)] = g.sort_values("t_mono")

    # Build stages lookup: session_id -> stages dict
    stages_lookup = {}
    for _, row in stages_df.iterrows():
        stages_lookup[row["session_id"]] = row["stages"]

    rows = []
    for sid, stage_dict in stages_lookup.items():
        result = {"session_id": sid}

        for stage_name in STAGE_NAMES:
            col_name = f"stage_energy_{stage_name}_J"
            intervals = stage_dict.get(stage_name, [])

            if not intervals:
                result[col_name] = 0.0
                continue

            node = snmap.get(stage_name)
            if not node:
                result[col_name] = 0.0
                continue

            stage_energy = 0.0
            for interval in intervals:
                start, end = interval["start"], interval["end"]

                for device in ["cpu", "gpu"]:
                    g = energy_groups.get((sid, node, device))
                    if g is None or len(g) < 2:
                        continue

                    # Find samples bracketing the interval
                    mask = (g["t_mono"] >= start - 0.5) & (g["t_mono"] <= end + 0.5)
                    samples = g[mask]

                    if len(samples) < 2:
                        continue

                    delta_raw = samples["energy_raw"].iloc[-1] - samples["energy_raw"].iloc[0]
                    if delta_raw < 0:
                        continue

                    factor = cpu_factor if device == "cpu" else gpu_factor
                    stage_energy += delta_raw / factor

            result[col_name] = stage_energy

        rows.append(result)

    df = pd.DataFrame(rows)
    logger.info(f"  Computed stage energy for {len(df)} sessions")
    return df


def process_data(raw: RawData, config: dict) -> ProcessedData:
    """
    Main entry point: Transform raw data to processed format.

    Pipeline:
    1. Assign config_id to sessions
    2. Compute per-session energy (MAX-MIN)
    3. Pivot energy to wide format
    4. Merge energy with sessions metadata
    5. Add derived metrics

    Args:
        raw: RawData from loaders
        config: Configuration dict

    Returns:
        ProcessedData with analysis-ready DataFrames
    """
    logger.info("=" * 60)
    logger.info("PROCESSING DATA")
    logger.info("=" * 60)

    # Step 1: Assign config_id
    sessions = assign_config_ids(raw.sessions, config["configs"])

    # Step 2: Compute per-session energy
    per_session_energy = compute_per_session_energy(
        raw.energy,
        cpu_factor=config["units"]["cpu_energy_factor"],
        gpu_factor=config["units"]["gpu_energy_factor"],
    )

    # Step 3: Pivot energy to wide format
    energy_wide = pivot_energy_wide(per_session_energy, config["hardware"]["nodes"])

    # Step 4: Merge energy with sessions metadata
    analysis_df = sessions.merge(energy_wide, on="session_id", how="inner")
    logger.info(f"✓ Merged sessions and energy: {len(analysis_df)} sessions")

    # Check for sessions without energy data
    missing_energy = set(sessions["session_id"]) - set(energy_wide["session_id"])
    if missing_energy:
        logger.warning(f"⚠ {len(missing_energy)} sessions missing energy data")
        logger.debug(f"Missing energy for: {list(missing_energy)[:5]}...")

    # Step 4b: Compute stage energy (optional, requires stages data)
    if raw.stages is not None:
        stage_node_map = config.get("stage_node_map", None)
        stage_energy = compute_stage_energy(
            raw.energy,
            raw.stages,
            cpu_factor=config["units"]["cpu_energy_factor"],
            gpu_factor=config["units"]["gpu_energy_factor"],
            stage_node_map=stage_node_map,
        )
        analysis_df = analysis_df.merge(stage_energy, on="session_id", how="left")
        stage_cols = [c for c in stage_energy.columns if c.startswith("stage_energy_")]
        analysis_df[stage_cols] = analysis_df[stage_cols].fillna(0.0)
        logger.info(f"  Merged stage energy: {len(stage_cols)} stage columns added")
    else:
        logger.info("Stages data not available, skipping stage energy computation")

    # Step 5: Add derived metrics
    analysis_df = add_derived_metrics(analysis_df)

    logger.info(f"✓ Final analysis DataFrame: {analysis_df.shape}")
    logger.info("=" * 60)

    return ProcessedData(
        sessions=sessions, per_session_energy=per_session_energy, analysis_df=analysis_df
    )
