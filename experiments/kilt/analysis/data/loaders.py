"""
Data Loading Module

Loads raw data from disk:
- sessions.json (JSONL format with session metadata)
- Energy CSVs (cpu/gpu per node)
- stages.jsonl (optional per-stage timing events)

All loaders handle missing files gracefully and standardize column names.
"""

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class RawData:
    """Container for all raw data loaded from disk."""

    sessions: pd.DataFrame
    energy: pd.DataFrame  # Long format: session_id, node, device, t_mono, energy_raw
    stages: Optional[pd.DataFrame] = None  # Optional


def load_sessions(filepath: Path) -> pd.DataFrame:
    """
    Load sessions.json (JSONL format) and flatten config/tokens.

    Args:
        filepath: Path to sessions.json

    Returns:
        DataFrame with columns: session_id, config, ttft_ms, total_time_ms,
                                tokens (flattened as tokens_*), query_id, etc.

    Raises:
        FileNotFoundError: If sessions.json doesn't exist
        ValueError: If file is empty or invalid JSON
    """
    if not filepath.exists():
        raise FileNotFoundError(f"Sessions file not found: {filepath}")

    logger.info(f"Loading sessions from {filepath}")

    # Load JSONL (one JSON object per line)
    rows = []
    with filepath.open("r") as f:
        for i, line in enumerate(f, start=1):
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                logger.warning(f"Invalid JSON at line {i}: {e}")
                continue

    if not rows:
        raise ValueError(f"No valid sessions found in {filepath}")

    df = pd.DataFrame(rows)

    # Flatten nested config and tokens dicts
    if "config" in df.columns:
        config_df = pd.json_normalize(df["config"])
        df = pd.concat([df.drop(columns=["config"]), config_df], axis=1)

    if "tokens" in df.columns:
        tokens_df = pd.json_normalize(df["tokens"]).add_prefix("tokens_")
        df = pd.concat([df.drop(columns=["tokens"]), tokens_df], axis=1)

    logger.info(f"Loaded {len(df)} sessions")
    if "config_id" in df.columns:
        logger.info(f"Config distribution:\n{df['config_id'].value_counts().to_string()}")

    return df


def load_energy_csv(filepath: Path, node: str, device: str) -> pd.DataFrame:
    """
    Load single energy CSV and standardize columns.

    Args:
        filepath: Path to energy CSV
        node: Node name (embedding, vllm, milvus)
        device: Device type (cpu, gpu)

    Returns:
        DataFrame with columns: session_id, t_mono, energy_raw, node, device

    Raises:
        FileNotFoundError: If CSV doesn't exist
        ValueError: If expected energy column is missing
    """
    if not filepath.exists():
        logger.warning(f"Missing energy CSV: {filepath.name}")
        return pd.DataFrame()

    logger.debug(f"Loading {filepath.name}")

    df = pd.read_csv(filepath)

    # Determine expected energy column name based on device
    if device == "cpu":
        energy_col = "cpu_energy_uj"
    elif device == "gpu":
        energy_col = "gpu_energy_mj"
    else:
        raise ValueError(f"Unknown device type: {device}")

    if energy_col not in df.columns:
        logger.error(
            f"{filepath.name}: missing column '{energy_col}'. "
            f"Found: {df.columns.tolist()}"
        )
        return pd.DataFrame()

    # Standardize column names
    df = df.rename(columns={energy_col: "energy_raw"})
    df["energy_raw"] = pd.to_numeric(df["energy_raw"], errors="coerce")

    # Add metadata
    df["node"] = node
    df["device"] = device

    # Keep only required columns
    df = df[["session_id", "t_mono", "energy_raw", "node", "device"]]

    logger.debug(f"  Loaded {len(df):,} samples")
    return df


def load_all_energy(
    results_dir: Path, nodes: list[str], devices: list[str], energy_pattern: str
) -> pd.DataFrame:
    """
    Load all energy CSVs into unified DataFrame.

    Args:
        results_dir: Directory containing energy CSVs
        nodes: List of node names (e.g., ['embedding', 'vllm', 'milvus'])
        devices: List of device types (e.g., ['cpu', 'gpu'])
        energy_pattern: Filename pattern (e.g., '{device}-node-{node}.csv')

    Returns:
        Combined DataFrame in long format with all energy samples

    Raises:
        ValueError: If no energy files are successfully loaded
    """
    logger.info("Loading energy data...")

    dfs = []
    for node in nodes:
        for device in devices:
            filename = energy_pattern.format(device=device, node=node)
            filepath = results_dir / filename

            df = load_energy_csv(filepath, node, device)
            if not df.empty:
                dfs.append(df)
                logger.info(f"  ✓ {filename}: {len(df):,} samples")

    if not dfs:
        raise ValueError("No energy CSVs loaded successfully")

    combined = pd.concat(dfs, ignore_index=True)
    logger.info(f"✓ Total energy samples: {len(combined):,}")
    logger.info(f"  Sessions: {combined['session_id'].nunique()}")
    logger.info(f"  Nodes: {combined['node'].unique().tolist()}")
    logger.info(f"  Devices: {combined['device'].unique().tolist()}")

    return combined


def load_stages(filepath: Path) -> Optional[pd.DataFrame]:
    """
    Load stages.jsonl (optional per-stage timing events).

    Args:
        filepath: Path to stages.jsonl

    Returns:
        DataFrame with columns: session_id, stages (dict) #created_at removed
        Returns None if file doesn't exist

    Note:
        The 'stages' column contains nested dicts with start/end timestamps.
        Processing this data requires careful handling of clock domains per node.
    """
    if not filepath.exists():
        logger.info(f"stages.jsonl not found (optional, skipping)")
        return None

    logger.info(f"Loading stages from {filepath}")

    rows = []
    with filepath.open("r") as f:
        for i, line in enumerate(f, start=1):
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                logger.warning(f"Invalid JSON at line {i}: {e}")
                continue

    if not rows:
        logger.warning(f"No valid stage records found in {filepath}")
        return None

    df = pd.DataFrame(rows)
    logger.info(f"Loaded {len(df)} stage records")

    return df


def load_all_data(config: dict) -> RawData:
    """
    Main entry point: Load all data based on config.

    Args:
        config: Configuration dict (loaded from config.yaml)

    Returns:
        RawData object containing sessions, energy, and optional stages

    Raises:
        FileNotFoundError: If required files are missing
        ValueError: If data is invalid or empty
    """
    # Resolve paths
    data_config = config["data"]
    results_dir = Path(data_config["results_dir"])

    # Make paths absolute relative to config file location
    # (Assuming config is in analysis/ and results are in ../results)
    if not results_dir.is_absolute():
        # Resolve relative to where config.yaml is located
        config_dir = Path(__file__).parent.parent  # analysis/ directory
        results_dir = (config_dir / results_dir).resolve()

    sessions_path = results_dir / data_config["sessions_file"]
    stages_path = results_dir / data_config["stages_file"]

    logger.info(f"Results directory: {results_dir}")
    logger.info(f"Sessions file: {sessions_path}")

    # Load data
    sessions = load_sessions(sessions_path)

    energy = load_all_energy(
        results_dir=results_dir,
        nodes=config["hardware"]["nodes"],
        devices=config["hardware"]["devices"],
        energy_pattern=data_config["energy_pattern"],
    )

    stages = load_stages(stages_path)

    return RawData(sessions=sessions, energy=energy, stages=stages)
