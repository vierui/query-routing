"""
Data Validation Module

Validates data quality and alignment:
- Session ID overlap between energy and metadata
- Energy counter monotonicity (no resets/errors)
- Config coverage (all sessions mapped to known configs)
- Completeness (sufficient samples, no empty groups)

All validation is non-blocking (warnings vs errors).
"""

import logging
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from .loaders import RawData
from .processors import ProcessedData

logger = logging.getLogger(__name__)


@dataclass
class ValidationResult:
    """Validation results with errors, warnings, and stats."""

    is_valid: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)

    def add_error(self, message: str):
        """Add an error (makes validation invalid)."""
        self.errors.append(message)
        self.is_valid = False
        logger.error(f"ERROR: {message}")

    def add_warning(self, message: str):
        """Add a warning (doesn't invalidate, just logs)."""
        self.warnings.append(message)
        logger.warning(f"WARNING: {message}")

    def add_stat(self, key: str, value: Any):
        """Add a statistic."""
        self.stats[key] = value


def validate_energy_alignment(energy: pd.DataFrame, sessions: pd.DataFrame) -> ValidationResult:
    """
    Check session_id overlap between energy and metadata.

    Args:
        energy: Energy DataFrame
        sessions: Sessions DataFrame

    Returns:
        ValidationResult with alignment statistics
    """
    result = ValidationResult(is_valid=True)

    energy_sessions = set(energy["session_id"].unique())
    meta_sessions = set(sessions["session_id"].unique())

    missing_energy = meta_sessions - energy_sessions
    missing_meta = energy_sessions - meta_sessions
    complete = energy_sessions & meta_sessions

    result.add_stat("sessions_with_energy", len(energy_sessions))
    result.add_stat("sessions_with_metadata", len(meta_sessions))
    result.add_stat("sessions_complete", len(complete))
    result.add_stat("sessions_missing_energy", len(missing_energy))
    result.add_stat("sessions_missing_metadata", len(missing_meta))

    if missing_energy:
        result.add_warning(f"{len(missing_energy)} sessions missing energy data")
        result.add_stat("example_missing_energy", list(missing_energy)[:3])

    if missing_meta:
        result.add_warning(f"{len(missing_meta)} sessions missing metadata")
        result.add_stat("example_missing_metadata", list(missing_meta)[:3])

    if not complete:
        result.add_error("No sessions with both energy and metadata")

    logger.info(
        f"Alignment: {len(complete)} complete, "
        f"{len(missing_energy)} missing energy, "
        f"{len(missing_meta)} missing metadata"
    )

    return result


def validate_monotonicity(energy: pd.DataFrame) -> ValidationResult:
    """
    Check for negative energy counter diffs (resets/errors).

    Energy counters should be monotonically increasing within each
    session×node×device group.

    Args:
        energy: Energy DataFrame

    Returns:
        ValidationResult with monotonicity statistics
    """
    result = ValidationResult(is_valid=True)

    # Sort by timestamp within each group
    sorted_energy = energy.sort_values(["session_id", "node", "device", "t_mono"])

    # Compute diffs within groups
    diffs = (
        sorted_energy.groupby(["session_id", "node", "device"])["energy_raw"]
        .diff()
        .fillna(0)
    )

    negative_count = (diffs < 0).sum()
    total_diffs = len(diffs) - sorted_energy.groupby(["session_id", "node", "device"]).size().sum()

    result.add_stat("total_transitions", int(total_diffs))
    result.add_stat("negative_transitions", int(negative_count))

    if negative_count > 0:
        pct = 100 * negative_count / max(total_diffs, 1)
        result.add_warning(
            f"Monotonicity violations: {negative_count} negative diffs ({pct:.2f}%)"
        )

        # Find examples of violations
        violations = sorted_energy[diffs < 0][["session_id", "node", "device", "t_mono"]]
        result.add_stat("example_violations", violations.head(3).to_dict("records"))

    logger.info(f"Monotonicity: {negative_count} violations out of {total_diffs} transitions")

    return result


def validate_config_coverage(sessions: pd.DataFrame, config_map: dict) -> ValidationResult:
    """
    Check if all sessions have valid config mappings.

    Args:
        sessions: Sessions DataFrame (must have config_id column)
        config_map: Config mapping from config.yaml

    Returns:
        ValidationResult with config coverage statistics
    """
    result = ValidationResult(is_valid=True)

    if "config_id" not in sessions.columns:
        result.add_error("Sessions DataFrame missing 'config_id' column")
        return result

    known_configs = set(config_map.keys())
    found_configs = set(sessions["config_id"].unique())

    unknown_configs = {c for c in found_configs if c.startswith("C_unknown")}
    known_found = found_configs - unknown_configs

    result.add_stat("known_configs_expected", sorted(known_configs))
    result.add_stat("known_configs_found", sorted(known_found))
    result.add_stat("unknown_configs_found", sorted(unknown_configs))
    result.add_stat("sessions_with_unknown_config", len(sessions[sessions["config_id"].str.startswith("C_unknown")]))

    if unknown_configs:
        count = len(sessions[sessions["config_id"].str.startswith("C_unknown")])
        result.add_warning(f"{count} sessions with unknown configs: {unknown_configs}")

    missing_configs = known_configs - known_found
    if missing_configs:
        result.add_warning(f"Expected configs not found in data: {missing_configs}")

    logger.info(f"Config coverage: {len(known_found)}/{len(known_configs)} expected configs found")

    return result


def validate_completeness(data: ProcessedData, min_samples: int = 2) -> ValidationResult:
    """
    Check for sufficient data completeness.

    Validates:
    - Minimum samples per config
    - No empty query types
    - Energy data completeness

    Args:
        data: ProcessedData
        min_samples: Minimum samples required per group

    Returns:
        ValidationResult with completeness statistics
    """
    result = ValidationResult(is_valid=True)

    df = data.analysis_df

    # Check samples per config
    config_counts = df["config_id"].value_counts().to_dict()
    result.add_stat("samples_per_config", config_counts)

    for config_id, count in config_counts.items():
        if count < min_samples:
            result.add_warning(
                f"Config {config_id} has only {count} samples (min {min_samples} recommended)"
            )

    # Check for query types (if available)
    if "query_type" in df.columns:
        query_type_counts = df["query_type"].value_counts().to_dict()
        result.add_stat("samples_per_query_type", query_type_counts)

        for qtype, count in query_type_counts.items():
            if count < min_samples:
                result.add_warning(
                    f"Query type '{qtype}' has only {count} samples (min {min_samples} recommended)"
                )

    # Check energy completeness
    if "total_energy_J" in df.columns:
        zero_energy = (df["total_energy_J"] == 0).sum()
        if zero_energy > 0:
            result.add_warning(f"{zero_energy} sessions with zero total energy")
            result.add_stat("sessions_with_zero_energy", zero_energy)

    # Check for missing derived metrics
    expected_metrics = ["energy_per_token_J", "throughput_tokens_per_sec"]
    for metric in expected_metrics:
        if metric in df.columns:
            null_count = df[metric].isna().sum()
            if null_count > 0:
                result.add_stat(f"{metric}_null_count", null_count)

    logger.info(f"Completeness: {len(df)} sessions across {len(config_counts)} configs")

    return result


def validate_all(raw: RawData, processed: ProcessedData, config: dict) -> ValidationResult:
    """
    Run all validations and return comprehensive report.

    Args:
        raw: RawData
        processed: ProcessedData
        config: Configuration dict

    Returns:
        Combined ValidationResult with all checks
    """
    logger.info("=" * 60)
    logger.info("VALIDATION")
    logger.info("=" * 60)

    combined = ValidationResult(is_valid=True)

    # Run individual validations
    validations = [
        ("Energy Alignment", validate_energy_alignment(raw.energy, raw.sessions)),
        ("Monotonicity", validate_monotonicity(raw.energy)),
        ("Config Coverage", validate_config_coverage(processed.sessions, config["configs"])),
        ("Completeness", validate_completeness(processed, config["statistics"]["min_samples"])),
    ]

    for name, result in validations:
        logger.info(f"--- {name} ---")
        if not result.is_valid:
            combined.is_valid = False
        combined.errors.extend(result.errors)
        combined.warnings.extend(result.warnings)
        combined.stats[name.lower().replace(" ", "_")] = result.stats

    # Summary
    logger.info("=" * 60)
    logger.info("VALIDATION SUMMARY")
    logger.info("=" * 60)
    logger.info(f"Valid: {combined.is_valid}")
    logger.info(f"Errors: {len(combined.errors)}")
    logger.info(f"Warnings: {len(combined.warnings)}")

    if combined.errors:
        logger.error("Errors found:")
        for err in combined.errors:
            logger.error(f"  - {err}")

    if combined.warnings:
        logger.warning("Warnings:")
        for warn in combined.warnings:
            logger.warning(f"  - {warn}")

    logger.info("=" * 60)

    return combined
