"""Statistics module: Descriptive statistics and CI computations."""

from .descriptive import (
    DescriptiveStats,
    aggregate_by_group,
    compute_ci,
    compute_delta_stats,
    compute_descriptive_stats,
)

__all__ = [
    "DescriptiveStats",
    "compute_ci",
    "compute_descriptive_stats",
    "aggregate_by_group",
    "compute_delta_stats",
]
