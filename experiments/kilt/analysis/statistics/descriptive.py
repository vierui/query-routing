"""
Statistical Computations Module

Provides descriptive statistics with confidence intervals:
- Mean, std, SEM, CI
- Aggregations by group
- Delta computations (difference from baseline)

Uses t-distribution for small samples (n<30), z-distribution for large.
"""

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
import scipy.stats

logger = logging.getLogger(__name__)


@dataclass
class DescriptiveStats:
    """Comprehensive descriptive statistics with confidence intervals."""

    count: int
    mean: float
    std: float
    sem: float  # Standard error of the mean
    ci95_low: float  # 95% CI lower bound
    ci95_high: float  # 95% CI upper bound
    ci95_delta: float  # Half-width of 95% CI
    min: float
    max: float
    median: float


def compute_ci(
    data: np.ndarray, confidence: float = 0.95, use_t_distribution: bool = True
) -> tuple[float, float, float]:
    """
    Compute confidence interval for mean.

    Args:
        data: Array of values
        confidence: Confidence level (default 0.95 for 95% CI)
        use_t_distribution: Use t-dist for n<30, z-dist otherwise

    Returns:
        Tuple of (ci_low, ci_high, ci_delta)
        Returns (nan, nan, nan) if n < 2
    """
    n = len(data)

    if n < 2:
        return (np.nan, np.nan, np.nan)

    mean = np.mean(data)
    sem = scipy.stats.sem(data)  # Standard error of mean

    # Choose distribution based on sample size
    if use_t_distribution and n < 30:
        # t-distribution for small samples
        critical_value = scipy.stats.t.ppf((1 + confidence) / 2, df=n - 1)
    else:
        # z-distribution for large samples
        critical_value = scipy.stats.norm.ppf((1 + confidence) / 2)

    ci_delta = critical_value * sem
    ci_low = mean - ci_delta
    ci_high = mean + ci_delta

    return (ci_low, ci_high, ci_delta)


def compute_descriptive_stats(
    data: np.ndarray, confidence: float = 0.95, use_t_distribution: bool = True
) -> DescriptiveStats:
    """
    Compute comprehensive descriptive statistics.

    Args:
        data: Array of values
        confidence: Confidence level for CI
        use_t_distribution: Use t-dist for small samples

    Returns:
        DescriptiveStats object with all statistics
    """
    data = np.asarray(data)
    data = data[~np.isnan(data)]  # Remove NaN values

    if len(data) == 0:
        # Return NaN stats for empty data
        return DescriptiveStats(
            count=0,
            mean=np.nan,
            std=np.nan,
            sem=np.nan,
            ci95_low=np.nan,
            ci95_high=np.nan,
            ci95_delta=np.nan,
            min=np.nan,
            max=np.nan,
            median=np.nan,
        )

    ci_low, ci_high, ci_delta = compute_ci(data, confidence, use_t_distribution)

    return DescriptiveStats(
        count=len(data),
        mean=float(np.mean(data)),
        std=float(np.std(data, ddof=1)) if len(data) > 1 else 0.0,
        sem=float(scipy.stats.sem(data)) if len(data) > 1 else 0.0,
        ci95_low=float(ci_low),
        ci95_high=float(ci_high),
        ci95_delta=float(ci_delta),
        min=float(np.min(data)),
        max=float(np.max(data)),
        median=float(np.median(data)),
    )


def aggregate_by_group(
    df: pd.DataFrame,
    group_cols: list[str],
    value_col: str,
    confidence: float = 0.95,
    use_t_distribution: bool = True,
) -> pd.DataFrame:
    """
    Group data and compute statistics with CI for each group.

    Args:
        df: DataFrame with data
        group_cols: Columns to group by
        value_col: Column to aggregate
        confidence: Confidence level
        use_t_distribution: Use t-dist for small samples

    Returns:
        DataFrame with columns: group_cols, count, mean, std, sem, ci95_low, ci95_high, ci95_delta
    """

    def stats_func(series):
        """Compute stats for a series."""
        stats = compute_descriptive_stats(
            series.values, confidence=confidence, use_t_distribution=use_t_distribution
        )
        return pd.Series(
            {
                "count": stats.count,
                "mean": stats.mean,
                "std": stats.std,
                "sem": stats.sem,
                "ci95_low": stats.ci95_low,
                "ci95_high": stats.ci95_high,
                "ci95_delta": stats.ci95_delta,
                "min": stats.min,
                "max": stats.max,
                "median": stats.median,
            }
        )

    result = df.groupby(group_cols)[value_col].apply(stats_func)

    # Unstack the MultiIndex Series to get a DataFrame
    if isinstance(result, pd.Series) and isinstance(result.index, pd.MultiIndex):
        result = result.unstack()

    result = result.reset_index()

    return result


def compute_delta_stats(
    df: pd.DataFrame,
    baseline_config: str,
    value_col: str,
    group_cols: Optional[list[str]] = None,
    confidence: float = 0.95,
) -> pd.DataFrame:
    """
    Compute delta (difference) from baseline config.

    For each config, computes:
    - delta_mean: mean(config) - mean(baseline)
    - delta_pct: (delta_mean / mean(baseline)) * 100
    - delta_ci95_low, delta_ci95_high: Confidence interval for delta

    Args:
        df: DataFrame with data (must have 'config_id' column)
        baseline_config: Config ID to use as baseline (e.g., "C0")
        value_col: Column to compute delta for
        group_cols: Additional grouping columns (optional)
        confidence: Confidence level

    Returns:
        DataFrame with delta statistics per config (and group if specified)

    Note:
        Delta CI is computed using independent samples (not paired).
        For paired data, use a different method.
    """
    if group_cols is None:
        group_cols = []

    # Get baseline values
    baseline_df = df[df["config_id"] == baseline_config]

    if baseline_df.empty:
        logger.warning(f"No data found for baseline config '{baseline_config}'")
        return pd.DataFrame()

    # Compute stats for all configs
    all_groups = ["config_id"] + group_cols
    stats_df = aggregate_by_group(df, all_groups, value_col, confidence)

    # Get baseline stats
    baseline_stats = stats_df[stats_df["config_id"] == baseline_config]

    # Merge baseline stats for comparison
    if group_cols:
        # Join on group_cols
        baseline_stats = baseline_stats.rename(
            columns={
                "mean": "baseline_mean",
                "sem": "baseline_sem",
                "count": "baseline_count",
            }
        )
        result = stats_df.merge(baseline_stats[group_cols + ["baseline_mean", "baseline_sem", "baseline_count"]], on=group_cols, how="left")
    else:
        # Single baseline value for all
        baseline_mean = baseline_stats["mean"].iloc[0]
        baseline_sem = baseline_stats["sem"].iloc[0]
        baseline_count = baseline_stats["count"].iloc[0]
        result = stats_df.copy()
        result["baseline_mean"] = baseline_mean
        result["baseline_sem"] = baseline_sem
        result["baseline_count"] = baseline_count

    # Compute delta
    result["delta_mean"] = result["mean"] - result["baseline_mean"]
    result["delta_pct"] = 100 * result["delta_mean"] / result["baseline_mean"].replace(0, np.nan)

    # Compute delta CI (independent samples)
    # SE(delta) = sqrt(SE1^2 + SE2^2)
    result["delta_sem"] = np.sqrt(result["sem"] ** 2 + result["baseline_sem"] ** 2)

    # Use t-distribution with Welch-Satterthwaite degrees of freedom
    # df ≈ (SE1^2 + SE2^2)^2 / (SE1^4/(n1-1) + SE2^4/(n2-1))
    se1_sq = result["sem"] ** 2
    se2_sq = result["baseline_sem"] ** 2
    n1 = result["count"]
    n2 = result["baseline_count"]

    df_welch = ((se1_sq + se2_sq) ** 2) / (
        (se1_sq**2 / (n1 - 1).clip(lower=1)) + (se2_sq**2 / (n2 - 1).clip(lower=1))
    )

    # Critical value from t-distribution
    t_critical = scipy.stats.t.ppf((1 + confidence) / 2, df=df_welch)
    result["delta_ci95_delta"] = t_critical * result["delta_sem"]
    result["delta_ci95_low"] = result["delta_mean"] - result["delta_ci95_delta"]
    result["delta_ci95_high"] = result["delta_mean"] + result["delta_ci95_delta"]

    logger.debug(f"Computed delta from baseline '{baseline_config}' for {len(result)} groups")

    return result


def generate_summary_table(df: pd.DataFrame, value_cols: list[str]) -> pd.DataFrame:
    """
    Generate summary statistics table for multiple metrics.

    Args:
        df: DataFrame with data (must have 'config_id' column)
        value_cols: List of columns to summarize

    Returns:
        Multi-index DataFrame with summary stats per config per metric
    """
    summary_list = []

    for col in value_cols:
        if col not in df.columns:
            logger.warning(f"Column '{col}' not found, skipping")
            continue

        stats = df.groupby("config_id")[col].agg(["count", "mean", "std", "min", "max"]).reset_index()
        stats["metric"] = col
        summary_list.append(stats)

    if not summary_list:
        return pd.DataFrame()

    summary = pd.concat(summary_list, ignore_index=True)

    # Pivot to multi-index: (metric, stat) × config_id
    summary_pivot = summary.set_index(["metric", "config_id"]).T

    return summary_pivot
