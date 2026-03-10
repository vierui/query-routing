"""
Latency Plots Module - Section 5.2

Generates all plots for thesis validation chapter section 5.2:
1. Latency by config (TTFT and Total Response Time)
2. Feature latency contribution (delta from baseline)
3. Query-type sensitivity
4. Latency distribution
5. Stage breakdown (if stages data available)
"""

import logging
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..statistics.descriptive import aggregate_by_group, compute_delta_stats
from .components import plot_bars_with_ci, plot_boxplot
from .styles import ColorScheme, get_config_colors
from .utils import configure_axes, get_figsize, save_plot

logger = logging.getLogger(__name__)


def plot_latency_by_config(
    df: pd.DataFrame,
    colors: ColorScheme,
    config: dict,
    configs_to_plot: Optional[list[str]] = None,
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """
    Section 5.2: Latency comparison (TTFT and Total Response Time).

    Creates a dual-metric bar chart showing both TTFT and total_time_ms.

    Args:
        df: Analysis DataFrame
        colors: ColorScheme
        config: Configuration dict
        configs_to_plot: Optional list of configs to include
        save_path: Optional path to save plot

    Returns:
        Matplotlib Figure
    """
    logger.info("Generating: Latency by config")

    # Filter configs
    if configs_to_plot:
        df = df[df["config_id"].isin(configs_to_plot)]

    # Create subplots for TTFT and Total Time
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=get_figsize("double", config))

    # TTFT
    ttft_stats = aggregate_by_group(
        df,
        group_cols=["config_id"],
        value_col="ttft_ms",
        confidence=config["statistics"]["confidence_level"],
    ).sort_values("config_id")

    config_colors = get_config_colors(ttft_stats["config_id"].tolist(), colors)

    plot_bars_with_ci(
        ax1,
        x_labels=ttft_stats["config_id"].tolist(),
        means=ttft_stats["mean"].values,
        ci_low=ttft_stats["ci95_low"].values,
        ci_high=ttft_stats["ci95_high"].values,
        colors=config_colors,
    )
    configure_axes(ax1, xlabel="Configuration", ylabel="TTFT (ms)", title="Time to First Token")

    # Total Response Time
    total_stats = aggregate_by_group(
        df,
        group_cols=["config_id"],
        value_col="total_time_ms",
        confidence=config["statistics"]["confidence_level"],
    ).sort_values("config_id")

    plot_bars_with_ci(
        ax2,
        x_labels=total_stats["config_id"].tolist(),
        means=total_stats["mean"].values,
        ci_low=total_stats["ci95_low"].values,
        ci_high=total_stats["ci95_high"].values,
        colors=config_colors,
    )
    configure_axes(ax2, xlabel="Configuration", ylabel="Total Time (ms)", title="Total Response Time")

    plt.tight_layout()

    if save_path:
        save_plot(fig, save_path, dpi=config["plotting"]["dpi"])

    return fig


def plot_feature_latency_contribution(
    df: pd.DataFrame,
    colors: ColorScheme,
    config: dict,
    baseline_config: str = "C0",
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """
    Section 5.2: Per-feature latency contribution (delta from baseline).

    Shows ΔTTFT and ΔTotal Time for each config relative to baseline.

    Args:
        df: Analysis DataFrame
        colors: ColorScheme
        config: Configuration dict
        baseline_config: Baseline config ID
        save_path: Optional path to save plot

    Returns:
        Matplotlib Figure
    """
    logger.info("Generating: Feature latency contribution")

    # Create subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=get_figsize("double", config))

    # Compute delta stats for TTFT
    ttft_delta = compute_delta_stats(
        df,
        baseline_config=baseline_config,
        value_col="ttft_ms",
        confidence=config["statistics"]["confidence_level"],
    )
    ttft_delta = ttft_delta[ttft_delta["config_id"] != baseline_config].sort_values("config_id")

    if not ttft_delta.empty:
        config_colors = get_config_colors(ttft_delta["config_id"].tolist(), colors)

        plot_bars_with_ci(
            ax1,
            x_labels=ttft_delta["config_id"].tolist(),
            means=ttft_delta["delta_mean"].values,
            ci_low=ttft_delta["delta_ci95_low"].values,
            ci_high=ttft_delta["delta_ci95_high"].values,
            colors=config_colors,
        )
        ax1.axhline(0, color="black", linestyle="--", linewidth=1, alpha=0.5)

    configure_axes(ax1, xlabel="Configuration", ylabel=f"ΔTTFT from {baseline_config} (ms)", title="TTFT Increase from Baseline")

    # Compute delta stats for Total Time
    total_delta = compute_delta_stats(
        df,
        baseline_config=baseline_config,
        value_col="total_time_ms",
        confidence=config["statistics"]["confidence_level"],
    )
    total_delta = total_delta[total_delta["config_id"] != baseline_config].sort_values("config_id")

    if not total_delta.empty:
        plot_bars_with_ci(
            ax2,
            x_labels=total_delta["config_id"].tolist(),
            means=total_delta["delta_mean"].values,
            ci_low=total_delta["delta_ci95_low"].values,
            ci_high=total_delta["delta_ci95_high"].values,
            colors=config_colors,
        )
        ax2.axhline(0, color="black", linestyle="--", linewidth=1, alpha=0.5)

    configure_axes(ax2, xlabel="Configuration", ylabel=f"ΔTotal Time from {baseline_config} (ms)", title="Total Time Increase from Baseline")

    plt.tight_layout()

    if save_path:
        save_plot(fig, save_path, dpi=config["plotting"]["dpi"])

    return fig


def plot_query_type_sensitivity(
    df: pd.DataFrame,
    colors: ColorScheme,
    config: dict,
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """
    Section 5.2: Query-type sensitivity (latency by query type per config).

    Args:
        df: Analysis DataFrame
        colors: ColorScheme
        config: Configuration dict
        save_path: Optional path to save plot

    Returns:
        Matplotlib Figure
    """
    logger.info("Generating: Query-type sensitivity")

    if "query_type" not in df.columns:
        logger.warning("No 'query_type' column found, skipping plot")
        fig, ax = plt.subplots(figsize=get_figsize("single", config))
        ax.text(0.5, 0.5, "No query type data available", ha="center", va="center")
        return fig

    # Get unique query types and configs
    query_types = sorted(df["query_type"].unique())
    configs = sorted(df["config_id"].unique())

    # Create grouped bar chart
    fig, ax = plt.subplots(figsize=get_figsize("double", config))

    # Aggregate by config and query type
    stats = aggregate_by_group(
        df,
        group_cols=["config_id", "query_type"],
        value_col="total_time_ms",
        confidence=config["statistics"]["confidence_level"],
    )

    # Prepare data for grouped bars
    x = np.arange(len(query_types))
    width = 0.8 / len(configs)
    config_colors = get_config_colors(configs, colors)

    for i, cfg in enumerate(configs):
        cfg_data = stats[stats["config_id"] == cfg]
        means = [
            cfg_data[cfg_data["query_type"] == qt]["mean"].values[0]
            if qt in cfg_data["query_type"].values
            else 0
            for qt in query_types
        ]

        offset = (i - (len(configs) - 1) / 2) * width
        ax.bar(x + offset, means, width * 0.9, label=cfg, color=config_colors[i], alpha=0.8)

    ax.set_xticks(x)
    ax.set_xticklabels(query_types)
    configure_axes(ax, xlabel="Query Type", ylabel="Total Time (ms)", title="Latency by Query Type and Configuration")
    ax.legend(title="Config", loc="upper left")

    if save_path:
        save_plot(fig, save_path, dpi=config["plotting"]["dpi"])

    return fig


def plot_latency_distribution(
    df: pd.DataFrame,
    colors: ColorScheme,
    config: dict,
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """
    Section 5.2: Latency distribution (box plot showing variance).

    Args:
        df: Analysis DataFrame
        colors: ColorScheme
        config: Configuration dict
        save_path: Optional path to save plot

    Returns:
        Matplotlib Figure
    """
    logger.info("Generating: Latency distribution")

    configs = sorted(df["config_id"].unique())

    # Create subplots for TTFT and Total Time
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=get_figsize("double", config))

    config_colors = get_config_colors(configs, colors)

    # TTFT distribution
    ttft_data = [df[df["config_id"] == cfg]["ttft_ms"].dropna().values for cfg in configs]
    plot_boxplot(ax1, data=ttft_data, labels=configs, colors=config_colors)
    configure_axes(ax1, xlabel="Configuration", ylabel="TTFT (ms)", title="TTFT Distribution")

    # Total time distribution
    total_data = [df[df["config_id"] == cfg]["total_time_ms"].dropna().values for cfg in configs]
    plot_boxplot(ax2, data=total_data, labels=configs, colors=config_colors)
    configure_axes(ax2, xlabel="Configuration", ylabel="Total Time (ms)", title="Total Time Distribution")

    plt.tight_layout()

    if save_path:
        save_plot(fig, save_path, dpi=config["plotting"]["dpi"])

    return fig


def generate_all_latency_plots(
    df: pd.DataFrame,
    colors: ColorScheme,
    config: dict,
    output_dir: Path,
    configs_to_plot: Optional[list[str]] = None,
) -> dict[str, Path]:
    """
    Generate all Section 5.2 latency plots.

    Args:
        df: Analysis DataFrame
        colors: ColorScheme
        config: Configuration dict
        output_dir: Output directory for plots
        configs_to_plot: Optional list of configs to include

    Returns:
        Dict mapping plot name to saved file path
    """
    logger.info("=" * 60)
    logger.info("GENERATING LATENCY PLOTS (Section 5.2)")
    logger.info("=" * 60)

    output_dir.mkdir(parents=True, exist_ok=True)

    plots = {}

    # 1. Latency by config
    plots["latency_by_config"] = output_dir / "latency_by_config.png"
    plot_latency_by_config(df, colors, config, configs_to_plot, plots["latency_by_config"])

    # 2. Feature latency contribution
    plots["feature_latency_contribution"] = output_dir / "feature_latency_contribution.png"
    plot_feature_latency_contribution(df, colors, config, save_path=plots["feature_latency_contribution"])

    # 3. Query-type sensitivity
    plots["query_type_sensitivity"] = output_dir / "query_type_sensitivity.png"
    plot_query_type_sensitivity(df, colors, config, plots["query_type_sensitivity"])

    # 4. Latency distribution
    plots["latency_distribution"] = output_dir / "latency_distribution.png"
    plot_latency_distribution(df, colors, config, plots["latency_distribution"])

    logger.info("=" * 60)
    logger.info(f"✓ Generated {len(plots)} latency plots in {output_dir}")
    logger.info("=" * 60)

    return plots
