"""
Energy Plots Module - Section 5.1

Generates all plots for thesis validation chapter section 5.1:
1. Total energy by config
2. Node energy decomposition
3. Feature attribution (delta from baseline)
4. Energy distribution by query type
5. Energy normalization (J/token)
6. CPU vs GPU breakdown
"""

import logging
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..statistics.descriptive import aggregate_by_group, compute_delta_stats
from .components import plot_bars_with_ci, plot_boxplot, plot_stacked_bars
from .styles import ColorScheme, get_config_colors, get_node_colors, get_stage_colors
from .utils import configure_axes, get_figsize, save_plot

logger = logging.getLogger(__name__)


def plot_total_energy_by_config(
    df: pd.DataFrame,
    colors: ColorScheme,
    config: dict,
    configs_to_plot: Optional[list[str]] = None,
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """
    Section 5.1: Total energy per request by config (bar chart with mean ± 95% CI).

    Args:
        df: Analysis DataFrame
        colors: ColorScheme
        config: Configuration dict
        configs_to_plot: Optional list of configs to include (default: all)
        save_path: Optional path to save plot

    Returns:
        Matplotlib Figure
    """
    logger.info("Generating: Total energy by config")

    # Filter configs if specified
    if configs_to_plot:
        df = df[df["config_id"].isin(configs_to_plot)]

    # Aggregate by config
    stats = aggregate_by_group(
        df,
        group_cols=["config_id"],
        value_col="total_energy_J",
        confidence=config["statistics"]["confidence_level"],
    )

    # Sort by config_id
    stats = stats.sort_values("config_id")

    # Create plot
    fig, ax = plt.subplots(figsize=get_figsize("single", config))

    # Get colors
    config_colors = get_config_colors(stats["config_id"].tolist(), colors)

    # Plot bars with CI
    plot_bars_with_ci(
        ax,
        x_labels=stats["config_id"].tolist(),
        means=stats["mean"].values,
        ci_low=stats["ci95_low"].values,
        ci_high=stats["ci95_high"].values,
        colors=config_colors,
    )

    configure_axes(ax, xlabel="Configuration", ylabel="Total Energy (J)", title="Total Energy per Request by Configuration")

    if save_path:
        save_plot(fig, save_path, dpi=config["plotting"]["dpi"])

    return fig


def plot_node_energy_decomposition(
    df: pd.DataFrame,
    colors: ColorScheme,
    config: dict,
    configs_to_plot: Optional[list[str]] = None,
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """
    Section 5.1: Node-level energy breakdown (stacked bar: CPU+GPU per node).

    Args:
        df: Analysis DataFrame
        colors: ColorScheme
        config: Configuration dict
        configs_to_plot: Optional list of configs to include
        save_path: Optional path to save plot

    Returns:
        Matplotlib Figure
    """
    logger.info("Generating: Node energy decomposition")

    # Filter configs
    if configs_to_plot:
        df = df[df["config_id"].isin(configs_to_plot)]

    nodes = config["hardware"]["nodes"]

    # Get node total columns
    node_cols = [f"{node}_total_J" for node in nodes if f"{node}_total_J" in df.columns]

    # Aggregate by config
    agg_df = df.groupby("config_id")[node_cols].mean().reset_index()
    agg_df = agg_df.sort_values("config_id")

    # Create plot
    fig, ax = plt.subplots(figsize=get_figsize("single", config))

    # Get node colors
    node_colors = get_node_colors(nodes, colors)

    # Plot stacked bars
    plot_stacked_bars(
        ax,
        data=agg_df,
        x_col="config_id",
        stack_cols=node_cols,
        colors=node_colors,
        labels=[col.replace("_total_J", "").upper() for col in node_cols],
    )

    configure_axes(ax, xlabel="Configuration", ylabel="Energy (J)", title="Node-Level Energy Decomposition")
    ax.legend(title="Node", loc="upper left")

    if save_path:
        save_plot(fig, save_path, dpi=config["plotting"]["dpi"])

    return fig


def plot_stage_energy_decomposition(
    df: pd.DataFrame,
    colors: ColorScheme,
    config: dict,
    configs_to_plot: Optional[list[str]] = None,
    save_path: Optional[Path] = None,
) -> Optional[plt.Figure]:
    """
    Section 5.1: Stage-level energy breakdown (stacked bar by pipeline stage).

    Uses node totals as ground truth and distributes each node's energy
    across its stages by the ratio from time-interval attribution.

    Args:
        df: Analysis DataFrame (must have stage_energy_*_J columns)
        colors: ColorScheme
        config: Configuration dict
        configs_to_plot: Optional list of configs to include
        save_path: Optional path to save plot

    Returns:
        Matplotlib Figure, or None if stage energy columns are missing
    """
    logger.info("Generating: Stage energy decomposition")

    stage_cols = [
        "stage_energy_embedding_J",
        "stage_energy_prompt_augmenting_J",
        "stage_energy_retrieval_db_J",
        "stage_energy_rerank_J",
        "stage_energy_generation_J",
    ]

    # Check if stage energy columns exist
    missing = [c for c in stage_cols if c not in df.columns]
    if missing:
        logger.warning(f"Stage energy columns missing: {missing}. Skipping plot.")
        return None

    # Filter configs
    if configs_to_plot:
        df = df[df["config_id"].isin(configs_to_plot)]

    df = df.copy()

    # Redistribute node totals across stages by ratio
    # Node totals (MAX-MIN) are ground truth; stage values give proportions
    stage_node_map = config.get("stage_node_map", {
        "embedding": "embedding", "prompt_augmenting": "vllm",
        "retrieval_db": "milvus", "rerank": "embedding", "generation": "vllm",
    })

    # Build node → [stage_col] mapping
    from collections import defaultdict
    node_stages = defaultdict(list)
    for stage, node in stage_node_map.items():
        col = f"stage_energy_{stage}_J"
        if col in stage_cols:
            node_stages[node].append(col)

    # Per-session: ratio within each node → scale to node total
    for node, s_cols in node_stages.items():
        node_col = f"{node}_total_J"
        if node_col not in df.columns:
            continue
        raw_sum = df[s_cols].sum(axis=1).replace(0, 1)  # avoid div-by-zero
        for col in s_cols:
            df[col] = (df[col] / raw_sum) * df[node_col]

    # Aggregate by config
    agg_df = df.groupby("config_id")[stage_cols].mean().reset_index()
    agg_df = agg_df.sort_values("config_id")

    # Create plot
    fig, ax = plt.subplots(figsize=get_figsize("single", config))

    # Stage order and labels
    stage_names = ["embedding", "prompt_augmenting", "retrieval_db", "rerank", "generation"]
    stage_colors = get_stage_colors(stage_names, colors)
    stage_labels = ["Embedding", "HyDE", "Retrieval", "Rerank", "Generation"]

    # Plot stacked bars
    plot_stacked_bars(
        ax,
        data=agg_df,
        x_col="config_id",
        stack_cols=stage_cols,
        colors=stage_colors,
        labels=stage_labels,
    )

    configure_axes(
        ax,
        xlabel="Configuration",
        ylabel="Energy (J)",
        title="Stage-Level Energy Decomposition",
    )
    ax.legend(title="Stage", loc="upper left")

    if save_path:
        save_plot(fig, save_path, dpi=config["plotting"]["dpi"])

    return fig


def plot_feature_attribution(
    df: pd.DataFrame,
    colors: ColorScheme,
    config: dict,
    baseline_config: str = "C0",
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """
    Section 5.1: Feature-level attribution (delta from baseline).

    Shows ΔE = E(Ci) - E(C0) for each config.

    Args:
        df: Analysis DataFrame
        colors: ColorScheme
        config: Configuration dict
        baseline_config: Baseline config ID (default: C0)
        save_path: Optional path to save plot

    Returns:
        Matplotlib Figure
    """
    logger.info("Generating: Feature attribution (delta from baseline)")

    # Compute delta stats
    delta_stats = compute_delta_stats(
        df,
        baseline_config=baseline_config,
        value_col="total_energy_J",
        confidence=config["statistics"]["confidence_level"],
    )

    # Remove baseline from plot (delta = 0)
    delta_stats = delta_stats[delta_stats["config_id"] != baseline_config]

    if delta_stats.empty:
        logger.warning(f"No configs to compare against baseline '{baseline_config}'")
        fig, ax = plt.subplots(figsize=get_figsize("single", config))
        ax.text(0.5, 0.5, "No data available", ha="center", va="center")
        return fig

    # Sort by config_id
    delta_stats = delta_stats.sort_values("config_id")

    # Create plot
    fig, ax = plt.subplots(figsize=get_figsize("single", config))

    # Get colors
    config_colors = get_config_colors(delta_stats["config_id"].tolist(), colors)

    # Plot bars with CI
    plot_bars_with_ci(
        ax,
        x_labels=delta_stats["config_id"].tolist(),
        means=delta_stats["delta_mean"].values,
        ci_low=delta_stats["delta_ci95_low"].values,
        ci_high=delta_stats["delta_ci95_high"].values,
        colors=config_colors,
    )

    # Add baseline reference line
    ax.axhline(0, color="black", linestyle="--", linewidth=1, alpha=0.5)

    configure_axes(
        ax,
        xlabel="Configuration",
        ylabel=f"ΔE from {baseline_config} (J)",
        title=f"Energy Increase from Baseline ({baseline_config})",
    )

    if save_path:
        save_plot(fig, save_path, dpi=config["plotting"]["dpi"])

    return fig


def plot_energy_by_query_type(
    df: pd.DataFrame,
    colors: ColorScheme,
    config: dict,
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """
    Section 5.1: Energy distribution by query type (box plot).

    Args:
        df: Analysis DataFrame (must have 'query_type' column)
        colors: ColorScheme
        config: Configuration dict
        save_path: Optional path to save plot

    Returns:
        Matplotlib Figure
    """
    logger.info("Generating: Energy by query type")

    if "query_type" not in df.columns:
        logger.warning("No 'query_type' column found, skipping plot")
        fig, ax = plt.subplots(figsize=get_figsize("single", config))
        ax.text(0.5, 0.5, "No query type data available", ha="center", va="center")
        return fig

    # Get unique query types
    query_types = sorted(df["query_type"].unique())

    # Prepare data for box plot
    data = [df[df["query_type"] == qt]["total_energy_J"].dropna().values for qt in query_types]

    # Get colors
    from .styles import get_query_type_colors
    query_colors = get_query_type_colors(query_types, colors)

    # Create plot
    fig, ax = plt.subplots(figsize=get_figsize("single", config))

    plot_boxplot(ax, data=data, labels=query_types, colors=query_colors, showfliers=False)

    # Set y-axis upper limit based on 95th percentile to avoid outlier distortion
    all_values = df["total_energy_J"].dropna()
    y_upper = np.percentile(all_values, 95) * 1.2
    ax.set_ylim(bottom=0, top=y_upper)

    configure_axes(ax, xlabel="Query Type", ylabel="Total Energy (J)", title="Energy Distribution by Query Type")

    if save_path:
        save_plot(fig, save_path, dpi=config["plotting"]["dpi"])

    return fig


def plot_energy_normalization(
    df: pd.DataFrame,
    colors: ColorScheme,
    config: dict,
    configs_to_plot: Optional[list[str]] = None,
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """
    Section 5.1: Energy normalization (J/token comparison).

    Args:
        df: Analysis DataFrame
        colors: ColorScheme
        config: Configuration dict
        configs_to_plot: Optional list of configs to include
        save_path: Optional path to save plot

    Returns:
        Matplotlib Figure
    """
    logger.info("Generating: Energy normalization (J/token)")

    # Filter configs
    if configs_to_plot:
        df = df[df["config_id"].isin(configs_to_plot)]

    # Aggregate by config
    stats = aggregate_by_group(
        df,
        group_cols=["config_id"],
        value_col="energy_per_token_J",
        confidence=config["statistics"]["confidence_level"],
    )

    # Sort by config_id
    stats = stats.sort_values("config_id")

    # Create plot
    fig, ax = plt.subplots(figsize=get_figsize("single", config))

    # Get colors
    config_colors = get_config_colors(stats["config_id"].tolist(), colors)

    # Plot bars with CI
    plot_bars_with_ci(
        ax,
        x_labels=stats["config_id"].tolist(),
        means=stats["mean"].values,
        ci_low=stats["ci95_low"].values,
        ci_high=stats["ci95_high"].values,
        colors=config_colors,
    )

    configure_axes(ax, xlabel="Configuration", ylabel="Energy per Token (J/token)", title="Energy Efficiency (Normalized by Tokens)")

    if save_path:
        save_plot(fig, save_path, dpi=config["plotting"]["dpi"])

    return fig


def plot_cpu_gpu_breakdown(
    df: pd.DataFrame,
    colors: ColorScheme,
    config: dict,
    configs_to_plot: Optional[list[str]] = None,
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """
    Section 5.1: CPU vs GPU energy breakdown (stacked bar).

    Args:
        df: Analysis DataFrame
        colors: ColorScheme
        config: Configuration dict
        configs_to_plot: Optional list of configs to include
        save_path: Optional path to save plot

    Returns:
        Matplotlib Figure
    """
    logger.info("Generating: CPU vs GPU breakdown")

    # Filter configs
    if configs_to_plot:
        df = df[df["config_id"].isin(configs_to_plot)]

    # Aggregate by config
    agg_df = df.groupby("config_id")[["cpu_total_J", "gpu_total_J"]].mean().reset_index()
    agg_df = agg_df.sort_values("config_id")

    # Create plot
    fig, ax = plt.subplots(figsize=get_figsize("single", config))

    # Get device colors
    from .styles import get_device_colors
    device_colors = get_device_colors(["cpu", "gpu"], colors)

    # Plot stacked bars
    plot_stacked_bars(
        ax,
        data=agg_df,
        x_col="config_id",
        stack_cols=["cpu_total_J", "gpu_total_J"],
        colors=device_colors,
        labels=["CPU", "GPU"],
    )

    configure_axes(ax, xlabel="Configuration", ylabel="Energy (J)", title="CPU vs GPU Energy Breakdown")
    ax.legend(title="Device", loc="upper left")

    if save_path:
        save_plot(fig, save_path, dpi=config["plotting"]["dpi"])

    return fig


def plot_energy_per_token_vs_latency(
    df: pd.DataFrame,
    colors: ColorScheme,
    config: dict,
    configs_to_plot: Optional[list[str]] = None,
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """
    Scatter plot: energy per token (J/token) vs latency (ms) per configuration.

    Each point is one session. Color = config_id, marker = query_type.

    Args:
        df: Analysis DataFrame (must have energy_per_token_J, total_time_ms, config_id, query_type)
        colors: ColorScheme
        config: Configuration dict
        configs_to_plot: Optional list of configs to include
        save_path: Optional path to save plot

    Returns:
        Matplotlib Figure
    """
    logger.info("Generating: Energy per token vs latency scatter")

    if configs_to_plot:
        df = df[df["config_id"].isin(configs_to_plot)]

    fig, ax = plt.subplots(figsize=get_figsize("single", config))

    # Marker mapping per query type
    query_type_markers = {"nq": "o", "hotpotqa": "s", "fever": "D"}
    default_marker = "^"

    query_types = sorted(df["query_type"].unique()) if "query_type" in df.columns else ["all"]
    config_ids = sorted(df["config_id"].unique())

    # Plot each (config, query_type) group
    for cid in config_ids:
        color = colors.get_config_color(cid)
        for qt in query_types:
            if "query_type" in df.columns:
                mask = (df["config_id"] == cid) & (df["query_type"] == qt)
            else:
                mask = df["config_id"] == cid
            subset = df[mask]
            if subset.empty:
                continue
            marker = query_type_markers.get(qt, default_marker)
            ax.scatter(
                subset["total_time_ms"],
                subset["energy_per_token_J"],
                c=color,
                marker=marker,
                s=40,
                alpha=0.6,
                edgecolors="white",
                linewidths=0.3,
            )

    # Build legends: one for configs (color), one for query types (marker)
    from matplotlib.lines import Line2D

    config_handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=colors.get_config_color(cid),
               markersize=8, label=cid)
        for cid in config_ids
    ]
    query_handles = [
        Line2D([0], [0], marker=query_type_markers.get(qt, default_marker), color="w",
               markerfacecolor="gray", markersize=8, label=qt)
        for qt in query_types
    ]

    leg1 = ax.legend(handles=config_handles, title="Config", loc="upper left",
                     fontsize=8, title_fontsize=9)
    ax.add_artist(leg1)
    ax.legend(handles=query_handles, title="Query type", loc="upper right",
              fontsize=8, title_fontsize=9)

    # Clip axes to avoid outlier distortion
    ax.set_xlim(0, 18000)
    ax.set_ylim(0, 5)

    configure_axes(
        ax,
        xlabel="Latency (ms)",
        ylabel="Energy per Token (J/token)",
        title="Energy Efficiency vs Latency",
    )

    if save_path:
        save_plot(fig, save_path, dpi=config["plotting"]["dpi"])

    return fig


def generate_all_energy_plots(
    df: pd.DataFrame,
    colors: ColorScheme,
    config: dict,
    output_dir: Path,
    configs_to_plot: Optional[list[str]] = None,
) -> dict[str, Path]:
    """
    Generate all Section 5.1 energy plots.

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
    logger.info("GENERATING ENERGY PLOTS (Section 5.1)")
    logger.info("=" * 60)

    output_dir.mkdir(parents=True, exist_ok=True)

    plots = {}

    # 1. Total energy by config
    plots["total_energy_by_config"] = output_dir / "total_energy_by_config.png"
    plot_total_energy_by_config(df, colors, config, configs_to_plot, plots["total_energy_by_config"])

    # 2. Node energy decomposition
    plots["node_energy_decomposition"] = output_dir / "node_energy_decomposition.png"
    plot_node_energy_decomposition(df, colors, config, configs_to_plot, plots["node_energy_decomposition"])

    # 3. Feature attribution
    plots["feature_attribution"] = output_dir / "feature_attribution.png"
    plot_feature_attribution(df, colors, config, save_path=plots["feature_attribution"])

    # 4. Energy by query type
    plots["energy_by_query_type"] = output_dir / "energy_by_query_type.png"
    plot_energy_by_query_type(df, colors, config, plots["energy_by_query_type"])

    # 5. Energy normalization
    plots["energy_normalization"] = output_dir / "energy_normalization.png"
    plot_energy_normalization(df, colors, config, configs_to_plot, plots["energy_normalization"])

    # 6. CPU vs GPU breakdown
    plots["cpu_gpu_breakdown"] = output_dir / "cpu_gpu_breakdown.png"
    plot_cpu_gpu_breakdown(df, colors, config, configs_to_plot, plots["cpu_gpu_breakdown"])

    # 7. Energy per token vs latency scatter
    plots["energy_per_token_vs_latency"] = output_dir / "energy_per_token_vs_latency.png"
    plot_energy_per_token_vs_latency(df, colors, config, configs_to_plot, plots["energy_per_token_vs_latency"])

    # 8. Stage energy decomposition (optional - requires stages data)
    stage_cols = [c for c in df.columns if c.startswith("stage_energy_")]
    if stage_cols:
        plots["stage_energy_decomposition"] = output_dir / "stage_energy_decomposition.png"
        plot_stage_energy_decomposition(
            df, colors, config, configs_to_plot, plots["stage_energy_decomposition"]
        )

    logger.info("=" * 60)
    logger.info(f"✓ Generated {len(plots)} energy plots in {output_dir}")
    logger.info("=" * 60)

    return plots
