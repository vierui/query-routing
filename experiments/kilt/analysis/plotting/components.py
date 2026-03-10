"""
Reusable Plotting Components

Building blocks for creating consistent plots:
- Bar charts with error bars
- Stacked bar charts
- Box plots
- Line plots with confidence bands
"""

import logging
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def plot_bars_with_ci(
    ax: plt.Axes,
    x_labels: list[str],
    means: np.ndarray,
    ci_low: np.ndarray,
    ci_high: np.ndarray,
    colors: list[str],
    **kwargs,
) -> None:
    """
    Plot bar chart with confidence interval error bars.

    Args:
        ax: Matplotlib axes
        x_labels: X-axis labels
        means: Mean values
        ci_low: CI lower bounds
        ci_high: CI upper bounds
        colors: Bar colors
        **kwargs: Additional arguments for ax.bar()
    """
    x_pos = np.arange(len(x_labels))

    # Plot bars
    bars = ax.bar(x_pos, means, color=colors, alpha=0.8, **kwargs)

    # Plot error bars
    errors = [means - ci_low, ci_high - means]
    ax.errorbar(
        x_pos,
        means,
        yerr=errors,
        fmt="none",
        color="black",
        capsize=4,
        linewidth=1.5,
        alpha=0.7,
    )

    ax.set_xticks(x_pos)
    ax.set_xticklabels(x_labels)


def plot_grouped_bars(
    ax: plt.Axes,
    data: pd.DataFrame,
    x_col: str,
    y_col: str,
    group_col: str,
    colors: dict[str, str],
    width: float = 0.35,
    **kwargs,
) -> None:
    """
    Plot grouped bar chart.

    Args:
        ax: Matplotlib axes
        data: DataFrame with data
        x_col: Column for x-axis grouping
        y_col: Column for y values
        group_col: Column for group colors
        colors: Dict mapping group values to colors
        width: Bar width
        **kwargs: Additional arguments for ax.bar()
    """
    x_values = data[x_col].unique()
    groups = data[group_col].unique()

    x_pos = np.arange(len(x_values))
    offset_step = width / len(groups)

    for i, group in enumerate(groups):
        group_data = data[data[group_col] == group]
        y_values = [
            group_data[group_data[x_col] == x][y_col].values[0] if x in group_data[x_col].values else 0
            for x in x_values
        ]

        offset = (i - (len(groups) - 1) / 2) * offset_step
        ax.bar(
            x_pos + offset,
            y_values,
            width=offset_step * 0.9,
            label=group,
            color=colors.get(group, "#95a5a6"),
            alpha=0.8,
            **kwargs,
        )

    ax.set_xticks(x_pos)
    ax.set_xticklabels(x_values)


def plot_stacked_bars(
    ax: plt.Axes,
    data: pd.DataFrame,
    x_col: str,
    stack_cols: list[str],
    colors: list[str],
    labels: Optional[list[str]] = None,
    **kwargs,
) -> None:
    """
    Plot stacked bar chart.

    Args:
        ax: Matplotlib axes
        data: DataFrame with data
        x_col: Column for x-axis
        stack_cols: Columns to stack
        colors: Colors for each stack layer
        labels: Optional labels for legend
        **kwargs: Additional arguments for ax.bar()
    """
    x_values = data[x_col]
    x_pos = np.arange(len(x_values))

    if labels is None:
        labels = stack_cols

    bottom = np.zeros(len(x_values))

    for i, col in enumerate(stack_cols):
        values = data[col].values
        ax.bar(
            x_pos,
            values,
            bottom=bottom,
            label=labels[i],
            color=colors[i],
            alpha=0.85,
            **kwargs,
        )
        bottom += values

    ax.set_xticks(x_pos)
    ax.set_xticklabels(x_values)


def plot_boxplot(
    ax: plt.Axes,
    data: list[np.ndarray],
    labels: list[str],
    colors: list[str],
    **kwargs,
) -> None:
    """
    Plot box plot with consistent styling.

    Args:
        ax: Matplotlib axes
        data: List of arrays (one per box)
        labels: Labels for boxes
        colors: Colors for boxes
        **kwargs: Additional arguments for ax.boxplot()
    """
    bp = ax.boxplot(data, labels=labels, patch_artist=True, **kwargs)

    # Color the boxes
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)
