"""
Plotting Utilities Module

Helper functions for plot management:
- Saving plots with descriptive names
- Creating output directories
- Plot layout management
"""

import logging
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt

logger = logging.getLogger(__name__)


def save_plot(
    fig: plt.Figure,
    filepath: Path,
    dpi: Optional[int] = None,
    close: bool = True,
) -> Path:
    """
    Save plot to file with proper DPI and cleanup.

    Args:
        fig: Matplotlib figure to save
        filepath: Output file path
        dpi: DPI override (uses rcParams if None)
        close: Whether to close figure after saving

    Returns:
        Path to saved file

    Side effects:
        Creates parent directories if they don't exist
    """
    # Ensure parent directory exists
    filepath.parent.mkdir(parents=True, exist_ok=True)

    # Save figure
    save_kwargs = {"bbox_inches": "tight"}
    if dpi is not None:
        save_kwargs["dpi"] = dpi

    fig.savefig(filepath, **save_kwargs)
    logger.info(f"✓ Saved: {filepath.name}")

    # Close figure to free memory
    if close:
        plt.close(fig)

    return filepath


def create_output_dirs(output_dir: Path, subdirs: Optional[list[str]] = None) -> dict[str, Path]:
    """
    Create output directory structure.

    Default subdirs: plots/energy, plots/latency, data, logs

    Args:
        output_dir: Base output directory
        subdirs: Optional list of subdirectory names

    Returns:
        Dict mapping subdir name to Path

    Side effects:
        Creates directories on disk
    """
    if subdirs is None:
        subdirs = ["plots/energy", "plots/latency", "data", "logs"]

    dirs = {}
    for subdir in subdirs:
        path = output_dir / subdir
        path.mkdir(parents=True, exist_ok=True)
        dirs[subdir] = path
        logger.debug(f"Created directory: {path}")

    return dirs


def get_figsize(size_key: str, config: dict) -> tuple[float, float]:
    """
    Get figure size from config.

    Args:
        size_key: Size key ('single', 'double', 'triple', 'grid_2x2')
        config: Configuration dict

    Returns:
        Tuple of (width, height) in inches
    """
    figsizes = config.get("plotting", {}).get("figsize", {})
    default_sizes = {
        "single": (8, 6),
        "double": (14, 6),
        "triple": (18, 5),
        "grid_2x2": (12, 10),
    }

    size = figsizes.get(size_key, default_sizes.get(size_key, (8, 6)))
    return tuple(size)


def configure_axes(
    ax: plt.Axes,
    xlabel: str,
    ylabel: str,
    title: Optional[str] = None,
    grid: bool = True,
    grid_axis: str = "y",
) -> None:
    """
    Configure axes with consistent styling.

    Args:
        ax: Matplotlib axes
        xlabel: X-axis label
        ylabel: Y-axis label
        title: Optional title
        grid: Whether to show grid
        grid_axis: Grid axis ('x', 'y', 'both')
    """
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)

    if title:
        ax.set_title(title, fontweight="bold")

    if grid:
        ax.grid(axis=grid_axis, alpha=0.3)
