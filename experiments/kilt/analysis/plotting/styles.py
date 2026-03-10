"""
Plotting Styles Module

Centralized style management:
- Color schemes (nodes, devices, configs, query types)
- Matplotlib configuration
- Consistent styling across all plots

Principle: Same color = same entity across ALL visualizations.
"""

import logging
from dataclasses import dataclass

import matplotlib.pyplot as plt
import seaborn as sns

logger = logging.getLogger(__name__)


@dataclass
class ColorScheme:
    """Type-safe color scheme container."""

    nodes: dict[str, str]  # Node colors (embedding, vllm, milvus)
    devices: dict[str, str]  # Device colors (cpu, gpu)
    configs: dict[str, str]  # Config colors (C0, C1, C2, C4, etc.)
    query_types: dict[str, str]  # Query type colors
    stages: dict[str, str]  # Pipeline stage colors

    def get_node_color(self, node: str, fallback: str = "#95a5a6") -> str:
        """Get color for a node, with fallback for unknown nodes."""
        return self.nodes.get(node, fallback)

    def get_device_color(self, device: str, fallback: str = "#95a5a6") -> str:
        """Get color for a device, with fallback for unknown devices."""
        return self.devices.get(device, fallback)

    def get_config_color(self, config: str, fallback: str = "#95a5a6") -> str:
        """Get color for a config, with fallback for unknown configs."""
        return self.configs.get(config, fallback)

    def get_query_type_color(self, query_type: str, fallback: str = "#95a5a6") -> str:
        """Get color for a query type, with fallback for unknown types."""
        return self.query_types.get(query_type, fallback)

    def get_stage_color(self, stage: str, fallback: str = "#95a5a6") -> str:
        """Get color for a pipeline stage, with fallback for unknown stages."""
        return self.stages.get(stage, fallback)


def load_color_scheme(config: dict) -> ColorScheme:
    """
    Load color scheme from config.

    Args:
        config: Configuration dict (must have 'colors' section)

    Returns:
        ColorScheme object with all color mappings
    """
    colors = config.get("colors", {})

    scheme = ColorScheme(
        nodes=colors.get("nodes", {}),
        devices=colors.get("devices", {}),
        configs=colors.get("configs", {}),
        query_types=colors.get("query_types", {}),
        stages=colors.get("stages", {}),
    )

    logger.debug(f"Loaded color scheme:")
    logger.debug(f"  Nodes: {scheme.nodes}")
    logger.debug(f"  Devices: {scheme.devices}")
    logger.debug(f"  Configs: {scheme.configs}")
    logger.debug(f"  Query types: {scheme.query_types}")

    return scheme


def setup_matplotlib(config: dict) -> None:
    """
    Configure matplotlib rcParams globally.

    Sets:
    - Figure DPI
    - Style (seaborn-v0_8-whitegrid, etc.)
    - Font sizes
    - Grid styling
    - Legend styling

    Args:
        config: Configuration dict (must have 'plotting' section)
    """
    plotting = config.get("plotting", {})

    # Set style
    style = plotting.get("style", "seaborn-v0_8-whitegrid")
    try:
        plt.style.use(style)
        logger.debug(f"Applied matplotlib style: {style}")
    except OSError:
        logger.warning(f"Style '{style}' not found, using default")
        plt.style.use("default")

    # Configure rcParams
    plt.rcParams["figure.dpi"] = plotting.get("dpi", 300)
    plt.rcParams["savefig.dpi"] = plotting.get("dpi", 300)
    plt.rcParams["savefig.bbox"] = "tight"
    plt.rcParams["savefig.format"] = plotting.get("figure_format", "png")

    # Font sizes
    plt.rcParams["font.size"] = 10
    plt.rcParams["axes.labelsize"] = 11
    plt.rcParams["axes.titlesize"] = 12
    plt.rcParams["xtick.labelsize"] = 9
    plt.rcParams["ytick.labelsize"] = 9
    plt.rcParams["legend.fontsize"] = 9

    # Grid styling
    grid_config = plotting.get("grid", {})
    plt.rcParams["grid.alpha"] = grid_config.get("alpha", 0.3)
    plt.rcParams["grid.linestyle"] = grid_config.get("linestyle", "-")

    # Legend styling
    legend_config = plotting.get("legend", {})
    plt.rcParams["legend.frameon"] = legend_config.get("frameon", True)
    plt.rcParams["legend.framealpha"] = legend_config.get("framealpha", 0.9)

    logger.info("✓ Matplotlib configuration applied")


def get_node_colors(nodes: list[str], scheme: ColorScheme) -> list[str]:
    """
    Get ordered list of node colors.

    Args:
        nodes: List of node names (ordered)
        scheme: ColorScheme object

    Returns:
        List of colors matching node order
    """
    return [scheme.get_node_color(node) for node in nodes]


def get_device_colors(devices: list[str], scheme: ColorScheme) -> list[str]:
    """
    Get ordered list of device colors.

    Args:
        devices: List of device names (ordered)
        scheme: ColorScheme object

    Returns:
        List of colors matching device order
    """
    return [scheme.get_device_color(device) for device in devices]


def get_config_colors(configs: list[str], scheme: ColorScheme) -> list[str]:
    """
    Get ordered list of config colors.

    Args:
        configs: List of config IDs (ordered)
        scheme: ColorScheme object

    Returns:
        List of colors matching config order
    """
    return [scheme.get_config_color(config) for config in configs]


def get_query_type_colors(query_types: list[str], scheme: ColorScheme) -> list[str]:
    """
    Get ordered list of query type colors.

    Args:
        query_types: List of query types (ordered)
        scheme: ColorScheme object

    Returns:
        List of colors matching query type order
    """
    return [scheme.get_query_type_color(qtype) for qtype in query_types]


def get_stage_colors(stages: list[str], scheme: ColorScheme) -> list[str]:
    """
    Get ordered list of pipeline stage colors.

    Args:
        stages: List of stage names (ordered)
        scheme: ColorScheme object

    Returns:
        List of colors matching stage order
    """
    return [scheme.get_stage_color(stage) for stage in stages]


def get_color_by_category(
    values: list[str], category: str, scheme: ColorScheme
) -> list[str]:
    """
    Generic function to get colors by category.

    Args:
        values: List of values (nodes, configs, etc.)
        category: Category type ('node', 'device', 'config', 'query_type')
        scheme: ColorScheme object

    Returns:
        List of colors matching values

    Raises:
        ValueError: If category is unknown
    """
    if category == "node":
        return get_node_colors(values, scheme)
    elif category == "device":
        return get_device_colors(values, scheme)
    elif category == "config":
        return get_config_colors(values, scheme)
    elif category == "query_type":
        return get_query_type_colors(values, scheme)
    elif category == "stage":
        return get_stage_colors(values, scheme)
    else:
        raise ValueError(f"Unknown category: {category}")
