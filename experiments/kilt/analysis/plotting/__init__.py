"""Plotting module: Visualization components and plots."""

from .energy_plots import generate_all_energy_plots
from .latency_plots import generate_all_latency_plots
from .styles import ColorScheme, load_color_scheme, setup_matplotlib

__all__ = [
    "ColorScheme",
    "load_color_scheme",
    "setup_matplotlib",
    "generate_all_energy_plots",
    "generate_all_latency_plots",
]
