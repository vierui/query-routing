"""
Main Analysis CLI Script

Orchestrates the entire RAG metrics analysis pipeline:
1. Load configuration
2. Setup logging
3. Load raw data
4. Validate data
5. Process data
6. Generate plots
7. Export summary statistics
"""

import argparse
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import yaml

# Import analysis modules
from .data.loaders import load_all_data
from .data.processors import process_data
from .data.validators import validate_all
from .plotting.energy_plots import generate_all_energy_plots
from .plotting.latency_plots import generate_all_latency_plots
from .plotting.styles import load_color_scheme, setup_matplotlib
from .plotting.utils import create_output_dirs
from .statistics.descriptive import generate_summary_table

logger = logging.getLogger(__name__)


def setup_logging(config: dict, output_dir: Path) -> None:
    """
    Configure logging to file and console.

    Args:
        config: Configuration dict
        output_dir: Output directory for logs
    """
    log_config = config.get("logging", {})
    level = getattr(logging, log_config.get("level", "INFO"))
    log_format = log_config.get("format", "%(asctime)s - %(name)s - %(levelname)s - %(message)s")

    # Create logs directory
    logs_dir = output_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    # Setup handlers
    handlers = [logging.StreamHandler(sys.stdout)]

    if log_config.get("log_to_file", True):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file = logs_dir / f"run_{timestamp}.log"
        handlers.append(logging.FileHandler(log_file))

    # Configure root logger
    logging.basicConfig(level=level, format=log_format, handlers=handlers, force=True)

    logger.info("=" * 60)
    logger.info("RAG METRICS ANALYSIS")
    logger.info("=" * 60)
    logger.info(f"Timestamp: {datetime.now().isoformat()}")
    logger.info(f"Log level: {logging.getLevelName(level)}")
    if log_config.get("log_to_file"):
        logger.info(f"Log file: {log_file}")


def load_config(config_path: Optional[Path] = None) -> dict:
    """
    Load configuration from YAML file.

    Args:
        config_path: Path to config.yaml (default: analysis/config.yaml)

    Returns:
        Configuration dict
    """
    if config_path is None:
        # Default to config.yaml in same directory as this script
        script_dir = Path(__file__).parent
        config_path = script_dir / "config.yaml"

    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    logger.info(f"Loading config from: {config_path}")

    with config_path.open("r") as f:
        config = yaml.safe_load(f)

    return config


def archive_config(config: dict, output_dir: Path) -> None:
    """
    Archive config.yaml to output directory for reproducibility.

    Args:
        config: Configuration dict
        output_dir: Output directory
    """
    if not config.get("reproducibility", {}).get("archive_config", True):
        return

    archive_path = output_dir / "config.yaml"
    with archive_path.open("w") as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)

    logger.info(f"✓ Archived config to: {archive_path}")


def setup_reproducibility(config: dict) -> None:
    """
    Configure reproducibility settings.

    Args:
        config: Configuration dict
    """
    seed = config.get("reproducibility", {}).get("random_seed", 42)
    np.random.seed(seed)

    logger.info(f"Random seed: {seed}")
    logger.info(f"NumPy version: {np.__version__}")

    try:
        import pandas as pd
        logger.info(f"Pandas version: {pd.__version__}")
    except ImportError:
        pass

    try:
        import matplotlib
        logger.info(f"Matplotlib version: {matplotlib.__version__}")
    except ImportError:
        pass


def export_summary_statistics(df, output_dir: Path) -> None:
    """
    Export summary statistics to CSV.

    Args:
        df: Analysis DataFrame
        output_dir: Output directory
    """
    logger.info("Exporting summary statistics...")

    data_dir = output_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    # Export full analysis DataFrame
    analysis_csv = data_dir / "analysis_df.csv"
    df.to_csv(analysis_csv, index=False)
    logger.info(f"✓ Exported analysis DataFrame: {analysis_csv}")

    # Export summary statistics for key metrics
    value_cols = [
        "total_energy_J",
        "energy_per_token_J",
        "ttft_ms",
        "total_time_ms",
        "throughput_tokens_per_sec",
    ]
    value_cols = [col for col in value_cols if col in df.columns]

    if value_cols:
        summary = generate_summary_table(df, value_cols)
        summary_csv = data_dir / "summary_statistics.csv"
        summary.to_csv(summary_csv)
        logger.info(f"✓ Exported summary statistics: {summary_csv}")


def main(args: argparse.Namespace) -> None:
    """
    Main analysis pipeline.

    Args:
        args: Command-line arguments
    """
    # Load configuration
    config = load_config(args.config)

    # Override config with CLI arguments
    if args.results_dir:
        config["data"]["results_dir"] = str(Path(args.results_dir).resolve())
    if args.output_dir:
        config["data"]["output_dir"] = str(args.output_dir)
    if args.seed:
        config["reproducibility"]["random_seed"] = args.seed

    # Resolve output directory
    output_dir = Path(config["data"]["output_dir"])
    if not output_dir.is_absolute():
        script_dir = Path(__file__).parent
        output_dir = (script_dir / output_dir).resolve()

    # Setup logging
    setup_logging(config, output_dir)

    # Setup reproducibility
    setup_reproducibility(config)

    # Setup matplotlib
    setup_matplotlib(config)

    # Archive config
    archive_config(config, output_dir)

    # Create output directories
    output_dirs = create_output_dirs(output_dir)
    logger.info(f"Output directory: {output_dir}")

    try:
        # Load raw data
        logger.info("STEP 1: Loading raw data...")
        raw_data = load_all_data(config)

        # Validate raw data
        if not args.no_validation:
            logger.info("STEP 2: Validating raw data...")
            # We'll validate after processing since we need config_id assigned

        # Process data
        logger.info("STEP 2: Processing data...")
        processed_data = process_data(raw_data, config)

        # Validate processed data
        if not args.no_validation:
            logger.info("STEP 3: Validating processed data...")
            validation = validate_all(raw_data, processed_data, config)

            if not validation.is_valid:
                logger.error("Validation failed with errors. Aborting.")
                sys.exit(1)

        # Load color scheme
        colors = load_color_scheme(config)

        # Generate plots
        df = processed_data.analysis_df

        # Filter configs if specified
        if args.configs:
            logger.info(f"Filtering to configs: {args.configs}")
            df = df[df["config_id"].isin(args.configs)]

        plot_types = set(args.plots)

        if "energy" in plot_types or "all" in plot_types:
            logger.info("STEP 4: Generating energy plots...")
            generate_all_energy_plots(
                df,
                colors,
                config,
                output_dirs["plots/energy"],
                configs_to_plot=args.configs,
            )

        if "latency" in plot_types or "all" in plot_types:
            logger.info("STEP 5: Generating latency plots...")
            generate_all_latency_plots(
                df,
                colors,
                config,
                output_dirs["plots/latency"],
                configs_to_plot=args.configs,
            )

        # Export summary statistics
        logger.info("STEP 6: Exporting summary statistics...")
        export_summary_statistics(processed_data.analysis_df, output_dir)

        logger.info("=" * 60)
        logger.info("✅ ANALYSIS COMPLETE")
        logger.info("=" * 60)
        logger.info(f"Results saved to: {output_dir}")

    except Exception as e:
        logger.exception("Analysis failed with error:")
        sys.exit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="RAG Metrics Analysis - Generate plots and statistics for thesis validation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run with default config
  python run_analysis.py

  # Custom results directory
  python run_analysis.py --results-dir ../results-xmas

  # Specific configs only (e.g., C0 vs C4 comparison)
  python run_analysis.py --configs C0 C4

  # Energy plots only
  python run_analysis.py --plots energy

  # Custom config file
  python run_analysis.py --config my_config.yaml
        """,
    )

    parser.add_argument(
        "--config",
        type=Path,
        help="Path to config.yaml (default: analysis/config.yaml)",
    )

    parser.add_argument(
        "--results-dir",
        type=Path,
        help="Override results directory from config",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Override output directory from config",
    )

    parser.add_argument(
        "--configs",
        nargs="+",
        help="Configs to analyze (default: all). Example: --configs C0 C4",
    )

    parser.add_argument(
        "--plots",
        nargs="+",
        choices=["energy", "latency", "all"],
        default=["all"],
        help="Which plots to generate (default: all)",
    )

    parser.add_argument(
        "--no-validation",
        action="store_true",
        help="Skip validation steps",
    )

    parser.add_argument(
        "--seed",
        type=int,
        help="Override random seed for reproducibility",
    )

    args = parser.parse_args()
    main(args)
