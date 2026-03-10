# RAG Metrics Analysis

Clean, modular analysis system for CITI KMS RAG pipeline metrics. Generates publication-quality plots for thesis validation chapters.

## Features

- ✅ **Configuration-driven**: All paths, colors, and settings in `config.yaml`
- ✅ **Consistent styling**: Same color = same entity across all plots
- ✅ **Robust statistics**: Mean ± 95% CI using t-distribution for small samples
- ✅ **Comprehensive validation**: Data alignment, monotonicity, completeness checks
- ✅ **Modular architecture**: Clear separation of data, statistics, and plotting
- ✅ **Reproducible**: Config archiving, random seeds, version logging

## Directory Structure

```
analysis/
├── config.yaml              # Central configuration
├── run_analysis.py          # Main CLI script
├── data/                    # Data loading & processing
│   ├── loaders.py
│   ├── processors.py
│   └── validators.py
├── statistics/              # Statistical computations
│   └── descriptive.py
├── plotting/                # Visualization
│   ├── styles.py
│   ├── components.py
│   ├── utils.py
│   ├── energy_plots.py      # Section 5.1
│   └── latency_plots.py     # Section 5.2
└── README.md
```

## Installation

1. Install dependencies:
```bash
cd /Users/rvieira/Documents/Master/thesis/src/lkc-llm
uv sync --extra analysis
```

This installs: pandas, matplotlib, seaborn, pyyaml, scipy

## Quick Start

```bash
# Navigate to analysis directory
cd src/lkc-llm/scripts/experiments/analysis

# Run with default config
python run_analysis.py

# Check outputs
ls ../outputs/analysis/plots/energy/     # Section 5.1 plots
ls ../outputs/analysis/plots/latency/    # Section 5.2 plots
ls ../outputs/analysis/data/             # CSV exports
```

## Usage

### Basic Usage

```bash
# Run full analysis
python run_analysis.py

# Specific configs only (e.g., C0 vs C4 comparison)
python run_analysis.py --configs C0 C4

# Energy plots only
python run_analysis.py --plots energy

# Latency plots only
python run_analysis.py --plots latency
```

### Advanced Usage

```bash
# Custom results directory
python run_analysis.py --results-dir ../results-experiment-2

# Custom output directory
python run_analysis.py --output-dir ../results/analysis-final

# Custom config file
python run_analysis.py --config custom_config.yaml

# Skip validation (faster, not recommended)
python run_analysis.py --no-validation

# Override random seed
python run_analysis.py --seed 123
```

## Configuration

Edit `config.yaml` to customize:

### Paths
```yaml
data:
  results_dir: "../results"  # Where sessions.json, CSVs are
  output_dir: "../results/analysis"  # Where to save outputs
```

### Colors (Consistent Across All Plots)
```yaml
colors:
  nodes:
    embedding: "#3498db"  # Blue
    vllm: "#e74c3c"       # Red
    milvus: "#2ecc71"     # Green
  devices:
    cpu: "#95a5a6"        # Gray
    gpu: "#f39c12"        # Orange
  configs:
    C0: "#34495e"         # Dark gray (baseline)
    C1: "#9b59b6"         # Purple
    C2: "#1abc9c"         # Teal
    C4: "#c0392b"         # Dark red (full)
```

### Plot Settings
```yaml
plotting:
  dpi: 300  # High resolution for thesis
  style: "seaborn-v0_8-whitegrid"
  confidence_level: 0.95  # 95% CI
```

### Config Mapping
```yaml
configs:
  C0:
    hyde: false
    reranking: false
    label: "Baseline"
  C1:
    hyde: true
    reranking: false
    label: "HyDE only"
  # ... add more configs here
```

## Output Structure

```
results/analysis/
├── data/
│   ├── analysis_df.csv          # Full analysis dataframe
│   └── summary_statistics.csv   # Summary stats by config
├── plots/
│   ├── energy/                  # Section 5.1
│   │   ├── total_energy_by_config.png
│   │   ├── node_energy_decomposition.png
│   │   ├── feature_attribution.png
│   │   ├── energy_by_query_type.png
│   │   ├── energy_normalization.png
│   │   └── cpu_gpu_breakdown.png
│   └── latency/                 # Section 5.2
│       ├── latency_by_config.png
│       ├── feature_latency_contribution.png
│       ├── query_type_sensitivity.png
│       └── latency_distribution.png
├── logs/
│   └── run_20260117_153000.log  # Analysis log
└── config.yaml                  # Archived config
```

## Section 5.1 Plots (Energy Breakdown)

1. **Total energy by config**: Bar chart with mean ± 95% CI
2. **Node energy decomposition**: Stacked bar (CPU+GPU per node)
3. **Feature attribution**: ΔE from baseline
4. **Energy by query type**: Box plots showing distribution
5. **Energy normalization**: J/token comparison
6. **CPU vs GPU breakdown**: Stacked bar by device

## Section 5.2 Plots (Latency Analysis)

1. **Latency by config**: TTFT and Total Response Time
2. **Feature latency contribution**: ΔTTFT and ΔTotal from baseline
3. **Query-type sensitivity**: Latency by query type per config
4. **Latency distribution**: Box plots showing variance

## Data Requirements

### Required Files (in `results_dir`)

- `sessions.json` - JSONL with session metadata
  - Format: One JSON object per line
  - Required fields: session_id, config (dict), ttft_ms, total_time_ms, tokens (dict)

- Energy CSVs (per node × device):
  - `cpu-node-embedding.csv`
  - `cpu-node-vllm.csv`
  - `cpu-node-milvus.csv`
  - `gpu-node-embedding.csv`
  - `gpu-node-vllm.csv`
  - `gpu-node-milvus.csv`
  - Format: session_id, t_mono, cpu_energy_uj_by_pkg OR gpu_energy_mj_by_gpu

### Optional Files

- `stages.jsonl` - Per-stage timing events (for future stage breakdown plots)

## Troubleshooting

### Missing energy files
```
⚠ Missing energy CSV: cpu-node-embedding.csv
```
**Solution**: Check that energy CSV files exist in `results_dir` with correct naming pattern.

### Unknown configs
```
⚠ Found 2 sessions with unknown configs
```
**Solution**: Add config mapping to `config.yaml` or data will be labeled as "C_unknown_X".

### Validation failures
```
ERROR: No sessions with both energy and metadata
```
**Solution**: Check that `session_id` values match between `sessions.json` and energy CSVs.

### Import errors
```
ModuleNotFoundError: No module named 'yaml'
```
**Solution**: Install dependencies with `uv sync --extra analysis`.

## Design Principles

1. **Configuration-driven**: No hardcoded paths or magic numbers
2. **Color consistency**: Same color always means same entity
3. **Statistical rigor**: Proper confidence intervals (t-dist for n<30)
4. **Robustness**: MAX-MIN energy calculation (no clock alignment needed)
5. **Modularity**: Clear separation of concerns
6. **Reproducibility**: Config archiving, random seeds, version logging

## Extending the System

### Add a New Plot

1. Create function in `plotting/energy_plots.py` or `plotting/latency_plots.py`
2. Use components from `plotting/components.py` for consistency
3. Add to `generate_all_*_plots()` function

Example:
```python
def plot_my_metric(df, colors, config, save_path=None):
    fig, ax = plt.subplots(figsize=get_figsize("single", config))

    # Use existing components
    plot_bars_with_ci(ax, ...)

    if save_path:
        save_plot(fig, save_path, dpi=config["plotting"]["dpi"])

    return fig
```

### Add a New Config

Just edit `config.yaml`:
```yaml
configs:
  C5:
    hyde: true
    reranking: true
    custom_feature: true
    label: "Full + Custom"
```

The system will automatically map it based on the config dict.

### Change Colors

Edit `config.yaml` colors section. All plots will use the new colors.

## Best Practices

- ✅ Always run validation (don't use `--no-validation` unless debugging)
- ✅ Check logs in `results/analysis/logs/` if errors occur
- ✅ Archive `config.yaml` with your plots for reproducibility
- ✅ Use `--configs C0 C4` for clean baseline vs full comparisons
- ✅ Verify colors are consistent across all plots before using in thesis

## Support

For issues or questions:
1. Check the logs: `results/analysis/logs/run_*.log`
2. Verify config: `results/analysis/config.yaml` (archived copy)
3. Review validation warnings in log output
4. Check thesis documentation: `docs/8-writing/sections/5-validation.tex`
