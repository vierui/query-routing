# %% [markdown]
# # Component Energy Profile: RAGO Paper vs Measured Ratios
#
# Computes per-stage energy ratios from our KILT experiment data
# and compares against theoretical FLOPs-based ratios from the RAGO paper.
#
# Key question: RAGO claims reranker = 100-200x (BM25=1x).
# Our system uses HNSW dense retrieval as baseline — what are our actual ratios?

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yaml
from pathlib import Path

ANALYSIS_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ANALYSIS_DIR.parent / "kilt/output/data/analysis_df.csv"
CONFIG_PATH = ANALYSIS_DIR / "config.yaml"
OUTPUT_DIR = ANALYSIS_DIR.parent / "kilt/output/plots/energy"

with open(CONFIG_PATH) as f:
    config = yaml.safe_load(f)

df = pd.read_csv(DATA_PATH)
print(f"Loaded {len(df)} rows, configs: {sorted(df['config_id'].unique())}")

# %%
# Stage energy columns and labels
STAGE_COLS = {
    "stage_energy_embedding_J": "Embedding (BGE-M3)",
    "stage_energy_retrieval_db_J": "Retrieval (HNSW)",
    "stage_energy_rerank_J": "Reranking (cross-encoder)",
    "stage_energy_generation_J": "Generation (LLM)",
    "stage_energy_prompt_augmenting_J": "HyDE (LLM)",
}

# RAGO paper ratios (BM25 = 1x)
RAGO_RATIOS = {
    "Retrieval (HNSW)": (10, 50),  # Dense retriever vs BM25
    "Reranking (cross-encoder)": (100, 200),
    "Generation (LLM)": (50, 150),  # LLM prefill
}

# %%
# Compute mean stage energy per config (using redistributed values from node totals)
stage_means = df.groupby("config_id")[list(STAGE_COLS.keys())].mean()
stage_means.columns = [STAGE_COLS[c] for c in stage_means.columns]
print("\nMean stage energy (J) per config:")
print(stage_means.round(1).to_string())

# %% [markdown]
# ## Compute ratios
# Use the best config for each stage:
# - C0 for embedding, retrieval, generation (baseline: no extras)
# - C2 for reranking (reranking only, no HyDE)
# - C1 for HyDE (HyDE only, no reranking)

# %%
# Pick the representative energy per stage
retrieval_baseline = stage_means.loc["C0", "Retrieval (HNSW)"]

measured = {
    "Retrieval (HNSW)": stage_means.loc["C0", "Retrieval (HNSW)"],
    "Embedding (BGE-M3)": stage_means.loc["C0", "Embedding (BGE-M3)"],
    "Reranking (cross-encoder)": stage_means.loc["C2", "Reranking (cross-encoder)"],
    "Generation (LLM)": stage_means.loc["C0", "Generation (LLM)"],
    "HyDE (LLM)": stage_means.loc["C1", "HyDE (LLM)"],
}

print("\n--- Component Energy Profile (HNSW retrieval = 1x) ---")
print(f"{'Stage':<30} {'Energy (J)':>10} {'Ratio':>8}")
print("-" * 52)
for stage, energy in measured.items():
    ratio = energy / retrieval_baseline
    print(f"{stage:<30} {energy:>10.1f} {ratio:>7.0f}x")

# %%
# Build comparison table: Measured vs RAGO
rows = []
for stage, energy in measured.items():
    ratio = energy / retrieval_baseline
    rago = RAGO_RATIOS.get(stage, (None, None))
    rows.append({
        "Stage": stage,
        "Energy (J)": round(energy, 1),
        "Ratio (HNSW=1x)": f"{ratio:.0f}x",
        "RAGO (BM25=1x)": f"{rago[0]}-{rago[1]}x" if rago[0] else "—",
    })

comparison_df = pd.DataFrame(rows)
print("\n--- Measured vs RAGO ---")
print(comparison_df.to_string(index=False))

# %% [markdown]
# ## Plot: Component Energy Profile
# Horizontal bar chart with log-scale, annotated with ratios.

# %%
# Prepare data for plot (bottom to top: retrieval → HyDE)
plot_order = [
    "Retrieval (HNSW)",
    "Embedding (BGE-M3)",
    "Reranking (cross-encoder)",
    "Generation (LLM)",
    "HyDE (LLM)",
]

stage_key_map = {
    "Retrieval (HNSW)": "retrieval_db",
    "Embedding (BGE-M3)": "embedding",
    "Reranking (cross-encoder)": "rerank",
    "Generation (LLM)": "generation",
    "HyDE (LLM)": "prompt_augmenting",
}

energies = [measured[s] for s in plot_order]
ratios = [measured[s] / retrieval_baseline for s in plot_order]
colors = [config["colors"]["stages"][stage_key_map[s]] for s in plot_order]

fig, ax = plt.subplots(figsize=(10, 5))
y_pos = np.arange(len(plot_order))

bars = ax.barh(y_pos, energies, color=colors, alpha=0.85, edgecolor="white", linewidth=0.5)
ax.set_xscale("log")

# Annotate with ratio and energy value
for i, (bar, ratio, energy) in enumerate(zip(bars, ratios, energies)):
    x_text = bar.get_width() * 1.3
    label = f"{ratio:.0f}x  ({energy:.0f} J)"
    ax.text(x_text, bar.get_y() + bar.get_height() / 2, label, va="center", fontsize=9)

ax.set_yticks(y_pos)
ax.set_yticklabels(plot_order)
ax.set_xlabel("Energy per Request (J) — log scale")
ax.set_title("Pipeline Stage Energy Profile (HNSW retrieval = 1x)")
ax.grid(axis="x", alpha=0.3)
ax.set_xlim(left=1)

plt.tight_layout()

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
fig.savefig(OUTPUT_DIR / "component_energy_profile.png", dpi=300, bbox_inches="tight")
print(f"\nSaved: {OUTPUT_DIR / 'component_energy_profile.png'}")
plt.show()

# %% [markdown]
# ## Key takeaway
#
# RAGO uses BM25 (sparse) as 1x baseline. Our retrieval is Milvus HNSW (dense),
# which RAGO itself rates at 10-50x of BM25. So our ratios start from an
# already-expensive baseline.
#
# In our system, **HyDE is the hidden energy drain** (~424x retrieval),
# not the reranker (~31x). The reranker adds ~78% overhead to total energy —
# significant but dwarfed by any LLM inference step.
