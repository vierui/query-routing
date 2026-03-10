# %% [markdown]
# # Config × Dataset Quality Heatmap
#
# Mean factual_correctness per config (C0–C7) per dataset (NQ, FEVER, HotpotQA).
# Shows that no single config dominates all task types.

# %%
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import yaml
from pathlib import Path

ANALYSIS_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ANALYSIS_DIR.parent / "kilt/output/quality/ragas_evaluation.csv"
CONFIG_PATH = ANALYSIS_DIR / "config.yaml"
OUTPUT_DIR = ANALYSIS_DIR.parent / "kilt/output/plots/quality"

with open(CONFIG_PATH) as f:
    config = yaml.safe_load(f)

df = pd.read_csv(DATA_PATH)
print(f"Loaded {len(df)} rows, configs: {sorted(df['config_id'].unique())}")
print(f"Query types: {sorted(df['query_type'].unique())}")

# %%
# Pivot: mean factual_correctness per config × query_type
pivot = df.groupby(["config_id", "query_type"])["factual_correctness"].mean().unstack()

# Order configs C0–C7, datasets as NQ / FEVER / HotpotQA
config_order = [f"C{i}" for i in range(8)]
dataset_order = ["nq", "fever", "hotpotqa"]
pivot = pivot.reindex(index=config_order, columns=dataset_order)

# Count samples per cell
counts = df.groupby(["config_id", "query_type"])["factual_correctness"].count().unstack()
counts = counts.reindex(index=config_order, columns=dataset_order)

print("\nMean factual_correctness:")
print(pivot.round(3).to_string())
print("\nSample counts:")
print(counts.to_string())

# %%
# Build annotation strings: "0.42\n(n=8)"
annot = pd.DataFrame("", index=pivot.index, columns=pivot.columns)
for r in annot.index:
    for c in annot.columns:
        val = pivot.loc[r, c]
        n = counts.loc[r, c]
        if pd.isna(val):
            annot.loc[r, c] = "—"
        else:
            annot.loc[r, c] = f"{val:.2f}\n(n={int(n)})"

# Config labels from config.yaml
config_labels = {cid: f"{cid} ({cdata['label']})" for cid, cdata in config["configs"].items()}
y_labels = [config_labels.get(c, c) for c in config_order]

# Dataset display names
dataset_names = {"nq": "NQ", "fever": "FEVER", "hotpotqa": "HotpotQA"}
x_labels = [dataset_names[d] for d in dataset_order]

# %%
# Plot heatmap
style = config["plotting"].get("style", "seaborn-v0_8-whitegrid")
try:
    plt.style.use(style)
except OSError:
    plt.style.use("default")

fig, ax = plt.subplots(figsize=(8, 7))

sns.heatmap(
    pivot.astype(float),
    annot=annot.values,
    fmt="",
    cmap="RdYlGn",
    vmin=0,
    vmax=1,
    linewidths=0.5,
    linecolor="white",
    cbar_kws={"label": "Mean Factual Correctness", "shrink": 0.8},
    ax=ax,
)

ax.set_yticklabels(y_labels, rotation=0)
ax.set_xticklabels(x_labels, rotation=0)
ax.set_xlabel("Dataset")
ax.set_ylabel("Configuration")
ax.set_title("Mean Factual Correctness per Config × Dataset", fontweight="bold")

plt.tight_layout()

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
save_path = OUTPUT_DIR / "factual_correctness_heatmap.png"
fig.savefig(save_path, dpi=config["plotting"]["dpi"], bbox_inches="tight")
print(f"\nSaved: {save_path}")
plt.show()
