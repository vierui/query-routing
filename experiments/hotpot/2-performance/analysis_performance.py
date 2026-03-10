# %% [markdown]$
# # HotpotQA 2-Performance: Distribution Analysis & Config Comparison
#
# Analyzes 9,600 executions (1,200 queries x 8 configs) from performance.parquet.
# Covers: descriptive stats, energy/latency distributions, config comparisons,
# and routing-relevant insights.

# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats as sp_stats
import yaml
from pathlib import Path

try:
    SCRIPT_DIR = Path(__file__).resolve().parent
except NameError:
    SCRIPT_DIR = Path.cwd()  # Jupyter notebook fallback

DATA_PATH = SCRIPT_DIR / "performance.parquet"
CONFIG_PATH = SCRIPT_DIR.parent / "config.yaml"
if not CONFIG_PATH.exists():
    CONFIG_PATH = SCRIPT_DIR / "src/lkc-llm/scripts/experiments/hotpot/config.yaml"

with open(CONFIG_PATH) as f:
    config = yaml.safe_load(f)

style = config["plotting"].get("style", "seaborn-v0_8-whitegrid")
try:
    plt.style.use(style)
except OSError:
    plt.style.use("default")

CONFIG_COLORS = config["colors"]["configs"]
STAGE_COLORS = config["colors"]["stages"]
NODE_COLORS = config["colors"]["nodes"]
CONFIG_ORDER = [f"C{i}" for i in range(8)]
CONFIG_REDUCED = ["C0", "C3", "C2", "C1", "C7"]  # Ascending energy order: baseline, single-module, full pipeline
CONFIG_LABELS = {cid: f"{cdata['label']} ({cid})" for cid, cdata in config["configs"].items()}

PLOTS_DIR = SCRIPT_DIR / "output" / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


def save_figure(fig, name, dpi=300):
    """Save figure to PLOTS_DIR as PNG."""
    path = PLOTS_DIR / f"{name}.png"
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    print(f"  Saved: {path}")


df = pd.read_parquet(DATA_PATH)
print(f"Loaded {len(df)} rows, {df['query_id'].nunique()} queries, configs: {sorted(df['config_id'].unique())}")
print(f"Columns: {list(df.columns)}")

# %% [markdown]
# ## 1. Descriptive Statistics Table
#
# Per-config summary for key metrics.

# %%
key_metrics = ["energy_total_j", "total_time_ms", "ttft_ms",
               "tokens_total_tokens", "retrieval_pre_top1_score"]

stats_rows = []
for cid in CONFIG_ORDER:
    cdf = df[df["config_id"] == cid]
    row = {"config": cid, "label": CONFIG_LABELS[cid], "n": len(cdf)}
    for m in key_metrics:
        vals = cdf[m].dropna()
        row[f"{m}_mean"] = vals.mean()
        row[f"{m}_std"] = vals.std()
        row[f"{m}_median"] = vals.median()
        row[f"{m}_q25"] = vals.quantile(0.25)
        row[f"{m}_q75"] = vals.quantile(0.75)
    stats_rows.append(row)

stats_df = pd.DataFrame(stats_rows)

# Display a compact table: mean +/- std for each metric
print("\n=== Descriptive Statistics (mean +/- std) ===\n")
display_rows = []
for _, r in stats_df.iterrows():
    d = {"Config": r["label"]}
    d["Energy (J)"] = f"{r['energy_total_j_mean']:.0f} +/- {r['energy_total_j_std']:.0f}"
    d["Latency (ms)"] = f"{r['total_time_ms_mean']:.0f} +/- {r['total_time_ms_std']:.0f}"
    d["TTFT (ms)"] = f"{r['ttft_ms_mean']:.0f} +/- {r['ttft_ms_std']:.0f}"
    d["Total Tokens"] = f"{r['tokens_total_tokens_mean']:.0f} +/- {r['tokens_total_tokens_std']:.0f}"
    d["Retrieval Top-1"] = f"{r['retrieval_pre_top1_score_mean']:.3f} +/- {r['retrieval_pre_top1_score_std']:.3f}"
    display_rows.append(d)

display_df = pd.DataFrame(display_rows)
print(display_df.to_string(index=False))

# %% [markdown]
# ## 2. Distribution Analysis

# %% [markdown]
# ### 2a. Energy per Token Distribution by Config

# %%
df["energy_per_token"] = df["energy_total_j"] / df["tokens_total_tokens"]

# Sort configs by mean energy per token (ascending → smallest at bottom in horizontal plot)
mean_ept = df.groupby("config_id")["energy_per_token"].mean()
sorted_configs = mean_ept.reindex(CONFIG_ORDER).sort_values(ascending=False).index.tolist()

box_data_ept = [df[df["config_id"] == c]["energy_per_token"].dropna().values for c in sorted_configs]
box_colors_ept = [CONFIG_COLORS[c] for c in sorted_configs]
box_labels_ept = [CONFIG_LABELS[c] for c in sorted_configs]

fig, axes = plt.subplots(1, 2, figsize=(16, 7))

# Horizontal boxplot
bp = axes[0].boxplot(box_data_ept, vert=False, patch_artist=True, showfliers=False)
for patch, color in zip(bp["boxes"], box_colors_ept):
    patch.set_facecolor(color)
    patch.set_alpha(0.75)
axes[0].set_yticklabels(box_labels_ept)
axes[0].set_xlim(left=0)
axes[0].set_xlabel("Energy per Token (J/tok)")
axes[0].set_title("Energy per Token Distribution by Config")
axes[0].grid(axis="x", alpha=0.3)

# Horizontal violin plot — remove C6 extreme outlier
violin_data = []
for i, c in enumerate(sorted_configs):
    vals = df[df["config_id"] == c]["energy_per_token"].dropna().values
    if c == "C6":
        p995 = np.percentile(vals, 99.5)
        vals = vals[vals <= p995]
    violin_data.append(vals)

parts = axes[1].violinplot(violin_data, positions=range(1, len(sorted_configs) + 1),
                           vert=False, showmeans=True, showmedians=True)
for i, body in enumerate(parts["bodies"]):
    body.set_facecolor(box_colors_ept[i])
    body.set_alpha(0.7)
axes[1].set_yticks(range(1, len(sorted_configs) + 1))
axes[1].set_yticklabels(box_labels_ept)
axes[1].set_xlim(left=0)
axes[1].set_xlabel("Energy per Token (J/tok)")
axes[1].set_title("Energy per Token Violin Plot by Config")
axes[1].grid(axis="x", alpha=0.3)

plt.tight_layout()
plt.show()

# %% [markdown]
# ### 2b. Latency Distribution by Config

# %%
df["generation_time_ms"] = df["total_time_ms"] - df["ttft_ms"]

# Sort configs by mean TTFT (descending → smallest at top)
mean_ttft = df.groupby("config_id")["ttft_ms"].mean()
sorted_configs_lat = mean_ttft.reindex(CONFIG_ORDER).sort_values(ascending=False).index.tolist()

box_colors_lat = [CONFIG_COLORS[c] for c in sorted_configs_lat]
box_labels_lat = [CONFIG_LABELS[c] for c in sorted_configs_lat]

fig, axes = plt.subplots(1, 2, figsize=(16, 7))

# Left: TTFT horizontal boxplot
box_data_ttft = [df[df["config_id"] == c]["ttft_ms"].dropna().values for c in sorted_configs_lat]
bp = axes[0].boxplot(box_data_ttft, vert=False, patch_artist=True, showfliers=False)
for patch, color in zip(bp["boxes"], box_colors_lat):
    patch.set_facecolor(color)
    patch.set_alpha(0.75)
axes[0].set_yticklabels(box_labels_lat)
axes[0].set_xlim(left=0)
axes[0].set_xlabel("Time to First Token (ms)")
axes[0].set_title("TTFT Distribution by Config")
axes[0].grid(axis="x", alpha=0.3)

# Right: Generation time (total - TTFT) horizontal boxplot
box_data_gen = [df[df["config_id"] == c]["generation_time_ms"].dropna().values for c in sorted_configs_lat]
bp = axes[1].boxplot(box_data_gen, vert=False, patch_artist=True, showfliers=False)
for patch, color in zip(bp["boxes"], box_colors_lat):
    patch.set_facecolor(color)
    patch.set_alpha(0.75)
axes[1].set_yticklabels(box_labels_lat)
axes[1].set_xlim(left=0)
axes[1].set_xlabel("Generation Time (ms)")
axes[1].set_title("Generation Time (Total - TTFT) by Config")
axes[1].grid(axis="x", alpha=0.3)

plt.tight_layout()
save_figure(fig, "latency_by_config")
plt.show()

# %% [markdown]
# ### 2c. Retrieval Metrics by Config (Pre-Reranking)
#
# Available pre-reranking retrieval features:
# - **Top-1 Score**: cosine similarity of the best-ranked document.
# - **Top-k Mean Score**: average similarity across the top-k retrieved documents.
# - **Score Gap (1→2)**: difference between rank-1 and rank-2 scores — measures discriminability.
# - **Unique Sources**: number of distinct source documents in the top-k results.

# %%
ret_metrics = [
    ("retrieval_pre_top1_score", "Top-1 Score"),
    ("retrieval_pre_topk_mean_score", "Top-k Mean Score"),
    ("retrieval_pre_score_gap_1_2", "Score Gap (1→2)"),
]

# Sort by mean top-1 score (descending → smallest at top)
mean_ret = df.groupby("config_id")["retrieval_pre_top1_score"].mean()
sorted_configs_ret = mean_ret.reindex(CONFIG_ORDER).sort_values(ascending=False).index.tolist()
box_colors_ret = [CONFIG_COLORS[c] for c in sorted_configs_ret]
box_labels_ret = [CONFIG_LABELS[c] for c in sorted_configs_ret]

fig, axes = plt.subplots(1, 3, figsize=(20, 7))

for ax, (col, title) in zip(axes, ret_metrics):
    data = [df[df["config_id"] == c][col].dropna().values for c in sorted_configs_ret]
    bp = ax.boxplot(data, vert=False, patch_artist=True, showfliers=False)
    for patch, color in zip(bp["boxes"], box_colors_ret):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)
    ax.set_yticklabels(box_labels_ret)
    ax.set_xlim(0, 0.3)
    ax.xaxis.set_major_locator(plt.MultipleLocator(0.1))
    ax.set_xlabel(title)
    ax.set_title(f"{title} by Config")
    ax.grid(axis="x", alpha=0.3)

plt.tight_layout()
plt.show()

# %% [markdown]
# ### 2c-bis. Reranking Effect (C2, C4, C6, C7 only)
#
# Shows the per-query difference (post - pre reranking) for configs with reranking enabled.
# - **Top-1 Score Δ**: how much the top-1 score changes after reranking.
# - **Score Gap (1→2) Δ**: how much the rank 1-2 gap changes after reranking.

# %%
rerank_configs = [c for c in CONFIG_ORDER if config["configs"][c]["reranking"]]
sorted_rerank = [c for c in sorted_configs_ret if c in rerank_configs]
rerank_colors = [CONFIG_COLORS[c] for c in sorted_rerank]
rerank_labels = [CONFIG_LABELS[c] for c in sorted_rerank]

delta_metrics = [
    ("retrieval_post_top1_score", "retrieval_pre_top1_score", "Δ Top-1 Score (post − pre)"),
    ("retrieval_post_score_gap_1_2", "retrieval_pre_score_gap_1_2", "Δ Score Gap 1→2 (post − pre)"),
]

fig, axes = plt.subplots(1, 2, figsize=(16, 5))

for ax, (post_col, pre_col, title) in zip(axes, delta_metrics):
    data = []
    for c in sorted_rerank:
        cdf = df[df["config_id"] == c].dropna(subset=[post_col, pre_col])
        data.append((cdf[post_col] - cdf[pre_col]).values)
    bp = ax.boxplot(data, vert=False, patch_artist=True, showfliers=False)
    for patch, color in zip(bp["boxes"], rerank_colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)
    ax.set_yticklabels(rerank_labels)
    ax.axvline(x=0, color="gray", linestyle="--", alpha=0.5)
    ax.set_xlabel(title)
    ax.set_title(f"{title} by Config")
    ax.grid(axis="x", alpha=0.3)

plt.tight_layout()
plt.show()

# %% [markdown]
# ### 2c-ter. Hybrid vs Dense Retrieval: Score Scale and Quality Impact
#
# Hybrid search (Milvus weighted-ranker fusion) returns scores on a different scale
# than dense cosine similarity. Raw `retrieval_pre_top1_score` values are NOT directly
# comparable: dense ~0.6, hybrid ~0.03. This section investigates:
# 1. Why the scales differ (score type mismatch)
# 2. Whether within-search-type patterns reveal different retrieval behavior
# 3. Whether hybrid search produces different downstream quality outcomes
# 4. How HyDE interacts with each search type

# %%
DENSE_CONFIGS = [c for c in CONFIG_ORDER if config["configs"][c]["search_type"] == "dense"]
HYBRID_CONFIGS = [c for c in CONFIG_ORDER if config["configs"][c]["search_type"] == "hybrid"]

print(f"Dense configs:  {DENSE_CONFIGS}")
print(f"Hybrid configs: {HYBRID_CONFIGS}")

# --- Score scale diagnostic: side-by-side violins ---
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

for ax, group, group_label in zip(axes,
                                   [DENSE_CONFIGS, HYBRID_CONFIGS],
                                   ["Dense Search", "Hybrid Search"]):
    vdata = [df[df["config_id"] == c]["retrieval_pre_top1_score"].dropna().values for c in group]
    parts = ax.violinplot(vdata, positions=range(1, len(group) + 1),
                          showmeans=True, showmedians=True)
    for i, body in enumerate(parts["bodies"]):
        body.set_facecolor(CONFIG_COLORS[group[i]])
        body.set_alpha(0.7)
    ax.set_xticks(range(1, len(group) + 1))
    ax.set_xticklabels([CONFIG_LABELS[c] for c in group], fontsize=8)
    ax.set_ylabel("Pre-Reranking Top-1 Score")
    ax.set_title(f"{group_label} Configs")
    ax.grid(axis="y", alpha=0.3)

plt.suptitle("Retrieval Top-1 Score Distribution: Dense vs Hybrid (different scales!)",
             fontweight="bold", y=1.02)
plt.tight_layout()
plt.show()

# Print scale summary
for group, label in [(DENSE_CONFIGS, "Dense"), (HYBRID_CONFIGS, "Hybrid")]:
    vals = df[df["config_id"].isin(group)]["retrieval_pre_top1_score"].dropna()
    print(f"  {label}: mean={vals.mean():.4f}, std={vals.std():.4f}, "
          f"median={vals.median():.4f}, range=[{vals.min():.4f}, {vals.max():.4f}]")

print("\n  NOTE: Hybrid scores use Milvus weighted-ranker fusion (BM25 + dense),")
print("  which produces scores on a proprietary scale ~0.03, not cosine similarity ~0.6.")
print("  Raw scores are NOT directly comparable across search types.")

# %% [markdown]
# #### HyDE Effect Within Each Search Type
#
# Paired per-query comparison: does HyDE change retrieval scores?
# - Dense: C0 vs C1 (no-HyDE vs HyDE, both dense)
# - Hybrid: C3 vs C5 (no-HyDE vs HyDE, both hybrid)

# %%
hyde_pairs = [
    ("C0", "C1", "Dense"),
    ("C3", "C5", "Hybrid"),
]

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

for ax, (base_c, hyde_c, search_label) in zip(axes, hyde_pairs):
    # Pivot to get paired values per query
    base_vals = df[df["config_id"] == base_c].set_index("query_id")["retrieval_pre_top1_score"]
    hyde_vals = df[df["config_id"] == hyde_c].set_index("query_id")["retrieval_pre_top1_score"]
    common = base_vals.index.intersection(hyde_vals.index)
    deltas = hyde_vals.loc[common] - base_vals.loc[common]

    ax.hist(deltas, bins=50, color=CONFIG_COLORS[hyde_c], alpha=0.7, edgecolor="white")
    ax.axvline(0, color="gray", linestyle="--", alpha=0.5)
    ax.axvline(deltas.mean(), color="red", linestyle="--",
               label=f"Mean: {deltas.mean():+.4f}")
    ax.set_xlabel(f"Δ Top-1 Score ({hyde_c} - {base_c})")
    ax.set_ylabel("Number of Queries")
    ax.set_title(f"HyDE Effect on {search_label} Retrieval")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    # Paired t-test
    t_stat, p_val = sp_stats.ttest_rel(hyde_vals.loc[common], base_vals.loc[common])
    pct_improved = (deltas > 0).mean() * 100
    pct_equal = (deltas == 0).mean() * 100
    print(f"\n  {search_label} HyDE effect ({hyde_c} vs {base_c}):")
    print(f"    Mean delta: {deltas.mean():+.4f}, Std: {deltas.std():.4f}")
    print(f"    Improved: {pct_improved:.1f}%, Equal: {pct_equal:.1f}%, Worsened: {100 - pct_improved - pct_equal:.1f}%")
    print(f"    Paired t-test: t={t_stat:.2f}, p={p_val:.4f}")

plt.tight_layout()
plt.show()

# %% [markdown]
# #### Score Discrimination: Dense vs Hybrid
#
# Score gap (rank-1 minus rank-2) measures retrieval confidence.
# Even though absolute scales differ, the gap within each search type
# reveals how well the method separates the best document.

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

for ax, group, group_label in zip(axes,
                                   [DENSE_CONFIGS, HYBRID_CONFIGS],
                                   ["Dense Search", "Hybrid Search"]):
    box_data = [df[df["config_id"] == c]["retrieval_pre_score_gap_1_2"].dropna().values
                for c in group]
    bp = ax.boxplot(box_data, tick_labels=[CONFIG_LABELS[c] for c in group],
                    patch_artist=True, showfliers=False)
    for patch, cid in zip(bp["boxes"], group):
        patch.set_facecolor(CONFIG_COLORS[cid])
        patch.set_alpha(0.75)
    ax.set_ylabel("Score Gap (Rank-1 − Rank-2)")
    ax.set_title(f"{group_label}: Retrieval Discrimination")
    ax.grid(axis="y", alpha=0.3)
    ax.tick_params(axis="x", labelsize=8)

plt.suptitle("Score Gap (Rank-1 vs Rank-2) by Search Type", fontweight="bold", y=1.02)
plt.tight_layout()
plt.show()

for group, label in [(DENSE_CONFIGS, "Dense"), (HYBRID_CONFIGS, "Hybrid")]:
    vals = df[df["config_id"].isin(group)]["retrieval_pre_score_gap_1_2"].dropna()
    cv = vals.std() / vals.mean() if vals.mean() != 0 else float("inf")
    print(f"  {label} score gap: mean={vals.mean():.5f}, std={vals.std():.5f}, CV={cv:.2f}")

# %% [markdown]
# #### Downstream Quality: Hybrid vs Dense (Controlled Pairs)
#
# Four controlled pairs isolate the search-type effect:
# - C0 vs C3 (baseline)
# - C1 vs C5 (+HyDE)
# - C2 vs C6 (+Reranking)
# - C4 vs C7 (+HyDE+Reranking)

# %%
QUALITY_PATH = SCRIPT_DIR.parent / "3-quality" / "quality.parquet"
quality_df = pd.read_parquet(QUALITY_PATH)
print(f"Loaded quality data: {len(quality_df)} rows")

search_pairs = [
    ("C0", "C3", "Baseline"),
    ("C1", "C5", "+HyDE"),
    ("C2", "C6", "+Reranking"),
    ("C4", "C7", "+HyDE+Rerank"),
]
quality_metrics = ["factual_correctness", "faithfulness", "context_recall", "sup_f1"]
quality_labels = ["Factual Corr.", "Faithfulness", "Ctx Recall", "Sup F1"]

results = []
for dense_c, hybrid_c, pair_label in search_pairs:
    dense_q = quality_df[quality_df["config_id"] == dense_c].set_index("query_id")
    hybrid_q = quality_df[quality_df["config_id"] == hybrid_c].set_index("query_id")
    common = dense_q.index.intersection(hybrid_q.index)

    for metric, mlabel in zip(quality_metrics, quality_labels):
        d_vals = dense_q.loc[common, metric].dropna()
        h_vals = hybrid_q.loc[common, metric].dropna()
        common_m = d_vals.index.intersection(h_vals.index)
        d_vals = d_vals.loc[common_m]
        h_vals = h_vals.loc[common_m]

        delta = h_vals - d_vals
        try:
            stat, p_val = sp_stats.wilcoxon(delta[delta != 0])
        except ValueError:
            stat, p_val = 0, 1.0

        results.append({
            "pair": pair_label,
            "dense": dense_c,
            "hybrid": hybrid_c,
            "metric": mlabel,
            "mean_delta": delta.mean(),
            "pct_hybrid_better": (delta > 0).mean() * 100,
            "pct_equal": (delta == 0).mean() * 100,
            "p_value": p_val,
            "n": len(common_m),
        })

results_df = pd.DataFrame(results)

# Grouped bar chart: mean delta per pair x metric
fig, ax = plt.subplots(figsize=(14, 7))

pair_labels = [p[2] for p in search_pairs]
x = np.arange(len(pair_labels))
width = 0.18
metric_colors = ["#3498db", "#2ecc71", "#9b59b6", "#e74c3c"]

for i, (metric, mlabel, mcolor) in enumerate(zip(quality_metrics, quality_labels, metric_colors)):
    means = [results_df[(results_df["pair"] == p) & (results_df["metric"] == mlabel)]["mean_delta"].values[0]
             for p in pair_labels]
    offset = (i - 1.5) * width
    bars = ax.bar(x + offset, means, width, label=mlabel, color=mcolor, alpha=0.85)

ax.set_xticks(x)
ax.set_xticklabels(pair_labels, fontsize=10)
ax.set_ylabel("Mean Quality Delta (Hybrid − Dense)")
ax.set_title("Search Type Effect: Hybrid vs Dense Quality Impact")
ax.axhline(y=0, color="gray", linestyle="--", alpha=0.5)
ax.legend(loc="best")
ax.grid(axis="y", alpha=0.3)
for spine in ["top", "right", "left"]:
    ax.spines[spine].set_visible(False)
ax.spines["bottom"].set_linewidth(0.8)

plt.tight_layout()
save_figure(fig, "hybrid_vs_dense_quality_delta")
plt.show()

# Print summary table
print("\n=== Hybrid vs Dense Quality Impact (Wilcoxon Signed-Rank) ===\n")
for pair_label in pair_labels:
    pdata = results_df[results_df["pair"] == pair_label]
    pair_info = search_pairs[[p[2] for p in search_pairs].index(pair_label)]
    print(f"  {pair_info[0]} vs {pair_info[1]} ({pair_label}):")
    for _, row in pdata.iterrows():
        sig = "*" if row["p_value"] < 0.05 else ""
        print(f"    {row['metric']:15s}: delta={row['mean_delta']:+.4f}, "
              f"hybrid better={row['pct_hybrid_better']:.1f}%, "
              f"p={row['p_value']:.4f}{sig}")
    print()

# %% [markdown]
# ### 2d. Token Economy by Config

# %%
# Multi-line config labels: bold ID on top, label words below
def make_multiline_labels(config_order, config_dict):
    labels = []
    for cid in config_order:
        words = config_dict[cid]["label"].split()
        labels.append(f"$\\mathbf{{{cid}}}$\n" + "\n".join(words))
    return labels

def style_bar_ax(ax):
    """Apply bar chart template: frameless, thin black bottom spine, horizontal grid only."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_edgecolor("black")
    ax.spines["bottom"].set_linewidth(0.8)
    ax.yaxis.grid(True, alpha=0.3)
    ax.xaxis.grid(False)

ml_labels = make_multiline_labels(CONFIG_ORDER, config["configs"])
ml_labels_reduced = make_multiline_labels(CONFIG_REDUCED, config["configs"])

token_cols = ["tokens_query_tokens", "tokens_augm_tokens",
              "tokens_context_tokens", "tokens_answer_tokens"]
token_labels = ["Query", "HyDE Augm.", "Context", "Answer"]
token_colors = ["#3498db", "#f1948a", "#2ecc71", "#c0392b"]

token_means = df.groupby("config_id")[token_cols].mean().reindex(CONFIG_ORDER)

fig, ax = plt.subplots(figsize=(10, 6))

x_pos = np.arange(len(CONFIG_ORDER))
bottom = np.zeros(len(CONFIG_ORDER))

for col, label, color in zip(token_cols, token_labels, token_colors):
    vals = token_means[col].values
    ax.bar(x_pos, vals, bottom=bottom, label=label, color=color, alpha=0.85)
    bottom += vals

ax.set_xticks(x_pos)
ax.set_xticklabels(ml_labels, ha="center", fontsize=9)
ax.set_ylabel("Mean Tokens")
ax.set_title("Token Economy by Config (Stacked)")
ax.legend(loc="upper left")
style_bar_ax(ax)

plt.tight_layout()
plt.show()

# %% [markdown]
# ## 3. Config Comparison

# %% [markdown]
# ### 3a. Energy Breakdown by Pipeline Stage

# %%
stage_cols = ["energy_embedding_stage_j", "energy_retrieval_stage_j",
              "energy_rerank_stage_j", "energy_prompt_augmenting_stage_j",
              "energy_generation_stage_j"]
stage_names = ["Embedding", "Retrieval", "Reranking", "HyDE (Augm.)", "Generation"]
stage_color_keys = ["embedding", "retrieval_db", "rerank", "prompt_augmenting", "generation"]
stage_colors_list = [STAGE_COLORS[k] for k in stage_color_keys]

stage_means = df.groupby("config_id")[stage_cols].mean().reindex(CONFIG_ORDER).fillna(0)

fig, ax = plt.subplots(figsize=(10, 6))

x_pos = np.arange(len(CONFIG_ORDER))
bottom = np.zeros(len(CONFIG_ORDER))

for col, label, color in zip(stage_cols, stage_names, stage_colors_list):
    vals = stage_means[col].values
    ax.bar(x_pos, vals, bottom=bottom, label=label, color=color, alpha=0.85)
    bottom += vals

ax.set_xticks(x_pos)
ax.set_xticklabels(ml_labels, ha="center", fontsize=9)
ax.set_ylabel("Mean Energy (J)")
ax.set_title("Energy Breakdown by Pipeline Stage")
ax.legend(loc="upper left")
style_bar_ax(ax)

plt.tight_layout()
save_figure(fig, "stage_energy_breakdown")
plt.show()

# %% [markdown]
# ### 3b. Energy by Infrastructure Node

# %%
node_cols = ["energy_embedding_node_j", "energy_milvus_node_j", "energy_vllm_node_j"]
node_names = ["Embedding (BGE-M3)", "Milvus (Vector DB)", "LLM"]
node_color_keys = ["embedding", "milvus", "llm"]
node_colors_list = [NODE_COLORS[k] for k in node_color_keys]

node_means = df.groupby("config_id")[node_cols].mean().reindex(CONFIG_REDUCED).fillna(0)

fig, ax = plt.subplots(figsize=(10, 6))

x_pos = np.arange(len(CONFIG_REDUCED))
bottom = np.zeros(len(CONFIG_REDUCED))

for col, label, color in zip(node_cols, node_names, node_colors_list):
    vals = node_means[col].values
    ax.bar(x_pos, vals, bottom=bottom, label=label, color=color, alpha=0.85)
    bottom += vals

ax.set_xticks(x_pos)
ax.set_xticklabels(ml_labels_reduced, ha="center", fontsize=9)
ax.set_ylabel("Mean Energy (J)")
ax.set_title("Energy by Infrastructure Node")
ax.legend(loc="upper left")
style_bar_ax(ax)

plt.tight_layout()
save_figure(fig, "node_energy_decomposition")
plt.show()

# %% [markdown]
# ### 3b2. Energy per Token by Infrastructure Node

# %%
node_pt_cols = []
for col in node_cols:
    pt_col = col.replace("_j", "_j_per_tok")
    df[pt_col] = df[col] / df["tokens_total_tokens"]
    node_pt_cols.append(pt_col)

node_pt_means = df.groupby("config_id")[node_pt_cols].mean().reindex(CONFIG_REDUCED).fillna(0)

fig, ax = plt.subplots(figsize=(10, 6))

x_pos = np.arange(len(CONFIG_REDUCED))
bottom = np.zeros(len(CONFIG_REDUCED))

for col, label, color in zip(node_pt_cols, node_names, node_colors_list):
    vals = node_pt_means[col].values
    ax.bar(x_pos, vals, bottom=bottom, label=label, color=color, alpha=0.85)
    bottom += vals

ax.set_xticks(x_pos)
ax.set_xticklabels(ml_labels_reduced, ha="center", fontsize=9, rotation=0)
ax.set_ylabel("Mean Energy per Token (J/tok)")
ax.set_title("Energy per Token by Infrastructure Node")
ax.legend(loc="upper left")
style_bar_ax(ax)

plt.tight_layout()
save_figure(fig, "node_energy_per_token_decomposition")
plt.show()

# %% [markdown]
# ### 3c. Feature Attribution — Marginal Energy Cost of Each Pipeline Feature
#
# Compare: +HyDE (C1 vs C0), +Reranking (C2 vs C0), +Hybrid (C3 vs C0).

# %%
baseline_energy = df[df["config_id"] == "C0"]["energy_total_j"].mean()

features = {
    "+HyDE": df[df["config_id"] == "C1"]["energy_total_j"].mean() - baseline_energy,
    "+Reranking": df[df["config_id"] == "C2"]["energy_total_j"].mean() - baseline_energy,
    "+Hybrid": df[df["config_id"] == "C3"]["energy_total_j"].mean() - baseline_energy,
}

fig, ax = plt.subplots(figsize=(8, 5))

feature_names = list(features.keys())
feature_vals = list(features.values())
feature_colors = ["#3498db", "#9b59b6", "#1abc9c"]

bars = ax.bar(feature_names, feature_vals, color=feature_colors, alpha=0.85)

for bar, val in zip(bars, feature_vals):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
            f"{val:+.0f} J", ha="center", va="bottom", fontweight="bold")

ax.set_ylabel("Marginal Energy Cost vs C0 (J)")
ax.set_title("Feature Attribution: Energy Cost of Each Pipeline Enhancement")
ax.axhline(y=0, color="gray", linestyle="--", alpha=0.5)
style_bar_ax(ax)

plt.tight_layout()
save_figure(fig, "feature_attribution_energy")
plt.show()

# %% [markdown]
# ### 3d. Config Ranking Heatmap — How Often Each Config is Cheapest
#
# For each query, rank configs by energy_total_j. Show distribution of ranks.

# %%
rank_df = df.pivot_table(index="query_id", columns="config_id", values="energy_total_j")
rank_df = rank_df[CONFIG_ORDER]

# Rank: 1 = cheapest per query
ranks = rank_df.rank(axis=1, method="min")

# Compute fraction of queries where each config has each rank
rank_dist = pd.DataFrame(index=CONFIG_ORDER, columns=range(1, 9), dtype=float)
for cid in CONFIG_ORDER:
    vc = ranks[cid].value_counts(normalize=True)
    for r in range(1, 9):
        rank_dist.loc[cid, r] = vc.get(r, 0.0)

fig, ax = plt.subplots(figsize=(10, 6))

sns.heatmap(
    rank_dist.astype(float),
    annot=True, fmt=".1%", cmap="RdYlGn_r",
    linewidths=0.5, linecolor="white",
    cbar_kws={"label": "Fraction of Queries"},
    ax=ax,
)
ax.set_xlabel("Energy Rank (1 = Cheapest)")
ax.set_ylabel("Configuration")
ax.set_title("Config Energy Ranking Distribution")

plt.tight_layout()
plt.show()

# Print cheapest config frequency
cheapest = rank_df.idxmin(axis=1).value_counts().reindex(CONFIG_ORDER).fillna(0).astype(int)
print("\nTimes each config is cheapest:")
for cid, count in cheapest.items():
    print(f"  {cid}: {count} queries ({count/len(rank_df)*100:.1f}%)")

# %% [markdown]
# ## 4. Routing-Relevant Insights

# %% [markdown]
# ### 4a. Per-Query Energy Spread — Routing Potential

# %%
query_energy = df.pivot_table(index="query_id", columns="config_id", values="energy_total_j")

energy_spread = query_energy.max(axis=1) - query_energy.min(axis=1)
energy_ratio = query_energy.max(axis=1) / query_energy.min(axis=1)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].hist(energy_spread, bins=50, color="#3498db", alpha=0.7, edgecolor="white")
axes[0].axvline(energy_spread.median(), color="red", linestyle="--", label=f"Median: {energy_spread.median():.0f} J")
axes[0].set_xlabel("Energy Spread per Query (max - min) (J)")
axes[0].set_ylabel("Number of Queries")
axes[0].set_title("Per-Query Energy Spread Across Configs")
axes[0].legend()
axes[0].grid(axis="y", alpha=0.3)

axes[1].hist(energy_ratio, bins=50, color="#e74c3c", alpha=0.7, edgecolor="white")
axes[1].axvline(energy_ratio.median(), color="blue", linestyle="--", label=f"Median: {energy_ratio.median():.1f}x")
axes[1].set_xlabel("Energy Ratio per Query (max / min)")
axes[1].set_ylabel("Number of Queries")
axes[1].set_title("Per-Query Energy Ratio Across Configs")
axes[1].legend()
axes[1].grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.show()

print(f"\nEnergy spread: median={energy_spread.median():.0f} J, mean={energy_spread.mean():.0f} J")
print(f"Energy ratio:  median={energy_ratio.median():.1f}x, mean={energy_ratio.mean():.1f}x")

# %% [markdown]
# ### 4b. Query Type Breakdown — Bridge vs Comparison

# %%
qt_cols = ["energy_total_j", "total_time_ms", "retrieval_pre_top1_score"]
qt_labels = ["Energy (J)", "Latency (ms)", "Retrieval Top-1"]

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

for ax, col, ylabel in zip(axes, qt_cols, qt_labels):
    qt_data = {}
    for qt in sorted(df["query_type"].unique()):
        qt_data[qt] = [df[(df["config_id"] == c) & (df["query_type"] == qt)][col].dropna().values
                        for c in CONFIG_REDUCED]

    positions_per_qt = {}
    width = 0.35
    qtypes = sorted(df["query_type"].unique())
    for i, qt in enumerate(qtypes):
        positions = np.arange(len(CONFIG_REDUCED)) + (i - 0.5) * width
        positions_per_qt[qt] = positions

        bp = ax.boxplot(qt_data[qt], positions=positions, widths=width * 0.8,
                        patch_artist=True, showfliers=False)
        qt_color = config["colors"]["query_types"].get(qt, "#95a5a6")
        for patch in bp["boxes"]:
            patch.set_facecolor(qt_color)
            patch.set_alpha(0.7)

    ax.set_xticks(np.arange(len(CONFIG_REDUCED)))
    ax.set_xticklabels(CONFIG_REDUCED)
    ax.set_ylabel(ylabel)
    ax.set_title(f"{ylabel} by Config & Query Type")
    ax.grid(axis="y", alpha=0.3)

# Manual legend
from matplotlib.patches import Patch
legend_elements = [Patch(facecolor=config["colors"]["query_types"].get(qt, "#95a5a6"),
                         alpha=0.7, label=qt.title())
                   for qt in sorted(df["query_type"].unique())]
axes[0].legend(handles=legend_elements, loc="upper left")

plt.tight_layout()
save_figure(fig, "energy_by_query_type")
plt.show()

# %% [markdown]
# ### 4c. Correlation Matrix — Key Metrics

# %%
corr_cols = ["energy_total_j", "total_time_ms", "ttft_ms",
             "tokens_total_tokens", "tokens_context_tokens", "tokens_answer_tokens",
             "retrieval_pre_top1_score", "retrieval_pre_topk_mean_score",
             "retrieval_pre_score_gap_1_2"]

corr_labels = ["Energy", "Latency", "TTFT",
               "Tokens (total)", "Tokens (ctx)", "Tokens (ans)",
               "Ret. top-1", "Ret. topk mean", "Ret. score gap"]

corr_matrix = df[corr_cols].corr()
corr_matrix.index = corr_labels
corr_matrix.columns = corr_labels

fig, ax = plt.subplots(figsize=(10, 8))

mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
sns.heatmap(corr_matrix, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
            vmin=-1, vmax=1, center=0, linewidths=0.5, linecolor="white",
            square=True, ax=ax)
ax.set_title("Correlation Matrix: Performance Metrics")

plt.tight_layout()
plt.show()

# %% [markdown]
# ### 4d. Summary — Mean Energy per Token by Config (Bar Chart with 95% CI)

# %%
fig, ax = plt.subplots(figsize=(10, 6))

data_ept = []
for cid in CONFIG_ORDER:
    vals = df[df["config_id"] == cid]["energy_per_token"].dropna().values
    m = vals.mean()
    se = sp_stats.sem(vals)
    ci = sp_stats.t.ppf(0.975, df=len(vals)-1) * se
    data_ept.append({"config": cid, "mean": m, "ci": ci})

ept_df = pd.DataFrame(data_ept).sort_values("mean", ascending=True).reset_index(drop=True)
x_pos = np.arange(len(ept_df))
colors_ept = [CONFIG_COLORS[cid] for cid in ept_df["config"]]

bars = ax.bar(x_pos, ept_df["mean"], color=colors_ept, alpha=0.85)
ax.errorbar(x_pos, ept_df["mean"], yerr=ept_df["ci"],
            fmt="none", color="black", capsize=4, linewidth=1.5, alpha=0.7)

for i, row in ept_df.iterrows():
    ax.text(i, row["mean"] + row["ci"] + 0.01,
            f"{row['mean']:.2f}", ha="center", va="bottom", fontsize=9)

ax.set_xticks(x_pos)
ax.set_xticklabels(make_multiline_labels(ept_df["config"].tolist(), config["configs"]), ha="center", fontsize=9, rotation=0)
ax.set_ylabel("Mean Energy per Token (J/tok)")
ax.set_title("Mean Energy per Token by Configuration (95% CI)")
style_bar_ax(ax)

plt.tight_layout()
save_figure(fig, "mean_energy_per_token")
plt.show()

# %% [markdown]
# ## 5. Thesis Plots — Ch5 Figures
#
# Additional plots needed for Chapter 5 of the thesis.
# Uses horizontal bars sorted ascending (smallest at bottom).

# %% [markdown]
# ### 5a. Total Energy per Request by Config (Vertical Bar, 95% CI)

# %%
fig, ax = plt.subplots(figsize=(10, 7))

data_total = []
for cid in CONFIG_ORDER:
    vals = df[df["config_id"] == cid]["energy_total_j"].dropna().values
    m = vals.mean()
    se = sp_stats.sem(vals)
    ci = sp_stats.t.ppf(0.975, df=len(vals)-1) * se
    data_total.append({"config": cid, "label": CONFIG_LABELS[cid], "mean": m, "ci": ci})

bar_df = pd.DataFrame(data_total).sort_values("mean", ascending=True).reset_index(drop=True)
x_pos = np.arange(len(bar_df))
colors_total = [CONFIG_COLORS[cid] for cid in bar_df["config"]]

ax.bar(x_pos, bar_df["mean"], color=colors_total, alpha=0.85, width=0.7)
ax.errorbar(x_pos, bar_df["mean"], yerr=bar_df["ci"],
            fmt="none", color="black", capsize=4, linewidth=1.5, alpha=0.7)

for i, row in bar_df.iterrows():
    ax.text(i, row["mean"] + row["ci"] + 20,
            f"{row['mean']:.0f} J", ha="center", va="bottom", fontsize=9)

ax.set_xticks(x_pos)
ax.set_xticklabels(make_multiline_labels(bar_df["config"].tolist(), config["configs"]), ha="center", fontsize=9, rotation=0)
ax.set_ylabel("Mean Total Energy per Request (J)")
ax.set_title("Total Energy per Request by Configuration (95% CI)")
style_bar_ax(ax)

plt.tight_layout()
save_figure(fig, "total_energy_by_config")
plt.show()

# Print key values for thesis
c0_energy = df[df["config_id"] == "C0"]["energy_total_j"].mean()
c7_energy = df[df["config_id"] == "C7"]["energy_total_j"].mean()
print(f"\nKey values:")
print(f"  C0 mean energy: {c0_energy:.0f} J")
print(f"  C7 mean energy: {c7_energy:.0f} J")
print(f"  C7/C0 ratio: {c7_energy/c0_energy:.1f}x")

# Energy clusters
for cid in CONFIG_ORDER:
    e = df[df["config_id"] == cid]["energy_total_j"].mean()
    print(f"  {CONFIG_LABELS[cid]}: {e:.0f} J")

# %% [markdown]
# ### 5b. CPU vs GPU Energy Breakdown
#
# Computes per-session CPU and GPU totals from raw energy trace CSVs,
# then aggregates by config.

# %%
def load_cpu_gpu_totals():
    """Compute per-session CPU and GPU energy totals from raw trace CSVs."""
    cpu_files = ["cpu-node-embedding.csv", "cpu-node-vllm.csv", "cpu-node-milvus.csv"]
    gpu_files = ["gpu-node-embedding.csv", "gpu-node-vllm.csv", "gpu-node-milvus.csv"]

    cpu_total = None
    for f in cpu_files:
        raw = pd.read_csv(SCRIPT_DIR / f)
        deltas = raw.groupby("session_id")["cpu_energy_uj"].agg(
            lambda x: max((x.iloc[-1] - x.iloc[0]) * 1e-6, 0))
        cpu_total = deltas if cpu_total is None else cpu_total.add(deltas, fill_value=0)

    gpu_total = None
    for f in gpu_files:
        raw = pd.read_csv(SCRIPT_DIR / f)
        deltas = raw.groupby("session_id")["gpu_energy_mj"].agg(
            lambda x: max((x.iloc[-1] - x.iloc[0]) * 1e-3, 0))
        gpu_total = deltas if gpu_total is None else gpu_total.add(deltas, fill_value=0)

    return pd.DataFrame({"cpu_total_j": cpu_total, "gpu_total_j": gpu_total})


print("Loading raw CPU/GPU energy traces (6 files)...")
cpu_gpu = load_cpu_gpu_totals()
df_cg = df[["session_id", "config_id"]].merge(
    cpu_gpu, left_on="session_id", right_index=True, how="inner")
print(f"  Merged CPU/GPU data: {len(df_cg)} sessions")

# Aggregate per config
cg_means = df_cg.groupby("config_id")[["cpu_total_j", "gpu_total_j"]].mean().reindex(CONFIG_ORDER)
cg_means["total"] = cg_means.sum(axis=1)
cg_sorted = cg_means.sort_values("total", ascending=True)
sorted_configs_cg = cg_sorted.index.tolist()

fig, ax = plt.subplots(figsize=(10, 7))

x_pos = np.arange(len(sorted_configs_cg))
cpu_vals = cg_sorted["cpu_total_j"].values
gpu_vals = cg_sorted["gpu_total_j"].values

ax.bar(x_pos, cpu_vals, width=0.7, label="CPU",
       color=config["colors"]["devices"]["cpu"], alpha=0.85)
ax.bar(x_pos, gpu_vals, width=0.7, bottom=cpu_vals, label="GPU",
       color=config["colors"]["devices"]["gpu"], alpha=0.85)

# Percentage annotations
for i, cid in enumerate(sorted_configs_cg):
    total = cpu_vals[i] + gpu_vals[i]
    gpu_pct = gpu_vals[i] / total * 100 if total > 0 else 0
    ax.text(i, total + 20, f"{gpu_pct:.0f}%\nGPU", ha="center", va="bottom", fontsize=8)

ax.set_xticks(x_pos)
ax.set_xticklabels(make_multiline_labels(sorted_configs_cg, config["configs"]), ha="center", fontsize=9)
ax.set_ylabel("Mean Energy (J)")
ax.set_title("CPU vs GPU Energy Breakdown by Configuration")
ax.legend(loc="upper left")
style_bar_ax(ax)

plt.tight_layout()
save_figure(fig, "cpu_gpu_breakdown")
plt.show()

# Print CPU/GPU percentages
print("\nCPU/GPU split per config:")
for cid in CONFIG_ORDER:
    cpu = cg_means.loc[cid, "cpu_total_j"]
    gpu = cg_means.loc[cid, "gpu_total_j"]
    total = cpu + gpu
    print(f"  {CONFIG_LABELS[cid]}: CPU={cpu:.0f} J ({cpu/total*100:.0f}%), "
          f"GPU={gpu:.0f} J ({gpu/total*100:.0f}%)")

# %% [markdown]
# ### 5b-bis. CPU/GPU Energy Breakdown by Node
#
# Decomposes the CPU vs GPU split into its three infrastructure nodes:
# - **Embedding** (BGE-M3): handles embedding and cross-encoder reranking
# - **Milvus** (Vector DB): handles vector retrieval
# - **vLLM** (LLM): handles HyDE generation and final answer generation
#
# Each node reports CPU and GPU energy separately from raw trace CSVs.

# %%
def load_cpu_gpu_per_node():
    """Compute per-session CPU and GPU energy totals for each node separately."""
    node_map = {
        "embedding": ("cpu-node-embedding.csv", "gpu-node-embedding.csv"),
        "milvus": ("cpu-node-milvus.csv", "gpu-node-milvus.csv"),
        "vllm": ("cpu-node-vllm.csv", "gpu-node-vllm.csv"),
    }
    result = {}
    for node, (cpu_file, gpu_file) in node_map.items():
        raw_cpu = pd.read_csv(SCRIPT_DIR / cpu_file)
        cpu_deltas = raw_cpu.groupby("session_id")["cpu_energy_uj"].agg(
            lambda x: max((x.iloc[-1] - x.iloc[0]) * 1e-6, 0))
        result[f"cpu_{node}_j"] = cpu_deltas

        raw_gpu = pd.read_csv(SCRIPT_DIR / gpu_file)
        gpu_deltas = raw_gpu.groupby("session_id")["gpu_energy_mj"].agg(
            lambda x: max((x.iloc[-1] - x.iloc[0]) * 1e-3, 0))
        result[f"gpu_{node}_j"] = gpu_deltas

    return pd.DataFrame(result)


print("Loading per-node CPU/GPU energy traces...")
cpu_gpu_node = load_cpu_gpu_per_node()
df_cgn = df[["session_id", "config_id"]].merge(
    cpu_gpu_node, left_on="session_id", right_index=True, how="inner")
print(f"  Merged per-node CPU/GPU data: {len(df_cgn)} sessions")

# Aggregate per config
node_names_ordered = ["embedding", "milvus", "vllm"]
node_display = {"embedding": "Embedding (BGE-M3)", "milvus": "Milvus (Vector DB)", "vllm": "vLLM (LLM)"}
cgn_means = df_cgn.groupby("config_id")[[f"{dev}_{node}_j"
    for node in node_names_ordered for dev in ["cpu", "gpu"]]].mean().reindex(CONFIG_ORDER)

# --- 6-segment stacked bar ---
fig, ax = plt.subplots(figsize=(12, 7))

x_pos = np.arange(len(CONFIG_ORDER))
bottom = np.zeros(len(CONFIG_ORDER))

# Colors: CPU = lighter (alpha blend), GPU = full NODE_COLORS
node_color_keys = {"embedding": NODE_COLORS["embedding"],
                   "milvus": NODE_COLORS["milvus"],
                   "vllm": NODE_COLORS["llm"]}

def lighten_hex(hex_color, factor=0.5):
    """Blend hex color with white by factor (0=original, 1=white)."""
    r = int(hex_color[1:3], 16)
    g = int(hex_color[3:5], 16)
    b = int(hex_color[5:7], 16)
    r = int(r + (255 - r) * factor)
    g = int(g + (255 - g) * factor)
    b = int(b + (255 - b) * factor)
    return f"#{r:02x}{g:02x}{b:02x}"

for node in node_names_ordered:
    base_color = node_color_keys[node]
    cpu_color = lighten_hex(base_color, 0.5)
    gpu_color = base_color

    cpu_vals = cgn_means[f"cpu_{node}_j"].values
    gpu_vals = cgn_means[f"gpu_{node}_j"].values

    ax.bar(x_pos, cpu_vals, bottom=bottom, width=0.7,
           label=f"{node_display[node]} CPU", color=cpu_color, alpha=0.85)
    bottom += cpu_vals
    ax.bar(x_pos, gpu_vals, bottom=bottom, width=0.7,
           label=f"{node_display[node]} GPU", color=gpu_color, alpha=0.85)
    bottom += gpu_vals

ax.set_xticks(x_pos)
ax.set_xticklabels(ml_labels, ha="center", fontsize=9)
ax.set_ylabel("Mean Energy (J)")
ax.set_title("Energy by Node and Device Type (CPU/GPU)")
ax.legend(loc="upper left", fontsize=8, ncol=2)
style_bar_ax(ax)

plt.tight_layout()
save_figure(fig, "node_device_energy_breakdown")
plt.show()

# --- Faceted 1x3 panel: one per node (reduced configs for thesis) ---
cgn_means_reduced = cgn_means.reindex(CONFIG_REDUCED)
fig, axes = plt.subplots(1, 3, figsize=(18, 6))

DEVICE_COLORS = config["colors"]["devices"]
x_pos_r = np.arange(len(CONFIG_REDUCED))

for ax, node in zip(axes, node_names_ordered):
    cpu_means_r = cgn_means_reduced[f"cpu_{node}_j"].values
    gpu_means_r = cgn_means_reduced[f"gpu_{node}_j"].values

    ax.bar(x_pos_r, cpu_means_r, width=0.7, label="CPU",
           color=DEVICE_COLORS["cpu"], alpha=0.85)
    ax.bar(x_pos_r, gpu_means_r, width=0.7, bottom=cpu_means_r, label="GPU",
           color=DEVICE_COLORS["gpu"], alpha=0.85)

    # GPU% annotation
    for i in range(len(CONFIG_REDUCED)):
        total = cpu_means_r[i] + gpu_means_r[i]
        if total > 0:
            gpu_pct = gpu_means_r[i] / total * 100
            ax.text(i, total + total * 0.02, f"{gpu_pct:.0f}%",
                    ha="center", va="bottom", fontsize=7)

    ax.set_xticks(x_pos_r)
    ax.set_xticklabels(ml_labels_reduced, ha="center", fontsize=9)
    ax.set_ylabel("Mean Energy (J)")
    ax.set_title(f"{node_display[node]}")
    ax.legend(loc="upper left", fontsize=8)
    style_bar_ax(ax)

plt.suptitle("CPU/GPU Split by Infrastructure Node", fontweight="bold", y=1.02)
plt.tight_layout()
save_figure(fig, "node_device_faceted")
plt.show()

# --- Summary table ---
print("\n=== CPU/GPU Energy Breakdown per Node and Config ===\n")
header = f"{'Config':20s}"
for node in node_names_ordered:
    header += f" | {node_display[node]:>12s} CPU  GPU  GPU%"
print(header)
print("-" * len(header))

for cid in CONFIG_ORDER:
    row = f"{CONFIG_LABELS[cid]:20s}"
    for node in node_names_ordered:
        cpu = cgn_means.loc[cid, f"cpu_{node}_j"]
        gpu = cgn_means.loc[cid, f"gpu_{node}_j"]
        total = cpu + gpu
        gpu_pct = gpu / total * 100 if total > 0 else 0
        row += f" | {cpu:12.0f} {gpu:5.0f} {gpu_pct:5.0f}%"
    print(row)

# Node contribution summary
print("\nNode contribution to total energy (across all configs):")
for node in node_names_ordered:
    node_total = cgn_means[f"cpu_{node}_j"].mean() + cgn_means[f"gpu_{node}_j"].mean()
    grand_total = sum(cgn_means[f"cpu_{n}_j"].mean() + cgn_means[f"gpu_{n}_j"].mean()
                      for n in node_names_ordered)
    print(f"  {node_display[node]}: {node_total:.0f} J ({node_total / grand_total * 100:.1f}%)")

# %% [markdown]
# ### 5c. Energy per Token vs Latency Scatter (Per-Config Means + 95% CI)

# %%
fig, ax = plt.subplots(figsize=(10, 7))

for cid in CONFIG_ORDER:
    cdf = df[df["config_id"] == cid]
    ept_vals = cdf["energy_per_token"].dropna()
    lat_vals = cdf["total_time_ms"].dropna()

    ept_mean = ept_vals.mean()
    ept_ci = sp_stats.sem(ept_vals) * sp_stats.t.ppf(0.975, df=len(ept_vals)-1)
    lat_mean = lat_vals.mean()
    lat_ci = sp_stats.sem(lat_vals) * sp_stats.t.ppf(0.975, df=len(lat_vals)-1)

    ax.errorbar(lat_mean, ept_mean,
                xerr=lat_ci, yerr=ept_ci,
                fmt="o", color=CONFIG_COLORS[cid], markersize=10,
                capsize=4, linewidth=1.5, alpha=0.85,
                label=CONFIG_LABELS[cid])

ax.set_xlabel("Mean Total Response Time (ms)")
ax.set_ylabel("Mean Energy per Token (J/tok)")
ax.set_title("Energy Efficiency vs Latency by Configuration (95% CI)")
ax.legend(fontsize=8, loc="upper left")
ax.grid(alpha=0.3)

plt.tight_layout()
save_figure(fig, "energy_per_token_vs_latency")
plt.show()

# Print values
print("\nEnergy per token vs latency:")
for cid in CONFIG_ORDER:
    cdf = df[df["config_id"] == cid]
    print(f"  {CONFIG_LABELS[cid]}: {cdf['energy_per_token'].mean():.2f} J/tok, "
          f"{cdf['total_time_ms'].mean():.0f} ms")

# %% [markdown]
# ### 5d. Feature Latency Contribution — Delta from C0
#
# Per-config TTFT and total time delta from baseline C0.

# %%
baseline_ttft = df[df["config_id"] == "C0"]["ttft_ms"].mean()
baseline_total_time = df[df["config_id"] == "C0"]["total_time_ms"].mean()

other_configs = [c for c in CONFIG_ORDER if c != "C0"]
ttft_deltas = {c: df[df["config_id"] == c]["ttft_ms"].mean() - baseline_ttft
               for c in other_configs}
total_deltas = {c: df[df["config_id"] == c]["total_time_ms"].mean() - baseline_total_time
                for c in other_configs}

# TTFT delta only — vertical bars sorted ascending
sorted_ttft = sorted(other_configs, key=lambda c: ttft_deltas[c])
x_pos = np.arange(len(sorted_ttft))

fig, ax = plt.subplots(figsize=(10, 7))
ax.bar(x_pos, [ttft_deltas[c] for c in sorted_ttft],
       color=[CONFIG_COLORS[c] for c in sorted_ttft], alpha=0.85, width=0.7)
for i, c in enumerate(sorted_ttft):
    val = ttft_deltas[c]
    ax.text(i, val + 50, f"+{val:.0f} ms", ha="center", va="bottom", fontsize=8)
ax.set_xticks(x_pos)
ax.set_xticklabels(make_multiline_labels(sorted_ttft, config["configs"]), ha="center", fontsize=9)
ax.set_ylabel("ΔTTFT from C0 (ms)")
ax.set_title("TTFT Increase from Baseline (C0)")
ax.axhline(y=0, color="gray", linestyle="--", alpha=0.5)
style_bar_ax(ax)

plt.tight_layout()
save_figure(fig, "feature_latency_contribution")
plt.show()

# Print single-feature deltas
print("\nPer-feature latency contribution (single-feature configs vs C0):")
for feat, cid in [("+HyDE", "C1"), ("+Reranking", "C2"), ("+Hybrid", "C3")]:
    print(f"  {feat}: ΔTTFT={ttft_deltas[cid]:+.0f} ms, ΔTotal={total_deltas[cid]:+.0f} ms")

# Additivity check
sum_ttft = baseline_ttft + ttft_deltas["C1"] + ttft_deltas["C2"] + ttft_deltas["C3"]
c7_ttft = df[df["config_id"] == "C7"]["ttft_ms"].mean()
print(f"\n  Additivity check: C0 + HyDE + Rerank + Hybrid = {sum_ttft:.0f} ms vs C7 = {c7_ttft:.0f} ms")

# %% [markdown]
# ### 5d-bis. Feature Latency Contribution — Single-feature + C7 only
#
# Same delta plot but excluding C4, C5, C6 (two-feature combos).

# %%
exclude_configs = {"C0", "C4", "C5", "C6"}
reduced_configs = [c for c in CONFIG_ORDER if c not in exclude_configs]
sorted_reduced = sorted(reduced_configs, key=lambda c: ttft_deltas[c])
x_pos_r = np.arange(len(sorted_reduced))

fig, ax = plt.subplots(figsize=(8, 6))
ax.bar(x_pos_r, [ttft_deltas[c] for c in sorted_reduced],
       color=[CONFIG_COLORS[c] for c in sorted_reduced], alpha=0.85, width=0.7)
for i, c in enumerate(sorted_reduced):
    val = ttft_deltas[c]
    ax.text(i, val + 50, f"+{val:.0f} ms", ha="center", va="bottom", fontsize=8)
ax.set_xticks(x_pos_r)
ax.set_xticklabels(make_multiline_labels(sorted_reduced, config["configs"]), ha="center", fontsize=9)
ax.set_ylabel("ΔTTFT from C0 (ms)")
ax.set_title("TTFT Increase from Baseline (C0) — Single Features + C7")
ax.axhline(y=0, color="gray", linestyle="--", alpha=0.5)
style_bar_ax(ax)

plt.tight_layout()
save_figure(fig, "feature_latency_contribution_reduced")
plt.show()

# %% [markdown]
# ## 6. Energy-Latency Regression and Efficiency Metrics
#
# Formal regression analysis of the energy-latency relationship.
# Derived efficiency metrics: power draw (W), generation energy per token,
# TTFT energy fraction, retrieval vs generation energy split.

# %% [markdown]
# ### 6a. Derived Efficiency Metrics

# %%
df["power_draw_w"] = df["energy_total_j"] / (df["total_time_ms"] / 1000)
df["retrieval_energy_j"] = df["energy_total_j"] - df["energy_generation_stage_j"]
df["ttft_fraction"] = df["ttft_ms"] / df["total_time_ms"]
df["gen_energy_per_gen_token"] = df["energy_generation_stage_j"] / df["tokens_answer_tokens"]
df["retrieval_energy_per_ctx_token"] = df["retrieval_energy_j"] / df["tokens_context_tokens"]

derived_metrics = [
    ("power_draw_w", "Power Draw (W)"),
    ("energy_per_token", "Energy/Token (J/tok)"),
    ("retrieval_energy_j", "Retrieval Energy (J)"),
    ("ttft_fraction", "TTFT Fraction"),
    ("gen_energy_per_gen_token", "Gen Energy/Gen Token (J/tok)"),
    ("retrieval_energy_per_ctx_token", "Retr Energy/Ctx Token (J/tok)"),
]

print("=== Derived Efficiency Metrics (mean +/- std) ===\n")
for cid in CONFIG_ORDER:
    cdf = df[df["config_id"] == cid]
    print(f"  {CONFIG_LABELS[cid]}:")
    for col, label in derived_metrics:
        vals = cdf[col].dropna()
        print(f"    {label:35s}: {vals.mean():.2f} +/- {vals.std():.2f}")
    print()

# %% [markdown]
# ### 6b. OLS Regression: Energy ~ Latency (Global)

# %%
# Global regression: energy_total_j ~ total_time_ms
valid = df[["energy_total_j", "total_time_ms"]].dropna()
slope, intercept, r_value, p_value, std_err = sp_stats.linregress(
    valid["total_time_ms"], valid["energy_total_j"])

print("=== Global OLS Regression: Energy ~ Latency ===")
print(f"  Slope:     {slope:.3f} J/ms ({slope * 1000:.1f} J/s = {slope * 1000:.1f} W)")
print(f"  Intercept: {intercept:.1f} J")
print(f"  R-squared: {r_value**2:.4f}")
print(f"  Std error: {std_err:.4f}")
print(f"  p-value:   {p_value:.2e}")
print(f"\n  Interpretation: each extra ms costs {slope:.3f} J.")
print(f"  Average power implied by slope: {slope * 1000:.1f} W")

# %% [markdown]
# ### 6c. Scatter + Regression Lines (Global and Per-Config)

# %%
XLIM = 15_000  # ms

# Global regressions
valid_ept = df[["energy_per_token", "total_time_ms"]].dropna()
slope_ept, intercept_ept, r_ept, _, _ = sp_stats.linregress(
    valid_ept["total_time_ms"], valid_ept["energy_per_token"])

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 7))

panels = [
    (ax1, "energy_per_token", "Energy per Token (J/tok)", slope_ept, intercept_ept, r_ept),
    (ax2, "energy_total_j", "Total Energy (J)", slope, intercept, r_value),
]

print("\n=== Per-Config Regression: Energy ~ Latency ===")
for ax, y_col, ylabel, g_slope, g_int, g_r in panels:
    # Per-config scatter
    for cid in CONFIG_ORDER:
        cdf = df[df["config_id"] == cid]
        ax.scatter(cdf["total_time_ms"], cdf[y_col],
                   c=CONFIG_COLORS[cid], alpha=0.12, s=10, label=cid, rasterized=True)

    # Global regression line (no label — annotated separately)
    x_range = np.linspace(0, XLIM, 100)
    ax.plot(x_range, g_slope * x_range + g_int, "k--", linewidth=2)

    # R² annotation in lower-right corner
    ax.text(0.97, 0.05, f"OLS R² = {g_r**2:.3f}",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=9,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.8))

    # Per-config regression lines
    for cid in CONFIG_ORDER:
        cdf = df[df["config_id"] == cid][["total_time_ms", y_col]].dropna()
        s, i, r, p, se = sp_stats.linregress(cdf["total_time_ms"], cdf[y_col])
        x_c = np.linspace(cdf["total_time_ms"].min(), min(cdf["total_time_ms"].max(), XLIM), 50)
        ax.plot(x_c, s * x_c + i, color=CONFIG_COLORS[cid], linewidth=1.5, alpha=0.7)
        if y_col == "energy_total_j":
            print(f"  {CONFIG_LABELS[cid]:30s}: slope={s:.3f} J/ms ({s*1000:.0f} W), "
                  f"R²={r**2:.3f}")

    ax.set_xlim(0, XLIM)
    # Auto y-max from data within x range
    in_range = df[df["total_time_ms"] <= XLIM][y_col]
    ax.set_ylim(0, in_range.quantile(0.995) * 1.05)
    ax.set_xlabel("Total Response Time (ms)")
    ax.set_ylabel(ylabel)
    ax.set_box_aspect(1)
    ax.grid(alpha=0.3)

# Shared legend (config scatter only, from ax1 — skip regression lines)
handles, labels = ax1.get_legend_handles_labels()
fig.legend(handles[:len(CONFIG_ORDER)], labels[:len(CONFIG_ORDER)],
           fontsize=7, loc="upper center", ncol=8, bbox_to_anchor=(0.5, 1.01))

plt.tight_layout(rect=[0, 0, 1, 0.96])
save_figure(fig, "energy_latency_regression")
plt.show()

# %% [markdown]
# ### 6d. Residual Analysis — Which Configs Over/Under-Consume Energy for Their Latency

# %%
df["energy_residual"] = df["energy_total_j"] - (slope * df["total_time_ms"] + intercept)

residual_means = df.groupby("config_id")["energy_residual"].mean().reindex(CONFIG_ORDER)

fig, ax = plt.subplots(figsize=(10, 6))

bars = ax.bar(np.arange(len(CONFIG_ORDER)), residual_means.values,
              color=[CONFIG_COLORS[c] for c in CONFIG_ORDER], alpha=0.85, width=0.7)

for bar, val in zip(bars, residual_means.values):
    ax.text(bar.get_x() + bar.get_width() / 2, val + (5 if val >= 0 else -5),
            f"{val:+.0f} J", ha="center", va="bottom" if val >= 0 else "top", fontsize=9)

ax.set_xticks(np.arange(len(CONFIG_ORDER)))
ax.set_xticklabels(ml_labels, ha="center", fontsize=9)
ax.set_ylabel("Mean Residual (J)")
ax.set_title("Energy-Latency Residuals by Config\n(+) = more energy than predicted, (−) = less")
ax.axhline(y=0, color="gray", linestyle="--", alpha=0.5)
style_bar_ax(ax)

plt.tight_layout()
save_figure(fig, "energy_latency_residuals")
plt.show()

print("\nResidual analysis (positive = energy-wasteful for its speed):")
for cid in CONFIG_ORDER:
    print(f"  {CONFIG_LABELS[cid]:30s}: {residual_means[cid]:+.0f} J residual")

# %% [markdown]
# ### 6e. Power Draw by Config (Average Watts During Request)
#
# Power draw = energy / time. Normalizes for request duration, revealing
# instantaneous power consumption. HyDE configs draw more power (additional
# LLM inference maximizes GPU), reranking configs draw less (cross-encoder
# is less GPU-intensive than full LLM).

# %%
fig, ax = plt.subplots(figsize=(10, 7))

pw_data = []
for cid in CONFIG_ORDER:
    vals = df[df["config_id"] == cid]["power_draw_w"].dropna().values
    m = vals.mean()
    se = sp_stats.sem(vals)
    ci = sp_stats.t.ppf(0.975, df=len(vals) - 1) * se
    pw_data.append({"config": cid, "label": CONFIG_LABELS[cid], "mean": m, "ci": ci})

pw_df = pd.DataFrame(pw_data).sort_values("mean", ascending=True).reset_index(drop=True)
y_pos = np.arange(len(pw_df))
colors_pw = [CONFIG_COLORS[cid] for cid in pw_df["config"]]

ax.barh(y_pos, pw_df["mean"], color=colors_pw, alpha=0.85, height=0.7)
ax.errorbar(pw_df["mean"], y_pos, xerr=pw_df["ci"],
            fmt="none", color="black", capsize=4, linewidth=1.5, alpha=0.7)

for i, row in pw_df.iterrows():
    ax.text(row["mean"] + row["ci"] + 2, i,
            f"{row['mean']:.0f} W", va="center", fontsize=9)

ax.set_yticks(y_pos)
ax.set_yticklabels(pw_df["label"])
ax.set_xlabel("Mean Power Draw (W)")
ax.set_title("Average Power Draw per Request by Configuration (95% CI)")
ax.grid(axis="x", alpha=0.3)

plt.tight_layout()
save_figure(fig, "power_draw_by_config")
plt.show()

print("\nPower draw ranking:")
for _, row in pw_df.iterrows():
    print(f"  {row['label']:30s}: {row['mean']:.0f} W")

# %% [markdown]
# ### 6f. Retrieval vs Generation Energy Split

# %%
fig, ax = plt.subplots(figsize=(10, 6))

ret_means = df.groupby("config_id")["retrieval_energy_j"].mean().reindex(CONFIG_ORDER)
gen_means = df.groupby("config_id")["energy_generation_stage_j"].mean().reindex(CONFIG_ORDER)

x_pos = np.arange(len(CONFIG_ORDER))
ax.bar(x_pos, ret_means.values, width=0.7, label="Retrieval Phase",
       color=STAGE_COLORS["retrieval_db"], alpha=0.85)
ax.bar(x_pos, gen_means.values, width=0.7, bottom=ret_means.values,
       label="Generation Phase", color=STAGE_COLORS["generation"], alpha=0.85)

# Ratio annotation
for i, cid in enumerate(CONFIG_ORDER):
    total = ret_means[cid] + gen_means[cid]
    ret_pct = ret_means[cid] / total * 100 if total > 0 else 0
    ax.text(i, total + 10, f"{ret_pct:.0f}% ret", ha="center", va="bottom", fontsize=8)

ax.set_xticks(x_pos)
ax.set_xticklabels(ml_labels, ha="center", fontsize=9)
ax.set_ylabel("Mean Energy (J)")
ax.set_title("Retrieval vs Generation Energy Split by Config")
ax.legend(loc="upper left")
style_bar_ax(ax)

plt.tight_layout()
save_figure(fig, "retrieval_vs_generation_energy")
plt.show()

print("\nRetrieval vs generation energy:")
for cid in CONFIG_ORDER:
    total = ret_means[cid] + gen_means[cid]
    ret_pct = ret_means[cid] / total * 100 if total > 0 else 0
    print(f"  {CONFIG_LABELS[cid]:30s}: retrieval={ret_means[cid]:.0f} J ({ret_pct:.0f}%), "
          f"generation={gen_means[cid]:.0f} J ({100-ret_pct:.0f}%)")

# %% [markdown]
# ### 6g. Efficiency Metrics Correlation Matrix (Spearman)

# %%
eff_cols = ["energy_total_j", "total_time_ms", "ttft_ms", "power_draw_w",
            "energy_per_token", "gen_energy_per_gen_token", "ttft_fraction",
            "tokens_answer_tokens", "retrieval_energy_per_ctx_token"]
eff_labels = ["Energy (J)", "Latency (ms)", "TTFT (ms)", "Power (W)",
              "E/Token", "Gen E/Gen Tok", "TTFT Frac",
              "Ans Tokens", "Ret E/Ctx Tok"]

eff_corr = df[eff_cols].dropna().corr(method="spearman")
eff_corr.index = eff_labels
eff_corr.columns = eff_labels

mask = np.triu(np.ones_like(eff_corr, dtype=bool), k=1)

fig, ax = plt.subplots(figsize=(11, 9))
sns.heatmap(eff_corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
            vmin=-1, vmax=1, center=0, linewidths=0.5, linecolor="white",
            square=True, ax=ax)
ax.set_title("Efficiency Metrics Correlation Matrix (Spearman)")

plt.tight_layout()
plt.show()

# %% [markdown]
# ### 6h. Efficiency Metrics Scatter (Per-Config Means, 95% CI)
#
# 2x2 grid of key efficiency relationships:
# - Power draw vs energy per token
# - TTFT fraction vs energy per token
# - Power draw vs TTFT fraction
# - Gen energy/gen token vs total energy/token

# %%
scatter_pairs = [
    ("power_draw_w", "energy_per_token", "Power Draw (W)", "Energy per Token (J/tok)"),
    ("ttft_fraction", "energy_per_token", "TTFT Fraction", "Energy per Token (J/tok)"),
    ("power_draw_w", "ttft_fraction", "Power Draw (W)", "TTFT Fraction"),
    ("gen_energy_per_gen_token", "energy_per_token", "Gen E / Gen Token (J/tok)", "Total E / Token (J/tok)"),
]

fig, axes = plt.subplots(2, 2, figsize=(14, 11))
axes_flat = axes.flatten()

for ax, (xcol, ycol, xlabel, ylabel) in zip(axes_flat, scatter_pairs):
    for cid in CONFIG_ORDER:
        cdf = df[df["config_id"] == cid]
        xvals = cdf[xcol].dropna()
        yvals = cdf[ycol].dropna()

        xm = xvals.mean()
        xci = sp_stats.sem(xvals) * sp_stats.t.ppf(0.975, df=len(xvals) - 1)
        ym = yvals.mean()
        yci = sp_stats.sem(yvals) * sp_stats.t.ppf(0.975, df=len(yvals) - 1)

        ax.errorbar(xm, ym, xerr=xci, yerr=yci,
                    fmt="o", color=CONFIG_COLORS[cid], markersize=9,
                    capsize=3, linewidth=1.5, alpha=0.85,
                    label=CONFIG_LABELS[cid])

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=6, loc="best")
    ax.grid(alpha=0.3)

plt.suptitle("Efficiency Metrics: Per-Config Means (95% CI)", fontweight="bold", y=1.01)
plt.tight_layout()
save_figure(fig, "efficiency_metrics_scatter")
plt.show()

# %% [markdown]
# ### 6i. Summary

# %%
print("=" * 70)
print("ENERGY-LATENCY REGRESSION & EFFICIENCY SUMMARY")
print("=" * 70)
print(f"\nGlobal regression: Energy = {slope:.3f} * Latency + {intercept:.0f}")
print(f"  R-squared: {r_value**2:.4f}")
print(f"  Implied average power: {slope * 1000:.0f} W")
print(f"\nPower draw ranking (lowest to highest):")
for _, row in pw_df.iterrows():
    print(f"  {row['label']:30s}: {row['mean']:.0f} W")

# Config efficiency summary
print(f"\nConfig efficiency characterization:")
for cid in CONFIG_ORDER:
    cdf = df[df["config_id"] == cid]
    pw = cdf["power_draw_w"].mean()
    ept = cdf["energy_per_token"].mean()
    ttft_f = cdf["ttft_fraction"].mean()
    res = residual_means[cid]
    print(f"  {CONFIG_LABELS[cid]:30s}: power={pw:.0f}W, E/tok={ept:.2f}, "
          f"TTFT%={ttft_f:.1%}, residual={res:+.0f}J")

# %%
