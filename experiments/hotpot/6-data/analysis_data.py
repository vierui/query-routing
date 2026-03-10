# %% [markdown]
# # HotpotQA 6-Data: Aggregated Sessions Analysis
#
# Validates the performance+quality join and analyzes cross-metric relationships
# (RAGAS vs HotpotQA deterministic). 9,600 sessions (1,200 queries x 8 configs).
# Covers: data integrity, metric agreement, quality-energy Pareto, summary.

# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import yaml
from pathlib import Path
from scipy import stats as sp_stats

try:
    SCRIPT_DIR = Path(__file__).resolve().parent
except NameError:
    SCRIPT_DIR = Path.cwd()

DATA_PATH = SCRIPT_DIR / "../output/label/aggregated_sessions.parquet"
CONFIG_PATH = SCRIPT_DIR / "../config.yaml"

with open(CONFIG_PATH) as f:
    config = yaml.safe_load(f)

style = config["plotting"].get("style", "seaborn-v0_8-whitegrid")
try:
    plt.style.use(style)
except OSError:
    plt.style.use("default")

CONFIG_COLORS = config["colors"]["configs"]
CONFIG_ORDER = [f"C{i}" for i in range(8)]
CONFIG_LABELS = {cid: f"{cid} ({cdata['label']})" for cid, cdata in config["configs"].items()}
CONF_LEVEL = config["statistics"]["confidence_level"]

# Metric groups
RAGAS_METRICS = ["faithfulness", "factual_correctness",
                 "llm_context_precision_with_reference", "context_recall"]
RAGAS_LABELS = ["Faithfulness", "Factual Corr.", "Context Prec.", "Context Recall"]

HOTPOT_F1_METRICS = ["ans_f1", "sup_f1", "joint_f1"]
HOTPOT_F1_LABELS = ["Ans F1", "Sup F1", "Joint F1"]

ALL_METRICS = RAGAS_METRICS + HOTPOT_F1_METRICS
ALL_LABELS = RAGAS_LABELS + HOTPOT_F1_LABELS

df = pd.read_parquet(DATA_PATH)
print(f"Loaded {len(df)} rows, {df['query_id'].nunique()} queries, "
      f"configs: {sorted(df['config_id'].unique())}")
print(f"Columns: {len(df.columns)}")
print(f"Query types: {dict(df['query_type'].value_counts())}")

# %% [markdown]
# ## 1. Data Integrity
#
# Validate the join: session coverage, NaN patterns per config x metric.

# %%
n_queries = df["query_id"].nunique()
n_configs = df["config_id"].nunique()
expected = n_queries * n_configs

print(f"Queries:  {n_queries}")
print(f"Configs:  {n_configs}")
print(f"Expected: {expected}")
print(f"Actual:   {len(df)}")
print(f"Match:    {'YES' if len(df) == expected else 'NO — ' + str(expected - len(df)) + ' missing'}")

# NaN heatmap: config x metric
nan_matrix = pd.DataFrame(index=CONFIG_ORDER, columns=ALL_METRICS, dtype=float)
for cid in CONFIG_ORDER:
    cdf = df[df["config_id"] == cid]
    for m in ALL_METRICS:
        nan_matrix.loc[cid, m] = cdf[m].isna().sum()

nan_matrix = nan_matrix.astype(float)

fig, ax = plt.subplots(figsize=(10, 5))
sns.heatmap(nan_matrix, annot=True, fmt=".0f", cmap="YlOrRd", ax=ax,
            linewidths=0.5, cbar_kws={"label": "NaN count"})
ax.set_yticklabels([CONFIG_LABELS[c] for c in CONFIG_ORDER], rotation=0)
ax.set_xticklabels(ALL_LABELS, rotation=0, ha="center")
ax.set_title("NaN Counts: Config x Metric")
plt.tight_layout()
plt.show()

total_nan = nan_matrix.values.sum()
total_cells = len(CONFIG_ORDER) * len(ALL_METRICS) * (len(df) // n_configs)
print(f"\nTotal NaN cells: {total_nan:.0f}")
for m, label in zip(ALL_METRICS, ALL_LABELS):
    pct = df[m].isna().mean() * 100
    print(f"  {label:20s} NaN: {df[m].isna().sum():5d} ({pct:.2f}%)")

# %% [markdown]
# ## 2. RAGAS vs HotpotQA Agreement
#
# ### 2a. Scatter Matrix
# Each RAGAS metric vs each HotpotQA F1 metric, colored by config.

# %%
fig, axes = plt.subplots(len(RAGAS_METRICS), len(HOTPOT_F1_METRICS),
                          figsize=(14, 16))

for i, (rm, rl) in enumerate(zip(RAGAS_METRICS, RAGAS_LABELS)):
    for j, (hm, hl) in enumerate(zip(HOTPOT_F1_METRICS, HOTPOT_F1_LABELS)):
        ax = axes[i, j]
        for cid in CONFIG_ORDER:
            cdf = df[df["config_id"] == cid].dropna(subset=[rm, hm])
            ax.scatter(cdf[hm], cdf[rm], c=CONFIG_COLORS[cid],
                       alpha=0.15, s=8, label=cid, rasterized=True)

        # Spearman on full data
        valid = df[[rm, hm]].dropna()
        rho, pval = sp_stats.spearmanr(valid[hm], valid[rm])
        ax.annotate(f"ρ={rho:.2f}", xy=(0.05, 0.92), xycoords="axes fraction",
                    fontsize=9, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.8))

        if i == len(RAGAS_METRICS) - 1:
            ax.set_xlabel(hl)
        if j == 0:
            ax.set_ylabel(rl)
        ax.set_xlim(-0.05, 1.05)
        ax.set_ylim(-0.05, 1.05)
        ax.grid(alpha=0.3)

handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=8, fontsize=8,
           bbox_to_anchor=(0.5, 1.02))
fig.suptitle("RAGAS vs HotpotQA F1 Metrics (per session, colored by config)",
             y=1.05, fontsize=13)
plt.tight_layout()
plt.show()

# %% [markdown]
# ### 2b. Correlation Heatmap
# 7x7 Spearman correlation matrix (4 RAGAS + 3 HotpotQA F1), lower triangle.

# %%
corr_data = df[ALL_METRICS].dropna()
corr_matrix = corr_data.corr(method="spearman")

mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)

fig, ax = plt.subplots(figsize=(9, 7))
sns.heatmap(corr_matrix, mask=mask, annot=True, fmt=".2f", cmap="RdYlGn",
            vmin=-1, vmax=1, center=0, ax=ax, linewidths=0.5,
            xticklabels=ALL_LABELS, yticklabels=ALL_LABELS,
            cbar_kws={"label": "Spearman ρ"})
ax.set_title("Spearman Correlation: RAGAS vs HotpotQA Metrics")
plt.tight_layout()
plt.show()

# Print strongest and weakest
pairs = []
for i in range(len(ALL_METRICS)):
    for j in range(i + 1, len(ALL_METRICS)):
        pairs.append((ALL_LABELS[i], ALL_LABELS[j], corr_matrix.iloc[i, j]))
pairs.sort(key=lambda x: abs(x[2]), reverse=True)

print("Top-3 strongest correlations:")
for a, b, r in pairs[:3]:
    print(f"  {a} <-> {b}: ρ = {r:.3f}")
print("\nTop-3 weakest correlations:")
for a, b, r in pairs[-3:]:
    print(f"  {a} <-> {b}: ρ = {r:.3f}")

# %% [markdown]
# ## 3. Config Quality-Energy Pareto
#
# ### 3a. Single Pareto: Energy vs Factual Correctness

# %%
pareto_stats = []
for cid in CONFIG_ORDER:
    cdf = df[df["config_id"] == cid]
    energy = cdf["energy_total_j"].dropna()
    fc = cdf["factual_correctness"].dropna()
    n = min(len(energy), len(fc))
    se_e = energy.std() / np.sqrt(len(energy)) * sp_stats.t.ppf((1 + CONF_LEVEL) / 2, len(energy) - 1)
    se_fc = fc.std() / np.sqrt(len(fc)) * sp_stats.t.ppf((1 + CONF_LEVEL) / 2, len(fc) - 1)
    pareto_stats.append({
        "config_id": cid,
        "energy_mean": energy.mean(),
        "energy_ci": se_e,
        "fc_mean": fc.mean(),
        "fc_ci": se_fc,
    })
pareto_df = pd.DataFrame(pareto_stats)

# Find Pareto front (minimize energy, maximize fc)
pareto_front = []
for _, row in pareto_df.iterrows():
    dominated = False
    for _, other in pareto_df.iterrows():
        if (other["energy_mean"] <= row["energy_mean"] and
            other["fc_mean"] >= row["fc_mean"] and
            (other["energy_mean"] < row["energy_mean"] or other["fc_mean"] > row["fc_mean"])):
            dominated = True
            break
    if not dominated:
        pareto_front.append(row["config_id"])

fig, ax = plt.subplots(figsize=(9, 7))
for _, row in pareto_df.iterrows():
    cid = row["config_id"]
    color = CONFIG_COLORS[cid]
    marker = "D" if cid in pareto_front else "o"
    edgecolor = "black" if cid in pareto_front else "none"
    ax.errorbar(row["energy_mean"], row["fc_mean"],
                xerr=row["energy_ci"], yerr=row["fc_ci"],
                fmt=marker, color=color, markersize=10, capsize=4,
                markeredgecolor=edgecolor, markeredgewidth=1.5,
                ecolor=color, alpha=0.8)
    ax.annotate(CONFIG_LABELS[cid], (row["energy_mean"], row["fc_mean"]),
                textcoords="offset points", xytext=(8, 6), fontsize=8)

# Draw Pareto frontier line
front_df = pareto_df[pareto_df["config_id"].isin(pareto_front)].sort_values("energy_mean")
ax.plot(front_df["energy_mean"], front_df["fc_mean"], "--", color="gray", alpha=0.5,
        linewidth=1, label="Pareto frontier")

ax.set_xlabel("Mean Energy (J)")
ax.set_ylabel("Mean Factual Correctness")
ax.set_title("Quality-Energy Pareto (diamond = non-dominated)")
ax.grid(alpha=0.3)
ax.legend(loc="lower right", fontsize=8)
plt.tight_layout()
plt.show()

print(f"Pareto-optimal configs: {pareto_front}")

# %% [markdown]
# ### 3b. Multi-objective Pareto
# 4 quality metrics vs energy, Pareto-dominated in gray.

# %%
quality_metrics = ["factual_correctness", "faithfulness", "ans_f1", "context_recall"]
quality_labels = ["Factual Corr.", "Faithfulness", "Ans F1", "Context Recall"]

fig, axes = plt.subplots(2, 2, figsize=(14, 11))

for idx, (qm, ql) in enumerate(zip(quality_metrics, quality_labels)):
    ax = axes[idx // 2][idx % 2]

    # Per-config means
    stats = []
    for cid in CONFIG_ORDER:
        cdf = df[df["config_id"] == cid]
        energy = cdf["energy_total_j"].dropna()
        quality = cdf[qm].dropna()
        se_e = energy.std() / np.sqrt(len(energy)) * sp_stats.t.ppf((1 + CONF_LEVEL) / 2, max(len(energy) - 1, 1))
        se_q = quality.std() / np.sqrt(len(quality)) * sp_stats.t.ppf((1 + CONF_LEVEL) / 2, max(len(quality) - 1, 1))
        stats.append({
            "config_id": cid,
            "energy_mean": energy.mean(),
            "energy_ci": se_e,
            "q_mean": quality.mean(),
            "q_ci": se_q,
        })
    sdf = pd.DataFrame(stats)

    # Pareto front for this metric
    front = []
    for _, row in sdf.iterrows():
        dominated = False
        for _, other in sdf.iterrows():
            if (other["energy_mean"] <= row["energy_mean"] and
                other["q_mean"] >= row["q_mean"] and
                (other["energy_mean"] < row["energy_mean"] or other["q_mean"] > row["q_mean"])):
                dominated = True
                break
        if not dominated:
            front.append(row["config_id"])

    for _, row in sdf.iterrows():
        cid = row["config_id"]
        color = CONFIG_COLORS[cid] if cid in front else "#cccccc"
        marker = "D" if cid in front else "o"
        alpha = 0.9 if cid in front else 0.5
        ax.errorbar(row["energy_mean"], row["q_mean"],
                    xerr=row["energy_ci"], yerr=row["q_ci"],
                    fmt=marker, color=color, markersize=9, capsize=3,
                    ecolor=color, alpha=alpha, markeredgecolor="black" if cid in front else "gray",
                    markeredgewidth=1 if cid in front else 0.5)
        if cid in front:
            ax.annotate(cid, (row["energy_mean"], row["q_mean"]),
                        textcoords="offset points", xytext=(6, 5), fontsize=8)

    # Frontier line
    front_df = sdf[sdf["config_id"].isin(front)].sort_values("energy_mean")
    ax.plot(front_df["energy_mean"], front_df["q_mean"], "--", color="gray",
            alpha=0.4, linewidth=1)

    ax.set_xlabel("Mean Energy (J)")
    ax.set_ylabel(f"Mean {ql}")
    ax.set_title(f"Energy vs {ql}")
    ax.grid(alpha=0.3)

fig.suptitle("Multi-Objective Pareto: Energy vs Quality Metrics\n(colored = non-dominated, gray = dominated)",
             fontsize=13)
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 4. Summary Table
#
# Per-config mean +/- std for energy and key quality metrics, sorted by energy.

# %%
summary_rows = []
for cid in CONFIG_ORDER:
    cdf = df[df["config_id"] == cid]
    row = {"Config": CONFIG_LABELS[cid]}
    energy = cdf["energy_total_j"].dropna()
    row["Energy (J)"] = f"{energy.mean():.1f} +/- {energy.std():.1f}"
    for m, label in zip(ALL_METRICS, ALL_LABELS):
        vals = cdf[m].dropna()
        row[label] = f"{vals.mean():.3f} +/- {vals.std():.3f}"
    summary_rows.append(row)

summary_df = pd.DataFrame(summary_rows)
# Mark Pareto-optimal
summary_df["Config"] = summary_df["Config"].apply(
    lambda x: f"* {x}" if any(cid in x for cid in pareto_front) else f"  {x}")

print("Summary (mean +/- std). * = Pareto-optimal (energy vs factual_correctness)\n")
print(summary_df.to_string(index=False))
