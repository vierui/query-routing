# %% [markdown]
# # HotpotQA 5-Label: Routing Label Analysis
#
# Analyzes the routing labels produced by `create_labels.py`.
# 1,199 labeled queries (default thresholds: fc>=0.7, faith>=0.7).
# Covers: label distribution, threshold sensitivity, energy savings,
# pass/fail analysis, feature-label relationships, summary dashboard.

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

LABEL_DIR = SCRIPT_DIR.parent / "output" / "label"
CONFIG_PATH = SCRIPT_DIR.parent / "config.yaml"
if not LABEL_DIR.exists():
    LABEL_DIR = SCRIPT_DIR / "src/lkc-llm/scripts/experiments/hotpot/output/label"
    CONFIG_PATH = SCRIPT_DIR / "src/lkc-llm/scripts/experiments/hotpot/config.yaml"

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

PLOTS_DIR = SCRIPT_DIR / "output" / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)
CSV_DIR = SCRIPT_DIR / "output"


def save_figure(fig, name, dpi=300):
    path = PLOTS_DIR / f"{name}.png"
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    print(f"  Saved: {path}")


def style_bar_ax(ax):
    """Apply bar chart template: frameless, thin black bottom spine, horizontal grid only."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_edgecolor("black")
    ax.spines["bottom"].set_linewidth(0.8)
    ax.yaxis.grid(True, alpha=0.3)
    ax.xaxis.grid(False)


def style_barh_ax(ax):
    """Apply horizontal bar chart template: frameless, bold left spine, no grid."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.spines["left"].set_edgecolor("black")
    ax.spines["left"].set_linewidth(0.8)
    ax.xaxis.grid(False)
    ax.yaxis.grid(False)


# HotpotQA query type colors
QT_COLORS = {"bridge": "#e74c3c", "comparison": "#3498db"}

# Feature groups (decision-time)
TEXT_FEATURES = ["q_len_tokens", "q_len_chars", "num_sentences"]
NLP_FEATURES = ["q_ner_count", "q_ner_type_diversity", "q_np_count",
                "q_content_word_ratio", "constraint_count"]
EMB_FEATURES = ["q_emb_norm", "q_emb_top1_sim_to_centroid",
                "q_emb_top2_sim_to_centroid", "q_emb_sim_gap_top1_top2"]
BOOL_FEATURES = ["q_is_definition", "q_is_list_request", "q_has_logical_operator",
                 "q_has_date_entity", "q_has_number_entity", "has_math", "has_code",
                 "reasoning_marker", "q_multi_entity"]
NUMERIC_FEATURES = TEXT_FEATURES + NLP_FEATURES + EMB_FEATURES

# Load data
labels = pd.read_parquet(LABEL_DIR / "labels.parquet")
sensitivity = pd.read_csv(LABEL_DIR / "threshold_sensitivity.csv")
threshold_labels = pd.read_parquet(LABEL_DIR / "threshold_labels.parquet")
features_dec = pd.read_parquet(LABEL_DIR / "features_decision.parquet")
features_oracle = pd.read_parquet(LABEL_DIR / "features_oracle.parquet")

print(f"Labels: {len(labels)} queries")
print(f"Threshold sensitivity: {len(sensitivity)} combos")
print(f"Threshold labels: {len(threshold_labels)} rows")
print(f"Decision features: {len(features_dec)} rows, {len(features_dec.columns)} cols")
print(f"Oracle features: {len(features_oracle)} rows, {len(features_oracle.columns)} cols")
print(f"Query types: {dict(labels['query_type'].value_counts())}")

# %% [markdown]
# ## 1. Label Distribution
#
# ### 1a. Config Selection Frequency
# Which configs are selected as optimal (cheapest passing) at default thresholds.

# %%
label_counts = labels["label_config_id"].value_counts().reindex(CONFIG_ORDER, fill_value=0)
label_pct = label_counts / len(labels) * 100

# Sort ascending for horizontal bar
sorted_idx = label_pct.sort_values().index

fig, ax = plt.subplots(figsize=(10, 6))
bars = ax.barh(
    [CONFIG_LABELS[c] for c in sorted_idx],
    label_pct[sorted_idx],
    color=[CONFIG_COLORS[c] for c in sorted_idx],
    edgecolor="white", linewidth=0.5
)
for bar, cid in zip(bars, sorted_idx):
    count = label_counts[cid]
    pct = label_pct[cid]
    ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
            f"{count} ({pct:.1f}%)", va="center", fontsize=9)

ax.set_xlabel("% of Queries")
ax.set_title("Label Distribution (Default Thresholds: fc≥0.7, faith≥0.7)")
style_barh_ax(ax)
plt.tight_layout()
save_figure(fig, "label_distribution")
plt.show()

dominant = label_counts.idxmax()
print(f"Dominant label: {dominant} ({CONFIG_LABELS[dominant]}) — "
      f"{label_counts[dominant]} queries ({label_pct[dominant]:.1f}%)")

# %% [markdown]
# ### 1b. Label Quality
# How many queries have all 8 configs evaluated (COMPLETE), 2-7 (PARTIAL), or 1 (SINGLE).

# %%
quality_counts = labels["label_quality"].value_counts()

fig, ax = plt.subplots(figsize=(6, 6))
colors = {"complete": "#2ecc71", "partial": "#f39c12", "single": "#e74c3c"}
wedges, texts, autotexts = ax.pie(
    quality_counts.values,
    labels=[f"{k.upper()}\n({v})" for k, v in quality_counts.items()],
    colors=[colors.get(k, "#95a5a6") for k in quality_counts.index],
    autopct="%1.1f%%", pctdistance=0.7, startangle=90
)
for t in autotexts:
    t.set_fontsize(10)
    t.set_fontweight("bold")
ax.set_title("Label Quality Distribution")
plt.tight_layout()
save_figure(fig, "label_quality")
plt.show()

for k, v in quality_counts.items():
    print(f"  {k.upper():10s}: {v} ({v / len(labels) * 100:.1f}%)")

# %% [markdown]
# ## 2. Threshold Sensitivity
#
# ### 2a. Pass Rate Heatmap
# % of queries with at least one passing config, across the 7x5 threshold grid.

# %%
tau_steps = [0.6, 0.7, 0.8, 0.9, 1.0]
sens_filtered = sensitivity[
    sensitivity["tau_primary"].isin(tau_steps) & sensitivity["tau_secondary"].isin(tau_steps)
]
pivot_pass = sens_filtered.pivot(index="tau_primary", columns="tau_secondary", values="pct_pass")

fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(pivot_pass, annot=True, fmt=".1f", cmap="RdYlGn", ax=ax,
            linewidths=0.5, cbar_kws={"label": "% queries passing"})
ax.set_xlabel("τ_secondary (faithfulness)")
ax.set_ylabel("τ_primary (factual_correctness)")
ax.set_title("% Queries with ≥1 Passing Config")
ax.invert_yaxis()
plt.tight_layout()
save_figure(fig, "threshold_pass_rate")
plt.show()

# %% [markdown]
# ### 2b. Energy Savings Heatmap
# Energy savings vs C7 (%) across the threshold grid.

# %%
tau_steps = [0.6, 0.7, 0.8, 0.9, 1.0]
sens_filtered = sensitivity[
    sensitivity["tau_primary"].isin(tau_steps) & sensitivity["tau_secondary"].isin(tau_steps)
]
pivot_energy = sens_filtered.pivot(index="tau_primary", columns="tau_secondary",
                                    values="energy_savings_vs_c7_pct")

fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(pivot_energy, annot=True, fmt=".1f", cmap="YlGn", ax=ax,
            linewidths=0.5, cbar_kws={"label": "Energy savings vs C7 (%)"})
ax.set_xlabel("τ_secondary (faithfulness)")
ax.set_ylabel("τ_primary (factual_correctness)")
ax.set_title("Energy Savings vs C7 (%) by Threshold")
ax.invert_yaxis()
plt.tight_layout()
save_figure(fig, "threshold_energy_savings")
plt.show()

# %% [markdown]
# ### 2c. Label Distribution Shift
# How label distribution changes across top-5 threshold combos by energy savings.

# %%
symmetric_pairs = [(1.0, 1.0), (0.9, 0.9), (0.8, 0.8), (0.7, 0.7), (0.6, 0.6)]
sym_rows = []
for tp, ts in symmetric_pairs:
    match = sensitivity[(sensitivity["tau_primary"] == tp) & (sensitivity["tau_secondary"] == ts)]
    if not match.empty:
        sym_rows.append(match.iloc[0])
sym_df = pd.DataFrame(sym_rows)

fig, ax = plt.subplots(figsize=(12, 5))

bar_labels = []
for idx, (_, row) in enumerate(sym_df.iterrows()):
    tau_p, tau_s = row["tau_primary"], row["tau_secondary"]
    bar_labels.append(f"τp={tau_p:.1f}\nτs={tau_s:.1f}")

    left = 0
    for cid in CONFIG_ORDER:
        pct = row[f"label_{cid}_pct"]
        ax.barh(idx, pct, left=left, color=CONFIG_COLORS[cid], edgecolor="white",
                linewidth=0.5, height=0.7)
        if pct > 4:
            ax.text(left + pct / 2, idx, f"{pct:.0f}%", ha="center", va="center",
                    fontsize=7, fontweight="bold")
        left += pct

ax.set_yticks(range(len(bar_labels)))
ax.set_yticklabels(bar_labels)
ax.set_xlabel("% of Queries")
ax.set_title("Label Distribution at Symmetric Threshold Pairs (strict → lenient)")
style_barh_ax(ax)

# Legend
handles = [plt.Rectangle((0, 0), 1, 1, fc=CONFIG_COLORS[c]) for c in CONFIG_ORDER]
ax.legend(handles, [CONFIG_LABELS[c] for c in CONFIG_ORDER],
          loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=4, fontsize=8)
plt.tight_layout()
save_figure(fig, "threshold_label_shift")
plt.show()

# %% [markdown]
# ## 3. Energy Savings Analysis
#
# ### 3a. Per-Query Energy Savings Distribution

# %%
savings = labels["energy_savings_pct"].dropna()

fig, ax = plt.subplots(figsize=(10, 5))
ax.hist(savings, bins=40, color="#3498db", edgecolor="black", alpha=0.8)
ax.axvline(savings.mean(), color="#e74c3c", linestyle="--", linewidth=2,
           label=f"Mean: {savings.mean():.1f}%")
ax.axvline(savings.median(), color="#f39c12", linestyle=":", linewidth=2,
           label=f"Median: {savings.median():.1f}%")
ax.set_xlabel("Energy Savings vs C7 (%)")
ax.set_ylabel("Number of Queries")
ax.legend()
ax.set_xlim(-100, 100)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["left"].set_visible(False)
ax.spines["bottom"].set_edgecolor("black")
ax.spines["bottom"].set_linewidth(0.8)
ax.xaxis.grid(False)
ax.yaxis.grid(True, alpha=0.3)
plt.tight_layout()
save_figure(fig, "energy_savings_histogram")
plt.show()

print(f"Energy savings stats:")
print(f"  Mean:   {savings.mean():.1f}%")
print(f"  Median: {savings.median():.1f}%")
print(f"  Std:    {savings.std():.1f}%")
print(f"  >0%:    {(savings > 0).sum()} queries ({(savings > 0).mean() * 100:.1f}%)")
print(f"  =0%:    {(savings == 0).sum()} queries ({(savings == 0).mean() * 100:.1f}%)")

# %% [markdown]
# ### 3b. Energy Savings by Query Type

# %%
fig, ax = plt.subplots(figsize=(8, 4))

qt_stats = []
for qt in ["bridge", "comparison"]:
    vals = labels[labels["query_type"] == qt]["energy_savings_pct"].dropna()
    n = len(vals)
    mean = vals.mean()
    se = vals.std() / np.sqrt(n) * sp_stats.t.ppf((1 + CONF_LEVEL) / 2, n - 1)
    qt_stats.append({"query_type": qt, "mean": mean, "ci": se, "n": n})

qt_df = pd.DataFrame(qt_stats)

bars = ax.barh(
    qt_df["query_type"].str.capitalize(),
    qt_df["mean"],
    xerr=qt_df["ci"],
    color=[QT_COLORS[qt] for qt in qt_df["query_type"]],
    edgecolor="white", capsize=5, height=0.5
)
for bar, row in zip(bars, qt_df.itertuples()):
    ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height() / 2,
            f"{row.mean:.1f}%", va="center", fontsize=9)

ax.set_xlabel("Energy Savings vs C7 (%)")
ax.set_title("Energy Savings by Query Type")
style_barh_ax(ax)
plt.tight_layout()
save_figure(fig, "energy_savings_by_query_type")
plt.show()

# %% [markdown]
# ### 3c. CDF of Energy Savings

# %%
sorted_savings = np.sort(savings)
cdf = np.arange(1, len(sorted_savings) + 1) / len(sorted_savings)

fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(sorted_savings, cdf, color="#3498db", linewidth=2)

for pct in [0.25, 0.50, 0.75]:
    val = np.percentile(savings, pct * 100)
    ax.axhline(pct, color="gray", linestyle=":", alpha=0.4)
    ax.axvline(val, color="gray", linestyle=":", alpha=0.4)
    ax.plot(val, pct, "o", color="#e74c3c", markersize=6)
    ax.annotate(f"P{int(pct*100)}={val:.1f}%", (val, pct),
                textcoords="offset points", xytext=(8, 5), fontsize=9)

ax.set_xlabel("Energy Savings vs C7 (%)")
ax.set_ylabel("Cumulative Proportion")
ax.set_title("CDF of Per-Query Energy Savings")
ax.xaxis.grid(False)
ax.yaxis.grid(False)
for spine in ax.spines.values():
    spine.set_visible(True)
    spine.set_edgecolor("black")
    spine.set_linewidth(0.8)
plt.tight_layout()
save_figure(fig, "energy_savings_cdf")
plt.show()

# %% [markdown]
# ## 4. Pass/Fail Analysis
#
# ### 4a. Number of Passing Configs per Query

# %%
pass_dist = labels["num_passing"].value_counts().sort_index()

fig, ax = plt.subplots(figsize=(10, 5))
bar_colors = ["#e74c3c" if x == 0 else "#3498db" for x in pass_dist.index]
bars = ax.bar(pass_dist.index, pass_dist.values, color=bar_colors,
              edgecolor="white", alpha=0.8)
for bar in bars:
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width() / 2, height + 5,
            f"{int(height)}", ha="center", fontsize=9)

ax.set_xlabel("Number of Passing Configs (out of 8)")
ax.set_ylabel("Number of Queries")
ax.set_title("Distribution of Passing Config Count per Query")
ax.set_xticks(range(0, 9))
style_bar_ax(ax)
plt.tight_layout()
save_figure(fig, "passing_configs_distribution")
plt.show()

print(f"Mean passing configs: {labels['num_passing'].mean():.1f}")
print(f"Zero passing: {(labels['num_passing'] == 0).sum()} queries "
      f"({(labels['num_passing'] == 0).mean() * 100:.1f}%)")
print(f"All 8 passing: {(labels['num_passing'] == 8).sum()} queries "
      f"({(labels['num_passing'] == 8).mean() * 100:.1f}%)")

# %% [markdown]
# ### 4b. Config Pass Rate vs Selection Rate Heatmap
# Row = config, columns = pass rate (% of queries where this config passes)
# and selected rate (% of queries where this config is the label).

# %%
# Load aggregated sessions for pass rates
agg = pd.read_parquet(LABEL_DIR / "aggregated_sessions.parquet")
agg_valid = agg[agg["factual_correctness"].notna() & agg["faithfulness"].notna()]
agg_valid = agg_valid.copy()
agg_valid["passes"] = (agg_valid["factual_correctness"] >= 0.7) & (agg_valid["faithfulness"] >= 0.7)

pass_rate = {}
for cid in CONFIG_ORDER:
    cdf = agg_valid[agg_valid["config_id"] == cid]
    pass_rate[cid] = cdf["passes"].mean() * 100

select_rate = (labels["label_config_id"].value_counts(normalize=True) * 100).reindex(
    CONFIG_ORDER, fill_value=0)

rate_df = pd.DataFrame({
    "Pass Rate (%)": [pass_rate[c] for c in CONFIG_ORDER],
    "Selected Rate (%)": [select_rate[c] for c in CONFIG_ORDER],
}, index=[CONFIG_LABELS[c] for c in CONFIG_ORDER])

fig, ax = plt.subplots(figsize=(7, 6))
sns.heatmap(rate_df, annot=True, fmt=".1f", cmap="RdYlGn", ax=ax,
            linewidths=0.5, cbar_kws={"label": "%"})
ax.set_title("Config Pass Rate vs Selection Rate")
plt.tight_layout()
save_figure(fig, "pass_vs_select_rate")
plt.show()

print("\nPass rate → selection rate gap:")
for cid in CONFIG_ORDER:
    pr = pass_rate[cid]
    sr = select_rate[cid]
    print(f"  {CONFIG_LABELS[cid]:30s}  pass={pr:.1f}%  selected={sr:.1f}%  gap={sr-pr:+.1f}pp")

# %% [markdown]
# ### 4c. Pass Counts by Query Type

# %%
fig, ax = plt.subplots(figsize=(8, 5))

for qt in ["bridge", "comparison"]:
    qt_labels = labels[labels["query_type"] == qt]
    pass_counts = qt_labels["num_passing"].value_counts().sort_index()
    pass_counts = pass_counts.reindex(range(0, 9), fill_value=0)
    offset = -0.2 if qt == "bridge" else 0.2
    ax.bar(pass_counts.index + offset, pass_counts.values, width=0.35,
           color=QT_COLORS[qt], label=qt.capitalize(), edgecolor="white", alpha=0.8)

ax.set_xlabel("Number of Passing Configs")
ax.set_ylabel("Number of Queries")
ax.set_title("Passing Config Count by Query Type")
ax.set_xticks(range(0, 9))
ax.legend()
style_bar_ax(ax)
plt.tight_layout()
save_figure(fig, "passing_by_query_type")
plt.show()

for qt in ["bridge", "comparison"]:
    vals = labels[labels["query_type"] == qt]["num_passing"]
    print(f"  {qt.capitalize():12s}: mean={vals.mean():.1f}, median={vals.median():.0f}")

# %% [markdown]
# ## 5. Feature-Label Relationships
#
# ### 5a. Chi-Square Tests (Boolean Features)
# Independence test between each boolean feature and label_config_id.

# %%
available_bool = [f for f in BOOL_FEATURES if f in features_dec.columns]

chi2_results = []
for feat in available_bool:
    ct = pd.crosstab(features_dec[feat], features_dec["label_config_id"])
    if ct.shape[0] >= 2 and ct.shape[1] >= 2:
        chi2, pval, dof, _ = sp_stats.chi2_contingency(ct)
        n = ct.values.sum()
        cramers_v = np.sqrt(chi2 / (n * (min(ct.shape) - 1)))
        chi2_results.append({"feature": feat, "chi2": chi2, "p_value": pval,
                             "cramers_v": cramers_v, "dof": dof})

chi2_df = pd.DataFrame(chi2_results).sort_values("chi2", ascending=True)

fig, ax = plt.subplots(figsize=(10, max(5, len(chi2_df) * 0.5)))
colors = ["#e74c3c" if p < 0.05 else "#95a5a6" for p in chi2_df["p_value"]]
ax.barh(chi2_df["feature"], chi2_df["chi2"], color=colors, edgecolor="white")
for i, row in chi2_df.iterrows():
    ax.text(row["chi2"] + 0.3, list(chi2_df["feature"]).index(row["feature"]),
            f"V={row['cramers_v']:.3f} (p={row['p_value']:.3f})",
            va="center", fontsize=8)

ax.set_xlabel("Chi-Square Statistic")
ax.set_title("Boolean Feature Independence from Label (red = p<0.05)")
style_barh_ax(ax)
plt.tight_layout()
save_figure(fig, "chi2_boolean_features")
plt.show()

chi2_df.to_csv(CSV_DIR / "chi2_results.csv", index=False)
print(f"  Saved: {CSV_DIR / 'chi2_results.csv'}")

print("Top-5 most associated boolean features:")
for _, row in chi2_df.nlargest(5, "chi2").iterrows():
    print(f"  {row['feature']:30s}  χ²={row['chi2']:.1f}  V={row['cramers_v']:.3f}  p={row['p_value']:.4f}")

# %% [markdown]
# ### 5b. Kruskal-Wallis Tests (Numeric Features)
# Non-parametric test: does this feature differ across label groups?

# %%
available_num = [f for f in NUMERIC_FEATURES if f in features_dec.columns]

kw_results = []
for feat in available_num:
    groups = [g[feat].dropna().values for _, g in features_dec.groupby("label_config_id")]
    groups = [g for g in groups if len(g) >= 5]
    if len(groups) >= 2:
        h_stat, pval = sp_stats.kruskal(*groups)
        # Effect size: eta-squared approximation
        n = sum(len(g) for g in groups)
        k = len(groups)
        eta2 = (h_stat - k + 1) / (n - k)
        kw_results.append({"feature": feat, "H": h_stat, "p_value": pval,
                           "eta2": max(eta2, 0), "n_groups": k})

kw_df = pd.DataFrame(kw_results).sort_values("H", ascending=True)

fig, ax = plt.subplots(figsize=(10, max(5, len(kw_df) * 0.45)))
colors = ["#e74c3c" if p < 0.05 else "#95a5a6" for p in kw_df["p_value"]]
ax.barh(kw_df["feature"], kw_df["H"], color=colors, edgecolor="white")
for idx_pos, (_, row) in enumerate(kw_df.iterrows()):
    ax.text(row["H"] + 0.3, idx_pos,
            f"η²={row['eta2']:.3f} (p={row['p_value']:.3f})",
            va="center", fontsize=8)

ax.set_xlabel("Kruskal-Wallis H Statistic")
ax.set_title("Numeric Feature Discrimination Across Labels (red = p<0.05)")
style_barh_ax(ax)
plt.tight_layout()
save_figure(fig, "kruskal_wallis_numeric")
plt.show()

kw_df.to_csv(CSV_DIR / "kruskal_wallis_results.csv", index=False)
print(f"  Saved: {CSV_DIR / 'kruskal_wallis_results.csv'}")

print("Top-5 most discriminative numeric features:")
for _, row in kw_df.nlargest(5, "H").iterrows():
    print(f"  {row['feature']:35s}  H={row['H']:.1f}  η²={row['eta2']:.3f}  p={row['p_value']:.4f}")

# %% [markdown]
# ### 5c. Boxplots for Top Discriminative Features
# Top-6 numeric features by Kruskal-Wallis H, grouped by top-4 most frequent labels.

# %%
top6_feats = kw_df.nlargest(6, "H")["feature"].tolist()
top4_labels = labels["label_config_id"].value_counts().head(4).index.tolist()

plot_df = features_dec[features_dec["label_config_id"].isin(top4_labels)].copy()

fig, axes = plt.subplots(2, 3, figsize=(16, 10))
for idx, feat in enumerate(top6_feats):
    ax = axes[idx // 3][idx % 3]
    data = []
    positions = []
    colors_list = []
    tick_labels = []

    for i, cid in enumerate(top4_labels):
        vals = plot_df[plot_df["label_config_id"] == cid][feat].dropna()
        data.append(vals)
        positions.append(i)
        colors_list.append(CONFIG_COLORS[cid])
        tick_labels.append(cid)

    bp = ax.boxplot(data, positions=positions, widths=0.6, showfliers=False,
                    patch_artist=True)
    for patch, color in zip(bp["boxes"], colors_list):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    ax.set_xticks(positions)
    ax.set_xticklabels(tick_labels)
    ax.set_title(feat, fontsize=10)
    ax.grid(axis="y", alpha=0.3)

fig.suptitle(f"Top-6 Discriminative Features by Label (top-4 labels: {', '.join(top4_labels)})",
             fontsize=12)
plt.tight_layout()
save_figure(fig, "top_discriminative_boxplots")
plt.show()

# %% [markdown]
# ## 6. Summary Dashboard
#
# ### 6a. 4-Panel Summary Figure

# %%
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# Panel 1: Label distribution
ax = axes[0][0]
sorted_idx = label_pct.sort_values().index
ax.barh([CONFIG_LABELS[c] for c in sorted_idx], label_pct[sorted_idx],
        color=[CONFIG_COLORS[c] for c in sorted_idx], edgecolor="white")
ax.set_xlabel("% of Queries")
ax.set_title("Label Distribution")
style_barh_ax(ax)

# Panel 2: Energy savings histogram
ax = axes[0][1]
ax.hist(savings, bins=30, color="#3498db", edgecolor="white", alpha=0.8)
ax.axvline(savings.mean(), color="#e74c3c", linestyle="--", linewidth=2,
           label=f"Mean: {savings.mean():.1f}%")
ax.set_xlabel("Energy Savings vs C7 (%)")
ax.set_ylabel("Queries")
ax.set_title("Energy Savings Distribution")
ax.legend(fontsize=9)
ax.grid(axis="y", alpha=0.3)

# Panel 3: Pass/select rate heatmap
ax = axes[1][0]
sns.heatmap(rate_df, annot=True, fmt=".1f", cmap="RdYlGn", ax=ax,
            linewidths=0.5, cbar_kws={"label": "%", "shrink": 0.8})
ax.set_title("Pass Rate vs Selection Rate")

# Panel 4: Energy savings threshold heatmap
ax = axes[1][1]
sns.heatmap(pivot_energy, annot=True, fmt=".1f", cmap="YlGn", ax=ax,
            linewidths=0.5, cbar_kws={"label": "%", "shrink": 0.8})
ax.set_xlabel("τ_secondary (faithfulness)")
ax.set_ylabel("τ_primary (factual_correctness)")
ax.set_title("Energy Savings by Threshold")
ax.invert_yaxis()

fig.suptitle("Routing Label Summary Dashboard", fontsize=14, fontweight="bold")
plt.tight_layout()
save_figure(fig, "summary_dashboard")
plt.show()

# %% [markdown]
# ### 6b. Key Statistics Summary

# %%
print("=" * 60)
print("ROUTING LABEL SUMMARY")
print("=" * 60)

print(f"\nDataset:")
print(f"  Total labeled queries:  {len(labels)}")
print(f"  Query types:            {dict(labels['query_type'].value_counts())}")

print(f"\nLabel distribution:")
dominant = label_counts.idxmax()
print(f"  Dominant label:         {dominant} ({CONFIG_LABELS[dominant]})")
print(f"  Dominant %:             {label_pct[dominant]:.1f}%")
print(f"  Unique labels used:     {labels['label_config_id'].nunique()}")

print(f"\nEnergy savings (vs C7):")
print(f"  Mean:                   {savings.mean():.1f}%")
print(f"  Std:                    {savings.std():.1f}%")
print(f"  Median:                 {savings.median():.1f}%")
print(f"  Queries with >0%:       {(savings > 0).sum()} ({(savings > 0).mean() * 100:.1f}%)")

print(f"\nQuality gates (fc≥0.7, faith≥0.7):")
print(f"  Mean passing configs:   {labels['num_passing'].mean():.1f}")
print(f"  Zero passing queries:   {(labels['num_passing'] == 0).sum()} ({(labels['num_passing'] == 0).mean() * 100:.1f}%)")

print(f"\nLabel quality:")
for k, v in quality_counts.items():
    print(f"  {k.upper():10s}:            {v} ({v / len(labels) * 100:.1f}%)")

print(f"\nTop-3 discriminative features (Kruskal-Wallis):")
for _, row in kw_df.nlargest(3, "H").iterrows():
    print(f"  {row['feature']:35s}  H={row['H']:.1f}  p={row['p_value']:.4f}")

print(f"\nTop-3 associated boolean features (Chi-Square):")
for _, row in chi2_df.nlargest(3, "chi2").iterrows():
    print(f"  {row['feature']:35s}  χ²={row['chi2']:.1f}  p={row['p_value']:.4f}")
