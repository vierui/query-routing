# %% [markdown]
# # KILT Prefeatures: Feature Distribution Analysis (NQ / HotpotQA / FEVER)
#
# Analyzes 750 query-level prefeatures from `query_prefeatures.jsonl`.
# Features: 11 text/rule-based, 7 NLP/spaCy, 5 embedding-based (23 total).
# Covers: descriptive stats, distributions, 3-way query type differences,
# correlations, and cross-dataset comparison with HotpotQA.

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

# Locate experiments root robustly (works from IDE or CLI)
_EXP_ROOT = SCRIPT_DIR
while _EXP_ROOT.name != "experiments" and _EXP_ROOT != _EXP_ROOT.parent:
    _EXP_ROOT = _EXP_ROOT.parent
if _EXP_ROOT.name != "experiments":
    _EXP_ROOT = SCRIPT_DIR  # fallback

DATA_PATH = _EXP_ROOT / "kilt/dataset/query_prefeatures.jsonl"
HOTPOT_PATH = _EXP_ROOT / "hotpot/4-prefeatures/query_prefeatures.jsonl"
CONFIG_PATH = _EXP_ROOT / "kilt/analysis/config.yaml"

with open(CONFIG_PATH) as f:
    config = yaml.safe_load(f)

style = config["plotting"].get("style", "seaborn-v0_8-whitegrid")
try:
    plt.style.use(style)
except OSError:
    plt.style.use("default")

# Query type colors from config
QT_COLORS = {k: config["colors"]["query_types"][k] for k in ["nq", "hotpotqa", "fever"]}
QT_ORDER = ["nq", "hotpotqa", "fever"]
QT_LABELS = {"nq": "NQ", "hotpotqa": "HotpotQA", "fever": "FEVER"}

# Feature groups
TEXT_FEATURES = ["q_len_chars", "q_len_tokens", "num_sentences", "has_code",
                 "has_math", "constraint_count", "reasoning_marker",
                 "q_has_logical_operator", "q_qword", "q_is_definition",
                 "q_is_list_request"]

NLP_FEATURES = ["q_ner_count", "q_ner_type_diversity", "q_has_date_entity",
                "q_has_number_entity", "q_np_count", "q_content_word_ratio",
                "q_multi_entity"]

EMB_FEATURES = ["q_emb_norm", "q_emb_top1_sim_to_centroid",
                "q_emb_top2_sim_to_centroid", "q_emb_sim_gap_top1_top2",
                "q_sem_cluster_id"]

NUMERIC_FEATURES = ["q_len_chars", "q_len_tokens", "num_sentences",
                    "constraint_count", "q_ner_count", "q_ner_type_diversity",
                    "q_np_count", "q_content_word_ratio",
                    "q_emb_top1_sim_to_centroid", "q_emb_top2_sim_to_centroid",
                    "q_emb_sim_gap_top1_top2", "q_emb_norm"]

BOOL_FEATURES = ["has_code", "has_math", "reasoning_marker",
                 "q_has_logical_operator", "q_is_definition",
                 "q_is_list_request", "q_has_date_entity",
                 "q_has_number_entity", "q_multi_entity"]

CATEGORICAL_FEATURES = ["q_qword", "q_sem_cluster_id"]

NUMERIC_LABELS = {
    "q_len_chars": "Query Length (chars)",
    "q_len_tokens": "Query Length (tokens)",
    "num_sentences": "Num Sentences",
    "constraint_count": "Constraint Count",
    "q_ner_count": "NER Count",
    "q_ner_type_diversity": "NER Type Diversity",
    "q_np_count": "Noun Phrase Count",
    "q_content_word_ratio": "Content Word Ratio",
    "q_emb_top1_sim_to_centroid": "Top-1 Centroid Sim.",
    "q_emb_top2_sim_to_centroid": "Top-2 Centroid Sim.",
    "q_emb_sim_gap_top1_top2": "Centroid Sim. Gap",
    "q_emb_norm": "Embedding Norm",
}

# Load data
df = pd.read_json(DATA_PATH, lines=True)
print(f"Loaded {len(df)} queries")
print(f"Query types: {dict(df['query_type'].value_counts())}")
print(f"Columns ({len(df.columns)}): {list(df.columns)}")

# %% [markdown]
# ## 1. Descriptive Statistics

# %%
# Numeric features
print("=== Numeric Features ===\n")
num_stats = df[NUMERIC_FEATURES].describe().T
num_stats = num_stats[["count", "mean", "std", "min", "25%", "50%", "75%", "max"]]
print(num_stats.round(3).to_string())

# Boolean features
print("\n=== Boolean Features ===\n")
bool_rows = []
for feat in BOOL_FEATURES:
    n_true = df[feat].sum()
    pct = n_true / len(df) * 100
    bool_rows.append({"Feature": feat, "True": int(n_true), "Pct (%)": f"{pct:.1f}"})
bool_df = pd.DataFrame(bool_rows).sort_values("True", ascending=False)
print(bool_df.to_string(index=False))

# Categorical features
print("\n=== Categorical Features ===\n")
for feat in CATEGORICAL_FEATURES:
    print(f"\n{feat}:")
    vc = df[feat].value_counts()
    for val, cnt in vc.items():
        print(f"  {val}: {cnt} ({cnt / len(df) * 100:.1f}%)")

# %% [markdown]
# ## 2. Distribution Analysis

# %% [markdown]
# ### 2a. Numeric Feature Histograms by Query Type

# %%
hist_features = ["q_len_chars", "q_len_tokens", "num_sentences",
                 "q_ner_count", "q_ner_type_diversity", "q_np_count",
                 "q_content_word_ratio", "q_emb_top1_sim_to_centroid",
                 "q_emb_sim_gap_top1_top2"]

fig, axes = plt.subplots(3, 3, figsize=(18, 14))
axes_flat = axes.flatten()

for ax, feat in zip(axes_flat, hist_features):
    bins = np.histogram_bin_edges(df[feat].dropna(), bins=30)
    for qt in QT_ORDER:
        vals = df[df["query_type"] == qt][feat].dropna()
        ax.hist(vals, bins=bins, alpha=0.5, color=QT_COLORS[qt],
                label=QT_LABELS[qt], edgecolor="white")

    ax.set_xlabel(NUMERIC_LABELS.get(feat, feat))
    ax.set_ylabel("Count")
    ax.set_title(NUMERIC_LABELS.get(feat, feat))
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

plt.suptitle("Numeric Feature Distributions by Query Type", fontweight="bold", y=1.01)
plt.tight_layout()
plt.show()

# %% [markdown]
# ### 2b. Boolean Feature Prevalence

# %%
fig, ax = plt.subplots(figsize=(10, 6))

bool_pcts = []
for feat in BOOL_FEATURES:
    pct = df[feat].sum() / len(df) * 100
    bool_pcts.append({"feature": feat, "pct": pct})

bool_pct_df = pd.DataFrame(bool_pcts).sort_values("pct", ascending=True)

y_pos = np.arange(len(bool_pct_df))
ax.barh(y_pos, bool_pct_df["pct"], color="#3498db", alpha=0.85, height=0.7)

for i, row in bool_pct_df.reset_index(drop=True).iterrows():
    ax.text(row["pct"] + 0.5, i, f"{row['pct']:.1f}%", va="center", fontsize=9)

ax.set_yticks(y_pos)
ax.set_yticklabels(bool_pct_df["feature"])
ax.set_xlabel("Prevalence (%)")
ax.set_title("Boolean Feature Prevalence (% True)")
ax.grid(axis="x", alpha=0.3)

plt.tight_layout()
plt.show()

# %% [markdown]
# ### 2c. Categorical Feature Distributions

# %%
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# (i) q_qword by query_type (stacked)
ct = pd.crosstab(df["q_qword"], df["query_type"])
ct = ct.reindex(columns=QT_ORDER)
ct_sorted = ct.reindex(ct.sum(axis=1).sort_values(ascending=False).index)

ct_sorted.plot(kind="barh", stacked=True, ax=axes[0],
               color=[QT_COLORS[c] for c in ct_sorted.columns],
               alpha=0.85)
axes[0].set_xlabel("Count")
axes[0].set_ylabel("Question Word")
axes[0].set_title("Question Word Distribution by Query Type")
axes[0].legend(title="Query Type", labels=[QT_LABELS[qt] for qt in ct_sorted.columns])
axes[0].grid(axis="x", alpha=0.3)

# (ii) q_sem_cluster_id vs query_type confusion matrix
ct_cluster = pd.crosstab(df["query_type"], df["q_sem_cluster_id"], normalize="index")
ct_cluster = ct_cluster.reindex(index=QT_ORDER, columns=QT_ORDER)

sns.heatmap(ct_cluster, annot=True, fmt=".1%", cmap="Blues",
            linewidths=0.5, linecolor="white", ax=axes[1],
            xticklabels=[QT_LABELS[qt] for qt in QT_ORDER],
            yticklabels=[QT_LABELS[qt] for qt in QT_ORDER],
            cbar_kws={"label": "Row-normalized fraction"})
axes[1].set_title("Embedding Cluster vs Gold Label")
axes[1].set_xlabel("Predicted Cluster (Embedding)")
axes[1].set_ylabel("Gold Query Type")

plt.tight_layout()
plt.show()

# Print cluster accuracy per query type
print("Embedding cluster accuracy per query type:")
for qt in QT_ORDER:
    mask = df["query_type"] == qt
    correct = (df[mask]["q_sem_cluster_id"] == qt).sum()
    total = mask.sum()
    print(f"  {QT_LABELS[qt]}: {correct}/{total} ({correct / total * 100:.1f}%)")
overall_correct = (df["q_sem_cluster_id"] == df["query_type"]).sum()
print(f"  Overall: {overall_correct}/{len(df)} ({overall_correct / len(df) * 100:.1f}%)")

# %% [markdown]
# ### 2d. Embedding Space Analysis

# %%
fig, axes = plt.subplots(2, 2, figsize=(14, 12))

# (i) Embedding norm histogram
axes[0, 0].hist(df["q_emb_norm"], bins=50, color="#34495e", alpha=0.7, edgecolor="white")
axes[0, 0].set_xlabel("Embedding L2 Norm")
axes[0, 0].set_ylabel("Count")
axes[0, 0].set_title("Embedding Norm Distribution")
axes[0, 0].grid(axis="y", alpha=0.3)

# (ii) Top-1 vs Top-2 centroid similarity scatter
for qt in QT_ORDER:
    mask = df["query_type"] == qt
    axes[0, 1].scatter(df[mask]["q_emb_top1_sim_to_centroid"],
                       df[mask]["q_emb_top2_sim_to_centroid"],
                       alpha=0.3, s=15, color=QT_COLORS[qt], label=QT_LABELS[qt])
axes[0, 1].plot([0.35, 0.65], [0.35, 0.65], "k--", alpha=0.3, label="y=x")
axes[0, 1].set_xlabel("Top-1 Centroid Similarity")
axes[0, 1].set_ylabel("Top-2 Centroid Similarity")
axes[0, 1].set_title("Top-1 vs Top-2 Centroid Similarity")
axes[0, 1].legend(fontsize=8)
axes[0, 1].grid(alpha=0.3)

# (iii) Similarity gap histogram by query_type
for qt in QT_ORDER:
    mask = df["query_type"] == qt
    axes[1, 0].hist(df[mask]["q_emb_sim_gap_top1_top2"], bins=30, alpha=0.5,
                    color=QT_COLORS[qt], label=QT_LABELS[qt], edgecolor="white")
axes[1, 0].set_xlabel("Centroid Similarity Gap (Top-1 - Top-2)")
axes[1, 0].set_ylabel("Count")
axes[1, 0].set_title("Centroid Similarity Gap by Query Type")
axes[1, 0].legend(fontsize=8)
axes[1, 0].grid(axis="y", alpha=0.3)

# (iv) Cluster assignment accuracy by query_type
acc_data = []
for qt in QT_ORDER:
    mask = df["query_type"] == qt
    correct_qt = (df[mask]["q_sem_cluster_id"] == qt).sum()
    acc_data.append({"query_type": QT_LABELS[qt], "accuracy": correct_qt / mask.sum() * 100,
                     "qt_key": qt})
acc_df = pd.DataFrame(acc_data)

bars = axes[1, 1].bar(acc_df["query_type"], acc_df["accuracy"],
                      color=[QT_COLORS[qt] for qt in acc_df["qt_key"]], alpha=0.85)
for bar, acc in zip(bars, acc_df["accuracy"]):
    axes[1, 1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                    f"{acc:.1f}%", ha="center", va="bottom", fontweight="bold")
axes[1, 1].set_ylabel("Cluster Accuracy (%)")
axes[1, 1].set_title("Embedding Cluster Accuracy by Query Type")
axes[1, 1].set_ylim(0, 105)
axes[1, 1].grid(axis="y", alpha=0.3)

plt.suptitle("Embedding Space Analysis", fontweight="bold", y=1.01)
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 3. Query Type Feature Differences (NQ vs HotpotQA vs FEVER)

# %% [markdown]
# ### 3a. Side-by-Side Boxplots with Kruskal-Wallis Test

# %%
test_features = ["q_len_chars", "q_len_tokens", "num_sentences",
                 "q_ner_count", "q_ner_type_diversity", "q_np_count",
                 "q_content_word_ratio", "q_emb_top1_sim_to_centroid",
                 "q_emb_sim_gap_top1_top2"]

fig, axes = plt.subplots(3, 3, figsize=(18, 14))
axes_flat = axes.flatten()

qt_dfs = {qt: df[df["query_type"] == qt] for qt in QT_ORDER}

for ax, feat in zip(axes_flat, test_features):
    data = [qt_dfs[qt][feat].dropna() for qt in QT_ORDER]

    bp = ax.boxplot(data, tick_labels=[QT_LABELS[qt] for qt in QT_ORDER],
                    patch_artist=True, showfliers=False)
    for i, qt in enumerate(QT_ORDER):
        bp["boxes"][i].set_facecolor(QT_COLORS[qt])
        bp["boxes"][i].set_alpha(0.7)

    stat, pval = sp_stats.kruskal(*data)
    stars = "***" if pval < 0.001 else "**" if pval < 0.01 else "*" if pval < 0.05 else "ns"
    ax.set_title(f"{NUMERIC_LABELS.get(feat, feat)}\nH={stat:.1f}, p={pval:.2e} ({stars})",
                 fontsize=10)
    ax.set_ylabel(NUMERIC_LABELS.get(feat, feat))
    ax.grid(axis="y", alpha=0.3)

plt.suptitle("Query Type Differences: Numeric Features (Kruskal-Wallis)", fontweight="bold", y=1.01)
plt.tight_layout()
plt.show()

# %% [markdown]
# ### 3b. Effect Size Summary (Epsilon-Squared)

# %%
effect_rows = []
for feat in test_features:
    data = [qt_dfs[qt][feat].dropna() for qt in QT_ORDER]
    stat, pval = sp_stats.kruskal(*data)
    n = sum(len(d) for d in data)
    eps_sq = stat / (n - 1)

    effect_rows.append({
        "feature": NUMERIC_LABELS.get(feat, feat),
        "eps_sq": eps_sq,
        "p_value": pval,
    })

effect_df = pd.DataFrame(effect_rows).sort_values("eps_sq", ascending=True)

fig, ax = plt.subplots(figsize=(12, 7))

y_pos = np.arange(len(effect_df))
ax.barh(y_pos, effect_df["eps_sq"], color="#2c3e50", alpha=0.85, height=0.7)

for i, row in effect_df.reset_index(drop=True).iterrows():
    stars = "***" if row["p_value"] < 0.001 else "**" if row["p_value"] < 0.01 else "*" if row["p_value"] < 0.05 else "ns"
    ax.text(row["eps_sq"] + 0.002, i, f"{row['eps_sq']:.3f} ({stars})", va="center", fontsize=9)

ax.set_yticks(y_pos)
ax.set_yticklabels(effect_df["feature"])
ax.set_xlabel("Epsilon-Squared (effect size)")
ax.set_title("Effect Size: Query Type Differences (Epsilon-Squared from Kruskal-Wallis)")
ax.grid(axis="x", alpha=0.3)

# Reference lines for effect size interpretation
ax.axvline(x=0.01, color="gray", linestyle=":", alpha=0.5, label="Small (0.01)")
ax.axvline(x=0.06, color="gray", linestyle="--", alpha=0.5, label="Medium (0.06)")
ax.axvline(x=0.14, color="gray", linestyle="-", alpha=0.5, label="Large (0.14)")
ax.legend(loc="lower right", fontsize=8)

plt.tight_layout()
plt.show()

# %% [markdown]
# ### 3c. Boolean Feature Comparison (3-Way)

# %%
fig, ax = plt.subplots(figsize=(12, 7))

bool_comp_rows = []
for feat in BOOL_FEATURES:
    row_data = {"feature": feat}
    for qt in QT_ORDER:
        row_data[qt] = qt_dfs[qt][feat].mean() * 100

    # Chi-squared test
    ct = pd.crosstab(df["query_type"], df[feat])
    if ct.shape[1] >= 2:
        chi2, pval, _, _ = sp_stats.chi2_contingency(ct)
    else:
        pval = 1.0
    row_data["p_value"] = pval
    bool_comp_rows.append(row_data)

bool_comp_df = pd.DataFrame(bool_comp_rows)
bool_comp_df["max_pct"] = bool_comp_df[QT_ORDER].max(axis=1)
bool_comp_df = bool_comp_df.sort_values("max_pct", ascending=True)

y_pos = np.arange(len(bool_comp_df))
bar_height = 0.25

for i, qt in enumerate(QT_ORDER):
    offset = (i - 1) * bar_height
    ax.barh(y_pos + offset, bool_comp_df[qt], height=bar_height,
            color=QT_COLORS[qt], alpha=0.85, label=QT_LABELS[qt])

for i, row in bool_comp_df.reset_index(drop=True).iterrows():
    stars = "***" if row["p_value"] < 0.001 else "**" if row["p_value"] < 0.01 else "*" if row["p_value"] < 0.05 else "ns"
    max_val = row["max_pct"]
    ax.text(max_val + 1, i, stars, va="center", fontsize=9, fontweight="bold")

ax.set_yticks(y_pos)
ax.set_yticklabels(bool_comp_df["feature"])
ax.set_xlabel("Prevalence (%)")
ax.set_title("Boolean Feature Prevalence by Query Type")
ax.legend(loc="best")
ax.grid(axis="x", alpha=0.3)

plt.tight_layout()
plt.show()

# %% [markdown]
# ## 4. Feature Correlations

# %% [markdown]
# ### 4a. Correlation Matrix

# %%
corr_features = ["q_len_chars", "q_len_tokens", "num_sentences",
                 "q_ner_count", "q_ner_type_diversity", "q_np_count",
                 "q_content_word_ratio", "q_emb_top1_sim_to_centroid",
                 "q_emb_sim_gap_top1_top2"]

corr_labels = [NUMERIC_LABELS.get(f, f) for f in corr_features]

corr_matrix = df[corr_features].corr()
corr_matrix.index = corr_labels
corr_matrix.columns = corr_labels

fig, ax = plt.subplots(figsize=(12, 10))

mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
sns.heatmap(corr_matrix, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
            vmin=-1, vmax=1, center=0, linewidths=0.5, linecolor="white",
            square=True, ax=ax)
ax.set_title("Feature Correlation Matrix")

plt.tight_layout()
plt.show()

# %% [markdown]
# ### 4b. Feature Redundancy (|r| > 0.7)

# %%
print("=== Feature Pairs with |r| > 0.7 ===\n")

corr_raw = df[corr_features].corr()
found = False
for i in range(len(corr_features)):
    for j in range(i + 1, len(corr_features)):
        r = corr_raw.iloc[i, j]
        if abs(r) > 0.7:
            found = True
            print(f"  {NUMERIC_LABELS[corr_features[i]]} <-> "
                  f"{NUMERIC_LABELS[corr_features[j]]}: r = {r:.3f}")

if not found:
    print("  No pairs with |r| > 0.7 found.")

# %% [markdown]
# ## 5. Cross-Dataset Comparison (KILT vs HotpotQA)
#
# Compare feature distributions between the KILT subset (750 queries: NQ + HotpotQA + FEVER)
# and the HotpotQA-only dataset (1,200 queries: bridge + comparison).
# Uses density-normalized histograms and KS 2-sample tests.

# %% [markdown]
# ### 5a. Feature Distribution Comparison

# %%
df_hotpot = pd.read_json(HOTPOT_PATH, lines=True)
print(f"Loaded HotpotQA prefeatures: {len(df_hotpot)} queries")

fig, axes = plt.subplots(3, 3, figsize=(18, 14))
axes_flat = axes.flatten()

for ax, feat in zip(axes_flat, hist_features):
    kilt_vals = df[feat].dropna()
    hotpot_vals = df_hotpot[feat].dropna()

    combined = pd.concat([kilt_vals, hotpot_vals])
    bins = np.histogram_bin_edges(combined, bins=30)

    ax.hist(kilt_vals, bins=bins, alpha=0.6, color="#3498db", label="KILT",
            edgecolor="white", density=True)
    ax.hist(hotpot_vals, bins=bins, alpha=0.6, color="#e74c3c", label="HotpotQA",
            edgecolor="white", density=True)

    ks_stat, ks_pval = sp_stats.ks_2samp(kilt_vals, hotpot_vals)
    stars = "***" if ks_pval < 0.001 else "**" if ks_pval < 0.01 else "*" if ks_pval < 0.05 else "ns"
    ax.set_title(f"{NUMERIC_LABELS.get(feat, feat)}\nKS D={ks_stat:.3f}, p={ks_pval:.2e} ({stars})",
                 fontsize=10)
    ax.set_xlabel(NUMERIC_LABELS.get(feat, feat))
    ax.set_ylabel("Density")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

plt.suptitle("Cross-Dataset Feature Comparison: KILT vs HotpotQA (density-normalized)",
             fontweight="bold", y=1.01)
plt.tight_layout()
plt.show()

# %%
# Summary table: per-feature means, deltas, KS test results
print("=== Cross-Dataset Feature Summary ===\n")

summary_rows = []
for feat in NUMERIC_FEATURES:
    kilt_mean = df[feat].mean()
    hotpot_mean = df_hotpot[feat].mean()
    delta = kilt_mean - hotpot_mean

    ks_stat, ks_pval = sp_stats.ks_2samp(df[feat].dropna(), df_hotpot[feat].dropna())
    stars = "***" if ks_pval < 0.001 else "**" if ks_pval < 0.01 else "*" if ks_pval < 0.05 else ""

    summary_rows.append({
        "Feature": NUMERIC_LABELS.get(feat, feat),
        "KILT (mean)": f"{kilt_mean:.3f}",
        "HotpotQA (mean)": f"{hotpot_mean:.3f}",
        "Delta": f"{delta:+.3f}",
        "KS D": f"{ks_stat:.3f}",
        "Sig.": stars,
    })

summary_df = pd.DataFrame(summary_rows)
print(summary_df.to_string(index=False))

# Boolean features
print("\n=== Cross-Dataset Boolean Feature Summary ===\n")

bool_summary_rows = []
for feat in BOOL_FEATURES:
    kilt_pct = df[feat].mean() * 100
    hotpot_pct = df_hotpot[feat].mean() * 100
    delta = kilt_pct - hotpot_pct
    bool_summary_rows.append({
        "Feature": feat,
        "KILT (%)": f"{kilt_pct:.1f}",
        "HotpotQA (%)": f"{hotpot_pct:.1f}",
        "Delta (pp)": f"{delta:+.1f}",
    })

bool_summary_df = pd.DataFrame(bool_summary_rows)
print(bool_summary_df.to_string(index=False))

# %% [markdown]
# ---
# **Key Takeaways:**
# - KILT queries span 3 distinct task types: factoid QA (NQ), multi-hop reasoning (HotpotQA), and fact verification (FEVER)
# - FEVER queries are statements (q_qword="none"), not questions — structurally different from NQ/HotpotQA
# - Embedding-based clustering separates the 3 query types — centroid similarity and sim gap are strong discriminators
# - Cross-dataset comparison reveals distributional shifts between KILT and HotpotQA-only features

# %%
