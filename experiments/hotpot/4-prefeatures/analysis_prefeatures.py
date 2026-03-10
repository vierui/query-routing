# %% [markdown]
# # HotpotQA 4-Prefeatures: Feature Distribution Analysis & Routing Signal Exploration
#
# Analyzes 1,200 query-level prefeatures from `query_prefeatures.jsonl`.
# Features: 11 text/rule-based, 7 NLP/spaCy, 5 embedding-based (23 total).
# Covers: descriptive stats, distributions, bridge vs comparison differences,
# correlations, and routing-relevant feature discriminability.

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

DATA_PATH = SCRIPT_DIR / "src/lkc-llm/scripts/experiments/hotpot/4-prefeatures/query_prefeatures.jsonl"
CONFIG_PATH = SCRIPT_DIR / "src/lkc-llm/scripts/experiments/hotpot/config.yaml"


with open(CONFIG_PATH) as f:
    config = yaml.safe_load(f)

style = config["plotting"].get("style", "seaborn-v0_8-whitegrid")
try:
    plt.style.use(style)
except OSError:
    plt.style.use("default")

# Query type colors
QT_COLORS = {"bridge": "#e74c3c", "comparison": "#3498db"}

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

# Readable labels for numeric features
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
# ### 2a. Numeric Feature Histograms (Bridge vs Comparison)

# %%
hist_features = ["q_len_chars", "q_len_tokens", "num_sentences",
                 "q_ner_count", "q_ner_type_diversity", "q_np_count",
                 "q_content_word_ratio", "q_emb_top1_sim_to_centroid",
                 "q_emb_sim_gap_top1_top2"]

fig, axes = plt.subplots(3, 3, figsize=(18, 14))
axes_flat = axes.flatten()

for ax, feat in zip(axes_flat, hist_features):
    bridge = df[df["query_type"] == "bridge"][feat].dropna()
    comparison = df[df["query_type"] == "comparison"][feat].dropna()

    bins = np.histogram_bin_edges(df[feat].dropna(), bins=30)
    ax.hist(bridge, bins=bins, alpha=0.6, color=QT_COLORS["bridge"], label="Bridge", edgecolor="white")
    ax.hist(comparison, bins=bins, alpha=0.6, color=QT_COLORS["comparison"], label="Comparison", edgecolor="white")

    ax.set_xlabel(NUMERIC_LABELS.get(feat, feat))
    ax.set_ylabel("Count")
    ax.set_title(NUMERIC_LABELS.get(feat, feat))
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

plt.suptitle("Numeric Feature Distributions (Bridge vs Comparison)", fontweight="bold", y=1.01)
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
ct_sorted = ct.reindex(ct.sum(axis=1).sort_values(ascending=False).index)

ct_sorted.plot(kind="barh", stacked=True, ax=axes[0],
               color=[QT_COLORS.get(c, "#95a5a6") for c in ct_sorted.columns],
               alpha=0.85)
axes[0].set_xlabel("Count")
axes[0].set_ylabel("Question Word")
axes[0].set_title("Question Word Distribution by Query Type")
axes[0].legend(title="Query Type")
axes[0].grid(axis="x", alpha=0.3)

# (ii) q_sem_cluster_id vs query_type confusion matrix
ct_cluster = pd.crosstab(df["query_type"], df["q_sem_cluster_id"], normalize="index")

sns.heatmap(ct_cluster, annot=True, fmt=".1%", cmap="Blues",
            linewidths=0.5, linecolor="white", ax=axes[1],
            cbar_kws={"label": "Row-normalized fraction"})
axes[1].set_title("Embedding Cluster vs Gold Label")
axes[1].set_xlabel("Predicted Cluster (Embedding)")
axes[1].set_ylabel("Gold Query Type")

plt.tight_layout()
plt.show()

# Print cluster accuracy
correct = (df["q_sem_cluster_id"] == df["query_type"]).sum()
print(f"Embedding cluster accuracy: {correct}/{len(df)} ({correct / len(df) * 100:.1f}%)")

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
for qt in ["bridge", "comparison"]:
    mask = df["query_type"] == qt
    axes[0, 1].scatter(df[mask]["q_emb_top1_sim_to_centroid"],
                       df[mask]["q_emb_top2_sim_to_centroid"],
                       alpha=0.3, s=15, color=QT_COLORS[qt], label=qt.title())
axes[0, 1].plot([0.35, 0.65], [0.35, 0.65], "k--", alpha=0.3, label="y=x")
axes[0, 1].set_xlabel("Top-1 Centroid Similarity")
axes[0, 1].set_ylabel("Top-2 Centroid Similarity")
axes[0, 1].set_title("Top-1 vs Top-2 Centroid Similarity")
axes[0, 1].legend(fontsize=8)
axes[0, 1].grid(alpha=0.3)

# (iii) Similarity gap histogram by query_type
for qt in ["bridge", "comparison"]:
    mask = df["query_type"] == qt
    axes[1, 0].hist(df[mask]["q_emb_sim_gap_top1_top2"], bins=30, alpha=0.6,
                    color=QT_COLORS[qt], label=qt.title(), edgecolor="white")
axes[1, 0].set_xlabel("Centroid Similarity Gap (Top-1 - Top-2)")
axes[1, 0].set_ylabel("Count")
axes[1, 0].set_title("Centroid Similarity Gap by Query Type")
axes[1, 0].legend(fontsize=8)
axes[1, 0].grid(axis="y", alpha=0.3)

# (iv) Cluster assignment accuracy by query_type
acc_data = []
for qt in ["bridge", "comparison"]:
    mask = df["query_type"] == qt
    correct_qt = (df[mask]["q_sem_cluster_id"] == qt).sum()
    acc_data.append({"query_type": qt, "accuracy": correct_qt / mask.sum() * 100})
acc_df = pd.DataFrame(acc_data)

bars = axes[1, 1].bar(acc_df["query_type"], acc_df["accuracy"],
                      color=[QT_COLORS[qt] for qt in acc_df["query_type"]], alpha=0.85)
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
# ## 3. Bridge vs Comparison Feature Differences

# %% [markdown]
# ### 3a. Side-by-Side Boxplots with Mann-Whitney U Test

# %%
test_features = ["q_len_chars", "q_len_tokens", "num_sentences",
                 "q_ner_count", "q_ner_type_diversity", "q_np_count",
                 "q_content_word_ratio", "q_emb_top1_sim_to_centroid",
                 "q_emb_sim_gap_top1_top2"]

fig, axes = plt.subplots(3, 3, figsize=(18, 14))
axes_flat = axes.flatten()

bridge_df = df[df["query_type"] == "bridge"]
comparison_df = df[df["query_type"] == "comparison"]

for ax, feat in zip(axes_flat, test_features):
    b_vals = bridge_df[feat].dropna()
    c_vals = comparison_df[feat].dropna()

    bp = ax.boxplot([b_vals, c_vals], tick_labels=["Bridge", "Comparison"],
                    patch_artist=True, showfliers=False)
    bp["boxes"][0].set_facecolor(QT_COLORS["bridge"])
    bp["boxes"][0].set_alpha(0.7)
    bp["boxes"][1].set_facecolor(QT_COLORS["comparison"])
    bp["boxes"][1].set_alpha(0.7)

    stat, pval = sp_stats.mannwhitneyu(b_vals, c_vals, alternative="two-sided")
    stars = "***" if pval < 0.001 else "**" if pval < 0.01 else "*" if pval < 0.05 else "ns"
    ax.set_title(f"{NUMERIC_LABELS.get(feat, feat)}\np={pval:.2e} ({stars})", fontsize=10)
    ax.set_ylabel(NUMERIC_LABELS.get(feat, feat))
    ax.grid(axis="y", alpha=0.3)

plt.suptitle("Bridge vs Comparison: Numeric Features (Mann-Whitney U)", fontweight="bold", y=1.01)
plt.tight_layout()
plt.show()

# %% [markdown]
# ### 3b. Effect Size Summary (Rank-Biserial Correlation)

# %%
effect_rows = []
for feat in test_features:
    b_vals = bridge_df[feat].dropna()
    c_vals = comparison_df[feat].dropna()

    stat, pval = sp_stats.mannwhitneyu(b_vals, c_vals, alternative="two-sided")
    n1, n2 = len(b_vals), len(c_vals)
    # Rank-biserial: r = 1 - 2U / (n1*n2), positive = bridge > comparison
    r_rb = 1 - (2 * stat) / (n1 * n2)

    effect_rows.append({
        "feature": NUMERIC_LABELS.get(feat, feat),
        "r_rb": r_rb,
        "abs_r": abs(r_rb),
        "p_value": pval,
        "direction": "Bridge > Comp." if r_rb > 0 else "Comp. > Bridge",
    })

effect_df = pd.DataFrame(effect_rows).sort_values("abs_r", ascending=True)

fig, ax = plt.subplots(figsize=(12, 7))

y_pos = np.arange(len(effect_df))
colors = ["#e74c3c" if r > 0 else "#3498db" for r in effect_df["r_rb"]]

ax.barh(y_pos, effect_df["r_rb"], color=colors, alpha=0.85, height=0.7)

for i, row in effect_df.reset_index(drop=True).iterrows():
    x_text = row["r_rb"] + 0.01 if row["r_rb"] >= 0 else row["r_rb"] - 0.01
    ha = "left" if row["r_rb"] >= 0 else "right"
    stars = "***" if row["p_value"] < 0.001 else "**" if row["p_value"] < 0.01 else "*" if row["p_value"] < 0.05 else "ns"
    ax.text(x_text, i, f"{row['r_rb']:+.3f} ({stars})", va="center", ha=ha, fontsize=9)

ax.set_yticks(y_pos)
ax.set_yticklabels(effect_df["feature"])
ax.axvline(x=0, color="gray", linestyle="--", alpha=0.5)
ax.set_xlabel("Rank-Biserial Correlation (r)")
ax.set_title("Effect Size: Bridge vs Comparison (Rank-Biserial r)")
ax.grid(axis="x", alpha=0.3)

# Legend
from matplotlib.patches import Patch
legend_elements = [Patch(facecolor="#e74c3c", alpha=0.85, label="Bridge > Comparison"),
                   Patch(facecolor="#3498db", alpha=0.85, label="Comparison > Bridge")]
ax.legend(handles=legend_elements, loc="best")

plt.tight_layout()
plt.show()


# %% [markdown]
# ### 3c. Boolean Feature Comparison (Bridge vs Comparison)

# %%
fig, ax = plt.subplots(figsize=(12, 7))

bool_comp_rows = []
for feat in BOOL_FEATURES:
    b_pct = bridge_df[feat].mean() * 100
    c_pct = comparison_df[feat].mean() * 100

    # Chi-squared test
    ct = pd.crosstab(df["query_type"], df[feat])
    if ct.shape == (2, 2):
        chi2, pval, _, _ = sp_stats.chi2_contingency(ct)
    else:
        pval = 1.0

    bool_comp_rows.append({"feature": feat, "bridge": b_pct, "comparison": c_pct, "p_value": pval})

bool_comp_df = pd.DataFrame(bool_comp_rows).sort_values("bridge", ascending=True)

y_pos = np.arange(len(bool_comp_df))
bar_height = 0.35

ax.barh(y_pos - bar_height / 2, bool_comp_df["bridge"], height=bar_height,
        color=QT_COLORS["bridge"], alpha=0.85, label="Bridge")
ax.barh(y_pos + bar_height / 2, bool_comp_df["comparison"], height=bar_height,
        color=QT_COLORS["comparison"], alpha=0.85, label="Comparison")

for i, row in bool_comp_df.reset_index(drop=True).iterrows():
    stars = "***" if row["p_value"] < 0.001 else "**" if row["p_value"] < 0.01 else "*" if row["p_value"] < 0.05 else "ns"
    max_val = max(row["bridge"], row["comparison"])
    ax.text(max_val + 1, i, stars, va="center", fontsize=9, fontweight="bold")

ax.set_yticks(y_pos)
ax.set_yticklabels(bool_comp_df["feature"])
ax.set_xlabel("Prevalence (%)")
ax.set_title("Boolean Feature Prevalence: Bridge vs Comparison")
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
# ## 5. Routing-Relevant Insights

# %% [markdown]
# ### 5a. Feature Importance Preview (Point-Biserial Correlation with Query Type)

# %%
# Encode query_type: bridge=0, comparison=1
qt_binary = (df["query_type"] == "comparison").astype(int)

pb_rows = []
for feat in NUMERIC_FEATURES:
    vals = df[feat].dropna()
    qt_aligned = qt_binary[vals.index]
    r, pval = sp_stats.pointbiserialr(qt_aligned, vals)
    pb_rows.append({"feature": NUMERIC_LABELS.get(feat, feat), "r": r, "abs_r": abs(r), "p_value": pval})

pb_df = pd.DataFrame(pb_rows).sort_values("abs_r", ascending=True)

fig, ax = plt.subplots(figsize=(12, 8))

y_pos = np.arange(len(pb_df))
colors = ["#e74c3c" if r < 0 else "#3498db" for r in pb_df["r"]]

ax.barh(y_pos, pb_df["r"], color=colors, alpha=0.85, height=0.7)

for i, row in pb_df.reset_index(drop=True).iterrows():
    x_text = row["r"] + 0.01 if row["r"] >= 0 else row["r"] - 0.01
    ha = "left" if row["r"] >= 0 else "right"
    stars = "***" if row["p_value"] < 0.001 else "**" if row["p_value"] < 0.01 else "*" if row["p_value"] < 0.05 else ""
    ax.text(x_text, i, f"{row['r']:+.3f} {stars}", va="center", ha=ha, fontsize=9)

ax.set_yticks(y_pos)
ax.set_yticklabels(pb_df["feature"])
ax.axvline(x=0, color="gray", linestyle="--", alpha=0.5)
ax.set_xlabel("Point-Biserial Correlation with Query Type")
ax.set_title("Feature Discriminability: Bridge vs Comparison")
ax.grid(axis="x", alpha=0.3)

legend_elements = [Patch(facecolor="#e74c3c", alpha=0.85, label="Higher → Bridge"),
                   Patch(facecolor="#3498db", alpha=0.85, label="Higher → Comparison")]
ax.legend(handles=legend_elements, loc="best")

plt.tight_layout()
plt.show()

# %% [markdown]
# ### 5b. Summary Statistics by Query Type

# %%
summary_rows = []
for feat in NUMERIC_FEATURES:
    b_mean = bridge_df[feat].mean()
    c_mean = comparison_df[feat].mean()
    delta = c_mean - b_mean

    stat, pval = sp_stats.mannwhitneyu(
        bridge_df[feat].dropna(), comparison_df[feat].dropna(), alternative="two-sided"
    )
    stars = "***" if pval < 0.001 else "**" if pval < 0.01 else "*" if pval < 0.05 else ""

    summary_rows.append({
        "Feature": NUMERIC_LABELS.get(feat, feat),
        "Bridge (mean)": f"{b_mean:.3f}",
        "Comparison (mean)": f"{c_mean:.3f}",
        "Delta": f"{delta:+.3f}",
        "Sig.": stars,
    })

summary_df = pd.DataFrame(summary_rows)
print("=== Per-Query-Type Feature Summary ===\n")
print(summary_df.to_string(index=False))

# %% [markdown]
# ---
# **Key Takeaways:**
# - Embedding-based features (centroid similarity, sim gap, cluster ID) are the strongest discriminators between bridge and comparison queries
# - Text length features (chars, tokens) show moderate differences between query types
# - Several boolean features (has_code, has_math, q_is_list_request) have near-zero prevalence in HotpotQA
# - Embedding norms are near-constant (~1.0) due to BGE-M3 normalization — not useful as a feature
# - Feature correlation structure reveals potential redundancy between length-based features


# %% [markdown]
# ---
# 2b — "Feature prevalence": Simply the percentage of queries where a boolean feature is True. For q_multi_entity: 911/1200 = 75.9% of queries have 2+ named entities. For has_math: 0/1200 = 0%. It's just count(True) / total.

# 2c right panel — "What was predicted?": Nothing was predicted by a model. The "confusion matrix" compares:

# Rows: the gold label from HotpotQA (query_type = bridge or comparison)
# Columns: q_sem_cluster_id — which is simply the nearest centroid assignment based on embedding cosine similarity
# The centroids are the mean BGE-M3 embedding of all bridge queries and all comparison queries. Each query is assigned to whichever centroid it's closest to. The heatmap shows how well this unsupervised nearest-centroid assignment matches the gold label. "Predicted" is the wrong word — it's a geometric assignment, not a trained classifier.

# 2d — Embedding norm (L2): The L2 norm is sqrt(sum(x_i^2)) — the Euclidean length of the 1024-dim embedding vector. BGE-M3 outputs are already unit-normalized, so all norms are ~1.0. This means the feature is constant and useless for routing — the histogram confirms that.

# What the embedding features mean concretely:

# The build_prefeatures.py script computes 2 centroids:

# centroid_bridge = mean embedding of all 600 bridge queries
# centroid_comparison = mean embedding of all 600 comparison queries
# Then for each query:

# Feature	What it computes
# q_emb_top1_sim_to_centroid	Cosine similarity to the nearest centroid (whichever is closer)
# q_emb_top2_sim_to_centroid	Cosine similarity to the other centroid
# q_emb_sim_gap_top1_top2	top1 - top2. Large gap = the query clearly belongs to one type. Small gap = ambiguous query
# q_sem_cluster_id	The name of the nearest centroid ("bridge" or "comparison")
# "Cluster accuracy" in 2d bottom-right: the percentage of queries where q_sem_cluster_id == query_type (nearest centroid matches gold label). It measures how well the embedding space separates the two query types geometrically — without any trained model.

# These are worth clarifying in the notebook markdown. Want me to add explanatory markdown cells for each of these?
