# %% [markdown]
# # HotpotQA 3-Quality: Distribution Analysis & Config Comparison
#
# Analyzes 9,600 quality evaluations (1,200 queries x 8 configs) from quality.parquet.
# Metrics: 4 RAGAS (faithfulness, factual_correctness, context_precision, context_recall)
# and 9 HotpotQA official (ans/sup/joint x P/R/F1).
# Covers: descriptive stats, quality distributions, config comparisons, routing insights.

# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import yaml
from pathlib import Path
from scipy import stats as sp_stats
from matplotlib.patches import Patch

try:
    SCRIPT_DIR = Path(__file__).resolve().parent
except NameError:
    SCRIPT_DIR = Path.cwd()

DATA_PATH = SCRIPT_DIR / "quality.parquet"
PERF_PATH = SCRIPT_DIR.parent / "2-performance" / "performance.parquet"
CONFIG_PATH = SCRIPT_DIR.parent / "config.yaml"
if not DATA_PATH.exists():
    DATA_PATH = SCRIPT_DIR / "src/lkc-llm/scripts/experiments/hotpot/3-quality/quality.parquet"
    PERF_PATH = SCRIPT_DIR / "src/lkc-llm/scripts/experiments/hotpot/2-performance/performance.parquet"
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

# HotpotQA query type colors (not in config.yaml)
QT_COLORS = {"bridge": "#e74c3c", "comparison": "#3498db"}

PLOTS_DIR = SCRIPT_DIR / "output" / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


def save_figure(fig, name, dpi=300):
    """Save figure to PLOTS_DIR as PNG."""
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


# Metric groups
RAGAS_METRICS = ["faithfulness", "factual_correctness",
                 "llm_context_precision_with_reference", "context_recall"]
RAGAS_LABELS = ["Faithfulness", "Factual Corr.", "Context Prec.", "Context Recall"]

HOTPOT_METRICS = ["ans_p", "ans_r", "ans_f1",
                  "sup_p", "sup_r", "sup_f1",
                  "joint_p", "joint_r", "joint_f1"]
HOTPOT_LABELS = ["Ans P", "Ans R", "Ans F1",
                 "Sup P", "Sup R", "Sup F1",
                 "Joint P", "Joint R", "Joint F1"]

ALL_METRICS = RAGAS_METRICS + HOTPOT_METRICS
ALL_LABELS = RAGAS_LABELS + HOTPOT_LABELS

df = pd.read_parquet(DATA_PATH)
print(f"Loaded {len(df)} rows, {df['query_id'].nunique()} queries, "
      f"configs: {sorted(df['config_id'].unique())}")
print(f"Query types: {dict(df['query_type'].value_counts())}")
print(f"NaN counts: {df[ALL_METRICS].isnull().sum().to_dict()}")

# %% [markdown]
# ## 1. Descriptive Statistics Table
#
# Per-config mean +/- std for all 13 quality metrics.

# %%
stats_rows = []
for cid in CONFIG_ORDER:
    cdf = df[df["config_id"] == cid]
    row = {"Config": CONFIG_LABELS[cid], "n": len(cdf)}
    for m, label in zip(ALL_METRICS, ALL_LABELS):
        vals = cdf[m].dropna()
        row[label] = f"{vals.mean():.3f} +/- {vals.std():.3f}"
    stats_rows.append(row)

stats_df = pd.DataFrame(stats_rows)
print("=== Descriptive Statistics (mean +/- std) ===\n")
print(stats_df.to_string(index=False))

# %% [markdown]
# ## 2. Distribution Analysis

# %% [markdown]
# ### 2a. RAGAS Metrics Distribution by Config (Boxplots)

# %%
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
axes_flat = axes.flatten()

for ax, metric, label in zip(axes_flat, RAGAS_METRICS, RAGAS_LABELS):
    box_data = [df[df["config_id"] == c][metric].dropna().values for c in CONFIG_ORDER]
    bp = ax.boxplot(box_data, tick_labels=CONFIG_ORDER, patch_artist=True, showfliers=False)
    for patch, cid in zip(bp["boxes"], CONFIG_ORDER):
        patch.set_facecolor(CONFIG_COLORS[cid])
        patch.set_alpha(0.75)
    ax.set_ylabel(label)
    ax.set_xlabel("Configuration")
    ax.set_title(f"{label} by Config")
    ax.grid(axis="y", alpha=0.3)

plt.suptitle("RAGAS Quality Metrics Distribution by Config", fontweight="bold", y=1.01)
plt.tight_layout()
plt.show()

# %% [markdown]
# ### 2b. HotpotQA Official Metrics Distribution (Boxplots)

# %%
fig, axes = plt.subplots(3, 3, figsize=(18, 14))

metric_groups = [
    ("ans_p", "ans_r", "ans_f1"),
    ("sup_p", "sup_r", "sup_f1"),
    ("joint_p", "joint_r", "joint_f1"),
]
group_names = ["Answer", "Supporting Facts", "Joint"]
col_names = ["Precision", "Recall", "F1"]

for row_idx, (metrics_row, gname) in enumerate(zip(metric_groups, group_names)):
    for col_idx, metric in enumerate(metrics_row):
        ax = axes[row_idx, col_idx]
        box_data = [df[df["config_id"] == c][metric].dropna().values for c in CONFIG_ORDER]
        bp = ax.boxplot(box_data, tick_labels=CONFIG_ORDER, patch_artist=True, showfliers=False)
        for patch, cid in zip(bp["boxes"], CONFIG_ORDER):
            patch.set_facecolor(CONFIG_COLORS[cid])
            patch.set_alpha(0.75)
        ax.set_title(f"{gname} {col_names[col_idx]}")
        ax.set_ylabel(f"{gname} {col_names[col_idx]}")
        if row_idx == 2:
            ax.set_xlabel("Configuration")
        ax.grid(axis="y", alpha=0.3)

plt.suptitle("HotpotQA Official Metrics Distribution by Config", fontweight="bold", y=1.01)
plt.tight_layout()
plt.show()

# %% [markdown]
# ### 2c. Key Metrics Violin Plots (factual_correctness, faithfulness, ans_f1)

# %%
key_metrics_violin = ["factual_correctness", "faithfulness", "ans_f1"]
key_labels_violin = ["Factual Correctness", "Faithfulness", "Answer F1"]

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

for ax, metric, label in zip(axes, key_metrics_violin, key_labels_violin):
    vdata = [df[df["config_id"] == c][metric].dropna().values for c in CONFIG_ORDER]
    parts = ax.violinplot(vdata, positions=range(1, 9), showmeans=True, showmedians=True)
    for i, body in enumerate(parts["bodies"]):
        body.set_facecolor(CONFIG_COLORS[CONFIG_ORDER[i]])
        body.set_alpha(0.7)
    ax.set_xticks(range(1, 9))
    ax.set_xticklabels(CONFIG_ORDER)
    ax.set_ylabel(label)
    ax.set_title(f"{label} Distribution by Config")
    ax.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.show()

# %% [markdown]
# ## 3. Config Comparison

# %% [markdown]
# ### 3a. Summary Bars — Key Metrics per Config (Horizontal, Sorted, 95% CI)
#
# Horizontal bar charts sorted ascending. Config labels on y-axis.

# %%
summary_metrics = ["factual_correctness", "faithfulness", "ans_f1", "context_recall"]
summary_labels = ["Factual Correctness", "Faithfulness", "Answer F1", "Context Recall"]

fig, axes = plt.subplots(2, 2, figsize=(16, 12))
axes_flat = axes.flatten()

for ax, metric, label in zip(axes_flat, summary_metrics, summary_labels):
    data = []
    for cid in CONFIG_ORDER:
        vals = df[df["config_id"] == cid][metric].dropna().values
        m = vals.mean()
        se = sp_stats.sem(vals)
        ci = sp_stats.t.ppf(0.975, df=len(vals) - 1) * se
        data.append({"config": cid, "label": CONFIG_LABELS[cid], "mean": m, "ci": ci})
    bar_df = pd.DataFrame(data)

    # Sort ascending (smallest at bottom)
    bar_df = bar_df.sort_values("mean", ascending=True).reset_index(drop=True)

    y_pos = np.arange(len(bar_df))
    colors = [CONFIG_COLORS[cid] for cid in bar_df["config"]]

    ax.barh(y_pos, bar_df["mean"], color=colors, alpha=0.85, height=0.7)
    ax.errorbar(bar_df["mean"], y_pos, xerr=bar_df["ci"],
                fmt="none", color="black", capsize=4, linewidth=1.5, alpha=0.7)

    for i, row in bar_df.iterrows():
        ax.text(row["mean"] + row["ci"] + 0.005, i,
                f"{row['mean']:.3f}", va="center", fontsize=9)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(bar_df["label"])
    ax.set_xlabel(f"Mean {label}")
    ax.set_title(f"{label} by Config (95% CI)")
    style_barh_ax(ax)

plt.tight_layout()
plt.show()

# %% [markdown]
# ### 3a-2. Statistical Significance & Equivalence Tests
#
# Friedman test (repeated-measures) + post-hoc Wilcoxon signed-rank with Holm correction.
# Effect sizes (paired Cohen's d) + TOST equivalence tests (margin ±0.05).

# %%
from itertools import combinations

test_metrics = ["factual_correctness", "faithfulness"]
test_labels = ["Factual Correctness", "Faithfulness"]
EQUIV_MARGIN = 0.05  # practical equivalence margin

for metric, mlabel in zip(test_metrics, test_labels):
    print(f"\n{'='*70}")
    print(f"  Statistical Tests: {mlabel}")
    print(f"{'='*70}")

    # Pivot to wide format: rows=queries, cols=configs
    wide = df.pivot_table(index="query_id", columns="config_id", values=metric)
    wide = wide[CONFIG_ORDER].dropna()
    n_queries = len(wide)
    print(f"\n  Complete cases: {n_queries}")

    # --- Friedman test ---
    friedman_data = [wide[c].values for c in CONFIG_ORDER]
    chi2, p_friedman = sp_stats.friedmanchisquare(*friedman_data)
    k = len(CONFIG_ORDER)
    W = chi2 / (n_queries * (k - 1))
    print(f"\n  Friedman test:")
    print(f"    chi2 = {chi2:.2f}, p = {p_friedman:.2e}")
    print(f"    Kendall's W = {W:.4f} (effect size)")
    print(f"    Interpretation: {'negligible' if W < 0.1 else 'small' if W < 0.3 else 'medium'}")

    # --- Post-hoc pairwise Wilcoxon + effect sizes ---
    pairs = list(combinations(CONFIG_ORDER, 2))
    pairwise_results = []

    for c_a, c_b in pairs:
        delta = wide[c_b].values - wide[c_a].values
        nonzero = delta[delta != 0]

        if len(nonzero) > 0:
            stat, p_val = sp_stats.wilcoxon(nonzero)
        else:
            stat, p_val = 0, 1.0

        # Paired Cohen's d
        d = delta.mean() / delta.std() if delta.std() > 0 else 0.0

        # Rank-biserial r = 1 - 2T / (n*(n+1)/2)
        n_nz = len(nonzero)
        r_rb = 1 - (2 * stat) / (n_nz * (n_nz + 1) / 2) if n_nz > 0 else 0.0

        pairwise_results.append({
            "pair": f"{c_a} vs {c_b}",
            "mean_delta": delta.mean(),
            "cohen_d": d,
            "r_rb": r_rb,
            "p_value": p_val,
        })

    pw_df = pd.DataFrame(pairwise_results)

    # Holm correction
    sorted_idx = pw_df["p_value"].argsort().values
    m = len(pw_df)
    holm_p = np.ones(m)
    for rank_i, orig_i in enumerate(sorted_idx):
        holm_p[orig_i] = min(pw_df.iloc[orig_i]["p_value"] * (m - rank_i), 1.0)
    # Enforce monotonicity
    holm_sorted = holm_p[sorted_idx].copy()
    for i in range(1, len(holm_sorted)):
        if holm_sorted[i] < holm_sorted[i - 1]:
            holm_sorted[i] = holm_sorted[i - 1]
    holm_p[sorted_idx] = holm_sorted
    pw_df["p_holm"] = holm_p
    pw_df["sig"] = pw_df["p_holm"] < 0.05

    print(f"\n  Pairwise Wilcoxon signed-rank (Holm-corrected, {len(pairs)} pairs):")
    print(f"  {'Pair':15s} {'Mean Delta':>12s} {'Cohen d':>10s} {'r_rb':>8s} {'p(Holm)':>12s} {'Sig':>5s}")
    for _, row in pw_df.iterrows():
        sig_str = "*" if row["sig"] else "ns"
        print(f"  {row['pair']:15s} {row['mean_delta']:>+12.4f} {row['cohen_d']:>10.4f} "
              f"{row['r_rb']:>8.4f} {row['p_holm']:>12.4e} {sig_str:>5s}")

    max_d = pw_df["cohen_d"].abs().max()
    n_sig = pw_df["sig"].sum()
    print(f"\n  Summary:")
    print(f"    Significant pairs (Holm p<0.05): {n_sig}/{len(pairs)}")
    print(f"    Max |Cohen's d|: {max_d:.4f} ({'negligible' if max_d < 0.2 else 'small'})")
    print(f"    Max |mean delta|: {pw_df['mean_delta'].abs().max():.4f}")

    # --- TOST equivalence test ---
    print(f"\n  TOST Equivalence Tests (margin = +/-{EQUIV_MARGIN}):")
    print(f"  {'Pair':15s} {'Mean Delta':>12s} {'p_upper':>12s} {'p_lower':>12s} {'Equiv':>8s}")

    n_equiv = 0
    for _, row in pw_df.iterrows():
        c_a, c_b = row["pair"].split(" vs ")
        delta = wide[c_b].values - wide[c_a].values

        # Upper: test delta < +margin
        shifted_upper = delta - EQUIV_MARGIN
        nonzero_u = shifted_upper[shifted_upper != 0]
        if len(nonzero_u) > 0:
            _, p_upper = sp_stats.wilcoxon(nonzero_u, alternative="less")
        else:
            p_upper = 0.0

        # Lower: test delta > -margin
        shifted_lower = delta + EQUIV_MARGIN
        nonzero_l = shifted_lower[shifted_lower != 0]
        if len(nonzero_l) > 0:
            _, p_lower = sp_stats.wilcoxon(nonzero_l, alternative="greater")
        else:
            p_lower = 0.0

        p_tost = max(p_upper, p_lower)
        equiv = p_tost < 0.05
        if equiv:
            n_equiv += 1

        print(f"  {row['pair']:15s} {row['mean_delta']:>+12.4f} {p_upper:>12.4e} "
              f"{p_lower:>12.4e} {'YES' if equiv else 'no':>8s}")

    print(f"\n  Equivalent pairs: {n_equiv}/{len(pairs)}")

# %% [markdown]
# ### 3b. Quality Heatmap — Config x Metric Matrix
#
# Mean score per config per metric. Column-normalized colors, raw values annotated.

# %%
heatmap_data = df.groupby("config_id")[ALL_METRICS].mean().reindex(CONFIG_ORDER)
heatmap_data.columns = ALL_LABELS

# Column-normalize for color mapping (metrics have different scales)
heatmap_norm = (heatmap_data - heatmap_data.min()) / (heatmap_data.max() - heatmap_data.min())

# Build annotation strings with raw values
annot_vals = heatmap_data.round(3).astype(str).values

fig, ax = plt.subplots(figsize=(16, 7))

sns.heatmap(
    heatmap_norm,
    annot=annot_vals,
    fmt="",
    cmap="RdYlGn",
    linewidths=0.5,
    linecolor="white",
    cbar_kws={"label": "Normalized Score (column-wise)", "shrink": 0.8},
    ax=ax,
)

y_labels = [CONFIG_LABELS[c] for c in CONFIG_ORDER]
ax.set_yticklabels(y_labels, rotation=0)
ax.set_title("Quality Heatmap: Config x Metric (column-normalized colors, raw values annotated)",
             fontweight="bold")

plt.tight_layout()
save_figure(fig, "quality_heatmap")
plt.show()

# %% [markdown]
# ### 3b-2. Filtered Quality Heatmap — RAGAS + Supporting Facts
#
# Subset: faithfulness, factual_correctness, context_precision, context_recall, sup_p/r/f1.

# %%
FILT_METRICS = ["faithfulness", "factual_correctness",
                "llm_context_precision_with_reference", "context_recall",
                "sup_p", "sup_r", "sup_f1"]
FILT_LABELS = ["Faithfulness", "Factual Corr.", "Context Prec.", "Context Recall",
               "Sup P", "Sup R", "Sup F1"]

hm_filt = df.groupby("config_id")[FILT_METRICS].mean().reindex(CONFIG_ORDER)
hm_filt.columns = FILT_LABELS

hm_filt_norm = (hm_filt - hm_filt.min()) / (hm_filt.max() - hm_filt.min())
annot_filt = hm_filt.round(3).astype(str).values

fig, ax = plt.subplots(figsize=(12, 7))

sns.heatmap(
    hm_filt_norm,
    annot=annot_filt,
    fmt="",
    cmap="RdYlGn",
    linewidths=0.5,
    linecolor="white",
    cbar_kws={"shrink": 0.8},
    ax=ax,
)

# Relabel colorbar: 0=Worst, 1=Best
cbar = ax.collections[0].colorbar
cbar.set_ticks([0, 0.5, 1])
cbar.set_ticklabels(["Worst", "", "Best"])
cbar.set_label("Ranking per metric")

y_labels = [CONFIG_LABELS[c] for c in CONFIG_ORDER]
ax.set_yticklabels(y_labels, rotation=0)
ax.set_title("Quality Heatmap: RAGAS + Supporting Facts (column-normalized)",
             fontweight="bold")

plt.tight_layout()
save_figure(fig, "quality_heatmap_filtered")
plt.show()

# %% [markdown]
# ### 3b-3. Combined Heatmap — Quality Metrics + Factual Correctness by Query Type
#
# Side-by-side: filtered quality heatmap (left) and factual correctness by query type (right).
# Shared y-axis (configs listed once) and single colorbar.

# %%
# Left panel: RAGAS + Sup (reuse hm_filt_norm, annot_filt from above)
# Right panel: FC by query type
query_types = sorted(df["query_type"].unique())
fc_hm = pd.DataFrame(index=CONFIG_ORDER, columns=query_types, dtype=float)
for cid in CONFIG_ORDER:
    for qt in query_types:
        vals = df[(df["config_id"] == cid) & (df["query_type"] == qt)]["factual_correctness"].dropna()
        fc_hm.loc[cid, qt] = vals.mean()
fc_hm["Overall"] = df.groupby("config_id")["factual_correctness"].mean().reindex(CONFIG_ORDER)
fc_hm.columns = [qt.title() for qt in query_types] + ["Overall"]

fc_hm_float = fc_hm.astype(float)
fc_hm_norm = (fc_hm_float - fc_hm_float.min()) / (fc_hm_float.max() - fc_hm_float.min())
fc_hm_annot = fc_hm_float.round(3).astype(str).values

fig, (ax_left, ax_right) = plt.subplots(
    1, 2, figsize=(16, 6),
    gridspec_kw={"width_ratios": [7, 3], "wspace": 0.05},
)

# Left heatmap — no colorbar
sns.heatmap(
    hm_filt_norm, annot=annot_filt, fmt="", cmap="RdYlGn",
    linewidths=0.5, linecolor="white", cbar=False, ax=ax_left,
)
y_labels = [CONFIG_LABELS[c] for c in CONFIG_ORDER]
ax_left.set_yticklabels(y_labels, rotation=0)
ax_left.set_title("RAGAS + Supporting Facts", fontweight="bold")

# Right heatmap — with shared colorbar
sns.heatmap(
    fc_hm_norm, annot=fc_hm_annot, fmt="", cmap="RdYlGn",
    linewidths=0.5, linecolor="white",
    cbar_kws={"shrink": 0.8}, ax=ax_right,
)
ax_right.set_yticks([])
ax_right.set_ylabel("")
ax_right.set_title("Factual Corr. by Query Type", fontweight="bold")

cbar = ax_right.collections[0].colorbar
cbar.set_ticks([0, 0.5, 1])
cbar.set_ticklabels(["Worst", "", "Best"])
cbar.set_label("Ranking per metric")

plt.tight_layout()
save_figure(fig, "quality_heatmap_combined")
plt.show()

# %% [markdown]
# ### 3c. Feature Attribution — Quality Delta from Baseline C0
#
# For each feature (+HyDE, +Reranking, +Hybrid), compute delta vs C0 on key quality metrics.

# %%
attr_metrics = ["factual_correctness", "faithfulness", "ans_f1", "context_recall"]
attr_labels = ["Factual Corr.", "Faithfulness", "Ans F1", "Ctx Recall"]
features = {"+HyDE": "C1", "+Reranking": "C2", "+Hybrid": "C3"}
feature_colors = ["#3498db", "#9b59b6", "#1abc9c"]

baseline = df[df["config_id"] == "C0"][attr_metrics].mean()

fig, ax = plt.subplots(figsize=(12, 6))

y_pos = np.arange(len(attr_labels))
bar_width = 0.25

for i, (fname, fcid) in enumerate(features.items()):
    deltas = df[df["config_id"] == fcid][attr_metrics].mean() - baseline
    offset = (i - 1) * bar_width
    bars = ax.barh(y_pos + offset, deltas.values, height=bar_width,
                   label=fname, color=feature_colors[i], alpha=0.85)
    for j, (bar, val) in enumerate(zip(bars, deltas.values)):
        x_pos_text = val + 0.002 if val >= 0 else val - 0.002
        ha = "left" if val >= 0 else "right"
        ax.text(x_pos_text, bar.get_y() + bar.get_height() / 2,
                f"{val:+.3f}", va="center", ha=ha, fontsize=8)

ax.set_yticks(y_pos)
ax.set_yticklabels(attr_labels)
ax.axvline(x=0, color="gray", linestyle="--", alpha=0.5)
ax.set_xlabel("Delta vs C0 (Baseline)")
ax.set_title("Feature Attribution: Quality Change per Enhancement")
ax.legend(loc="best")
ax.xaxis.grid(False)
ax.yaxis.grid(False)
for spine in ax.spines.values():
    spine.set_visible(True)
    spine.set_edgecolor("black")
    spine.set_linewidth(0.8)

plt.tight_layout()
save_figure(fig, "feature_attribution_quality")
plt.show()

# %% [markdown]
# ### 3d. Score Distribution Heatmap — Where Each Config's Scores Fall
#
# For each config, bin factual_correctness into 10 intervals (0–0.1, 0.1–0.2, …, 0.9–1.0).
# Cell = % of queries in that bin. Shows the full distribution shape per config.

# %%
dist_metric = "factual_correctness"
bins = np.arange(0, 1.1, 0.1)
bin_labels = [f"{lo:.1f}–{hi:.1f}" for lo, hi in zip(bins[:-1], bins[1:])]

bin_dist = pd.DataFrame(index=CONFIG_ORDER, columns=bin_labels, dtype=float)
for cid in CONFIG_ORDER:
    vals = df[df["config_id"] == cid][dist_metric].dropna()
    counts, _ = np.histogram(vals, bins=bins)
    bin_dist.loc[cid] = counts / len(vals)

fig, ax = plt.subplots(figsize=(14, 6))

sns.heatmap(
    bin_dist.astype(float),
    annot=True, fmt=".1%", cmap="YlOrRd",
    linewidths=0.5, linecolor="white",
    cbar_kws={"label": "Fraction of Queries", "shrink": 0.8},
    ax=ax,
)
ax.set_xlabel(f"{dist_metric} Score Bin")
ax.set_ylabel("Configuration")
y_labels_dist = [CONFIG_LABELS[c] for c in CONFIG_ORDER]
ax.set_yticklabels(y_labels_dist, rotation=0)
ax.set_title(f"Score Distribution: {dist_metric} per Config (10% bins)")

plt.tight_layout()
plt.show()

# Print summary
for cid in CONFIG_ORDER:
    high = bin_dist.loc[cid, "0.8–0.9"] + bin_dist.loc[cid, "0.9–1.0"]
    low = bin_dist.loc[cid, "0.0–0.1"] + bin_dist.loc[cid, "0.1–0.2"]
    print(f"  {CONFIG_LABELS[cid]}: {high:.1%} in [0.8–1.0], {low:.1%} in [0.0–0.2]")

# %% [markdown]
# ## 4. Routing-Relevant Insights

# %% [markdown]
# ### 4a. Per-Query Quality Spread — Routing Potential
#
# How much does quality vary across configs for the same query?
# Large spread = routing can improve quality by picking the right config.

# %%
spread_metric = "factual_correctness"
query_quality = df.pivot_table(index="query_id", columns="config_id", values=spread_metric)

quality_spread = query_quality.max(axis=1) - query_quality.min(axis=1)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].hist(quality_spread, bins=50, color="#3498db", alpha=0.7, edgecolor="white")
axes[0].axvline(quality_spread.median(), color="red", linestyle="--",
                label=f"Median: {quality_spread.median():.3f}")
axes[0].set_xlabel(f"{spread_metric} Spread per Query (max - min)")
axes[0].set_ylabel("Number of Queries")
axes[0].set_title("Per-Query Quality Spread Across Configs")
axes[0].legend()
style_bar_ax(axes[0])

nonzero = quality_spread[quality_spread > 0]
axes[1].hist(nonzero, bins=50, color="#e74c3c", alpha=0.7, edgecolor="white")
axes[1].set_xlabel(f"{spread_metric} Spread (excluding zero-spread queries)")
axes[1].set_ylabel("Number of Queries")
axes[1].set_title("Quality Spread (Non-Zero Only)")
style_bar_ax(axes[1])

plt.tight_layout()
plt.show()

zero_spread = (quality_spread == 0).sum()
print(f"\nQuality spread ({spread_metric}):")
print(f"  Median: {quality_spread.median():.3f}, Mean: {quality_spread.mean():.3f}")
print(f"  Queries with zero spread (all configs equal): {zero_spread} ({zero_spread / len(quality_spread) * 100:.1f}%)")
print(f"  Queries where routing can help: {len(quality_spread) - zero_spread}")

# %% [markdown]
# ### 4b. Query Type Breakdown — Bridge vs Comparison Quality

# %%
qt_metrics = ["factual_correctness", "faithfulness", "ans_f1", "context_recall"]
qt_metric_labels = ["Factual Corr.", "Faithfulness", "Ans F1", "Ctx Recall"]

fig, axes = plt.subplots(2, 2, figsize=(16, 12))
axes_flat = axes.flatten()

for ax, col, ylabel in zip(axes_flat, qt_metrics, qt_metric_labels):
    qt_data = {}
    for qt in ["bridge", "comparison"]:
        qt_data[qt] = [df[(df["config_id"] == c) & (df["query_type"] == qt)][col].dropna().values
                       for c in CONFIG_ORDER]

    width = 0.35
    for i, qt in enumerate(["bridge", "comparison"]):
        positions = np.arange(len(CONFIG_ORDER)) + (i - 0.5) * width
        bp = ax.boxplot(qt_data[qt], positions=positions, widths=width * 0.8,
                        patch_artist=True, showfliers=False)
        for patch in bp["boxes"]:
            patch.set_facecolor(QT_COLORS[qt])
            patch.set_alpha(0.7)

    ax.set_xticks(np.arange(len(CONFIG_ORDER)))
    ax.set_xticklabels(CONFIG_ORDER)
    ax.set_ylabel(ylabel)
    ax.set_title(f"{ylabel} by Config & Query Type")
    ax.grid(axis="y", alpha=0.3)

legend_elements = [Patch(facecolor=QT_COLORS[qt], alpha=0.7, label=qt.title())
                   for qt in ["bridge", "comparison"]]
axes_flat[0].legend(handles=legend_elements, loc="best")

plt.suptitle("Quality Metrics by Config & Query Type (Bridge vs Comparison)", fontweight="bold", y=1.01)
plt.tight_layout()
plt.show()

# %% [markdown]
# ### 4c. Correlation Matrix — RAGAS vs HotpotQA Metrics
#
# Cross-correlation between RAGAS and HotpotQA official metrics.

# %%
corr_cols = RAGAS_METRICS + ["ans_f1", "sup_f1", "joint_f1"]
corr_labels = RAGAS_LABELS + ["Ans F1", "Sup F1", "Joint F1"]

corr_matrix = df[corr_cols].corr()
corr_matrix.index = corr_labels
corr_matrix.columns = corr_labels

fig, ax = plt.subplots(figsize=(10, 8))

mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
sns.heatmap(corr_matrix, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
            vmin=-1, vmax=1, center=0, linewidths=0.5, linecolor="white",
            square=True, ax=ax)
ax.set_title("Correlation: RAGAS vs HotpotQA Official Metrics")

plt.tight_layout()
plt.show()

# %% [markdown]
# ### 4d. Quality vs Energy Scatter — Joint Analysis
#
# Join quality.parquet with performance.parquet to show the quality-energy trade-off.

# %%
perf_df = pd.read_parquet(PERF_PATH)

merged = df.merge(perf_df[["session_id", "query_id", "energy_total_j", "tokens_total_tokens"]],
                  on=["session_id", "query_id"], how="inner")
merged["energy_per_token"] = merged["energy_total_j"] / merged["tokens_total_tokens"]
print(f"Merged: {len(merged)} rows")

# Per-config aggregated scatter
agg = merged.groupby("config_id").agg(
    quality_mean=("factual_correctness", "mean"),
    quality_ci=("factual_correctness", lambda x: sp_stats.sem(x.dropna()) * sp_stats.t.ppf(0.975, df=len(x.dropna()) - 1)),
    energy_mean=("energy_per_token", "mean"),
    energy_ci=("energy_per_token", lambda x: sp_stats.sem(x) * sp_stats.t.ppf(0.975, df=len(x) - 1)),
).reindex(CONFIG_ORDER)

fig, ax = plt.subplots(figsize=(10, 7))

for cid in CONFIG_ORDER:
    row = agg.loc[cid]
    ax.errorbar(row["energy_mean"], row["quality_mean"],
                xerr=row["energy_ci"], yerr=row["quality_ci"],
                fmt="o", color=CONFIG_COLORS[cid], markersize=10,
                capsize=4, linewidth=1.5, alpha=0.85,
                label=CONFIG_LABELS[cid])

ax.set_xlabel("Mean Energy per Token (J/tok)", fontsize=12)
ax.set_ylabel("Mean Factual Correctness", fontsize=12)
ax.set_title("Quality vs Energy per Token Trade-off by Config (95% CI)")
ax.legend(fontsize=9, loc="best")
ax.tick_params(labelsize=11)
ax.xaxis.grid(False)
ax.yaxis.grid(False)
for spine in ax.spines.values():
    spine.set_visible(True)
    spine.set_edgecolor("black")
    spine.set_linewidth(0.8)

plt.tight_layout()
save_figure(fig, "quality_vs_energy")
plt.show()

print("\nPareto analysis (higher quality, lower energy/token is better):")
for cid in CONFIG_ORDER:
    row = agg.loc[cid]
    print(f"  {CONFIG_LABELS[cid]}: quality={row['quality_mean']:.3f}, energy={row['energy_mean']:.2f} J/tok")

# %% [markdown]
# ### 4e. Summary — All Key Metrics per Config (Horizontal Bars, Sorted)
#
# Multi-panel summary: one horizontal bar chart per key metric.

# %%
summary_all = ["factual_correctness", "faithfulness", "context_recall",
               "ans_f1", "sup_f1", "joint_f1"]
summary_all_labels = ["Factual Corr.", "Faithfulness", "Ctx Recall",
                      "Ans F1", "Sup F1", "Joint F1"]

fig, axes = plt.subplots(2, 3, figsize=(20, 12))
axes_flat = axes.flatten()

for ax, metric, label in zip(axes_flat, summary_all, summary_all_labels):
    data = []
    for cid in CONFIG_ORDER:
        vals = df[df["config_id"] == cid][metric].dropna().values
        m = vals.mean()
        se = sp_stats.sem(vals)
        ci = sp_stats.t.ppf(0.975, df=len(vals) - 1) * se
        data.append({"config": cid, "label": CONFIG_LABELS[cid], "mean": m, "ci": ci})
    bar_df = pd.DataFrame(data).sort_values("mean", ascending=True).reset_index(drop=True)

    y_pos = np.arange(len(bar_df))
    colors = [CONFIG_COLORS[cid] for cid in bar_df["config"]]

    ax.barh(y_pos, bar_df["mean"], color=colors, alpha=0.85, height=0.7)
    ax.errorbar(bar_df["mean"], y_pos, xerr=bar_df["ci"],
                fmt="none", color="black", capsize=3, linewidth=1.2, alpha=0.7)

    for i, row in bar_df.iterrows():
        ax.text(row["mean"] + row["ci"] + 0.003, i,
                f"{row['mean']:.3f}", va="center", fontsize=8)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(bar_df["label"], fontsize=8)
    ax.set_xlabel(f"Mean {label}")
    ax.set_title(label, fontweight="bold")
    style_barh_ax(ax)

plt.suptitle("Quality Summary by Config (Sorted, 95% CI)", fontweight="bold", y=1.01)
plt.tight_layout()
plt.show()

# %% [markdown]
# ---
# **Key Takeaways:**
# - Quality differences between configs are modest
# - Bridge and comparison queries show different quality patterns
# - Quality-energy trade-off is the core routing problem: more expensive configs may offer marginal quality gains
# - The correlation between RAGAS and HotpotQA official metrics reveals alignment of evaluation frameworks

# %% [markdown]
# ## 5. Thesis Plots — Ch5 Figures

# %% [markdown]
# ### 5a. Factual Correctness Heatmap by Config × Query Type
#
# Mean factual correctness per configuration and query subtype (Bridge vs Comparison).
# Replaces the KILT 3-dataset heatmap for HotpotQA.

# %%
query_types = sorted(df["query_type"].unique())
fc_heatmap_data = pd.DataFrame(index=CONFIG_ORDER, columns=query_types, dtype=float)

for cid in CONFIG_ORDER:
    for qt in query_types:
        vals = df[(df["config_id"] == cid) & (df["query_type"] == qt)]["factual_correctness"].dropna()
        fc_heatmap_data.loc[cid, qt] = vals.mean()

# Add overall column
fc_heatmap_data["Overall"] = df.groupby("config_id")["factual_correctness"].mean().reindex(CONFIG_ORDER)

# Rename columns for display
fc_heatmap_data.columns = [qt.title() for qt in query_types] + ["Overall"]

fig, ax = plt.subplots(figsize=(8, 6))

fc_float = fc_heatmap_data.astype(float)
fc_norm = (fc_float - fc_float.min()) / (fc_float.max() - fc_float.min())
fc_annot = fc_float.round(3).astype(str).values

sns.heatmap(
    fc_norm,
    annot=fc_annot, fmt="", cmap="RdYlGn",
    linewidths=0.5, linecolor="white",
    cbar_kws={"shrink": 0.8},
    ax=ax,
)

cbar = ax.collections[0].colorbar
cbar.set_ticks([0, 0.5, 1])
cbar.set_ticklabels(["Worst", "", "Best"])
cbar.set_label("Ranking per metric")

y_labels = [CONFIG_LABELS[c] for c in CONFIG_ORDER]
ax.set_yticklabels(y_labels, rotation=0)
ax.set_title("Factual Correctness by Config and Query Type", fontweight="bold")

plt.tight_layout()
save_figure(fig, "factual_correctness_heatmap")
plt.show()

# Print key values for thesis
print("\nFactual correctness by config and query type:")
for cid in CONFIG_ORDER:
    overall = fc_heatmap_data.loc[cid, "Overall"]
    parts = ", ".join(f"{qt}={fc_heatmap_data.loc[cid, qt.title()]:.3f}" for qt in query_types)
    print(f"  {CONFIG_LABELS[cid]}: {overall:.3f} ({parts})")

# Range across configs
fc_range = fc_heatmap_data["Overall"].max() - fc_heatmap_data["Overall"].min()
print(f"\n  FC range across configs: {fc_range:.3f}")

# %% [markdown]
# ### 5b. Metrics Distribution — Factual Correctness & Faithfulness (Overlaid Histograms)
#
# Global distribution (all configs pooled) of the two routing metrics.

# %%
fc_all = df["factual_correctness"].dropna()
faith_all = df["faithfulness"].dropna()

fig, ax = plt.subplots(figsize=(8, 5))

bins = np.linspace(0, 1, 21)
ax.hist(fc_all, bins=bins, color="#e74c3c", alpha=0.55, label="Factual correctness", edgecolor="white")
ax.hist(faith_all, bins=bins, color="#3498db", alpha=0.55, label="Faithfulness", edgecolor="white")

ax.set_xlabel("Score")
ax.set_ylabel("Number of sessions")
ax.legend()
style_bar_ax(ax)

plt.tight_layout()
save_figure(fig, "metrics_distribution")
plt.show()

# Summary stats
for name, vals in [("Factual correctness", fc_all), ("Faithfulness", faith_all)]:
    print(f"\n{name}: mean={vals.mean():.3f}, median={vals.median():.3f}, "
          f"floor(0.0)={(vals == 0).sum()}/{len(vals)} ({(vals == 0).mean():.1%}), "
          f"ceiling(1.0)={(vals == 1).sum()}/{len(vals)} ({(vals == 1).mean():.1%})")

# %%
