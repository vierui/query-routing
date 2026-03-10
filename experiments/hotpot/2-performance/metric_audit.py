# %% [markdown]
# # Performance Metric Audit — HotPotQA
#
# **Question**: Can any performance metric serve as a routing signal?
#
# Systematic audit of all 43 columns in aggregated_sessions.parquet.
# For each metric: ICC, structural dependency on config features, correlation with quality.
#
# Extends Model 27 diagnostic to cover token, context, and timing metrics.
# Tests SkewRoute-style retrieval distribution features from raw scores.

# %%
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats as scipy_stats

SCRIPT_DIR = Path(__file__).parent.resolve()
HOTPOT_DIR = SCRIPT_DIR.parent
LABEL_DIR = HOTPOT_DIR / "output" / "label"

CONFIGS = {
    "C0": {"hyde": False, "reranking": False, "search_type": "dense"},
    "C1": {"hyde": True, "reranking": False, "search_type": "dense"},
    "C2": {"hyde": False, "reranking": True, "search_type": "dense"},
    "C3": {"hyde": False, "reranking": False, "search_type": "hybrid"},
    "C4": {"hyde": True, "reranking": True, "search_type": "dense"},
    "C5": {"hyde": True, "reranking": False, "search_type": "hybrid"},
    "C6": {"hyde": False, "reranking": True, "search_type": "hybrid"},
    "C7": {"hyde": True, "reranking": True, "search_type": "hybrid"},
}
HYBRID_CONFIGS = ["C3", "C5", "C6", "C7"]

CONFIG_BINARY = {
    cid: {
        "has_hyde": int(cfg["hyde"]),
        "has_reranking": int(cfg["reranking"]),
        "is_hybrid": int(cfg["search_type"] == "hybrid"),
    }
    for cid, cfg in CONFIGS.items()
}

# %%
# ============================================================
#  DATA LOADING
# ============================================================
df = pd.read_parquet(LABEL_DIR / "aggregated_sessions.parquet")
print(f"Sessions: {df.shape[0]} rows, {df.shape[1]} columns")
print(f"Configs: {sorted(df['config_id'].unique())}")
print(f"Queries: {df['query_id'].nunique()}")

# Add binary config features
for cid, feats in CONFIG_BINARY.items():
    mask = df["config_id"] == cid
    for feat_name, val in feats.items():
        df.loc[mask, feat_name] = val

# Identify numeric metric columns (exclude identifiers and binary features)
SKIP_COLS = {"query_id", "config_id", "session_id", "query_type", "run_number",
             "has_hyde", "has_reranking", "is_hybrid"}
METRIC_COLS = [c for c in df.columns if c not in SKIP_COLS and pd.api.types.is_numeric_dtype(df[c])]
print(f"\nNumeric metric columns: {len(METRIC_COLS)}")
for c in sorted(METRIC_COLS):
    print(f"  {c}")

# %% [markdown]
# ## 1. Full Metric Passport Table
#
# For every numeric column: ICC, structural dependency (max |r| with config binary features),
# correlation with factual_correctness and faithfulness.

# %%
CONFIG_FEAT_NAMES = ["has_hyde", "has_reranking", "is_hybrid"]

passport_rows = []

for m in METRIC_COLS:
    row = {"metric": m}

    # --- ICC ---
    pivot = df.pivot_table(index="query_id", columns="config_id", values=m)
    pivot_clean = pivot.dropna()
    if len(pivot_clean) >= 10:
        between_var = np.var(pivot_clean.mean(axis=1))
        within_var = pivot_clean.var(axis=1).mean()
        denom = between_var + within_var
        row["icc"] = between_var / denom if denom > 0 else np.nan
        row["between_var"] = between_var
        row["within_var"] = within_var
    else:
        row["icc"] = np.nan
        row["between_var"] = np.nan
        row["within_var"] = np.nan

    # --- Structural dependency ---
    max_abs_r = 0.0
    max_feat = ""
    for feat in CONFIG_FEAT_NAMES:
        common = df[[m, feat]].dropna()
        if len(common) < 100:
            row[f"r_{feat}"] = np.nan
            continue
        r = common[m].corr(common[feat])
        row[f"r_{feat}"] = r
        if abs(r) > max_abs_r:
            max_abs_r = abs(r)
            max_feat = feat
    row["struct_max_abs_r"] = max_abs_r
    row["struct_max_feat"] = max_feat
    row["structurally_tied"] = max_abs_r > 0.5

    # --- Quality correlation ---
    for q_metric in ["factual_correctness", "faithfulness"]:
        if m == q_metric:
            row[f"r_{q_metric}"] = 1.0
        else:
            common = df[[m, q_metric]].dropna()
            row[f"r_{q_metric}"] = common[m].corr(common[q_metric]) if len(common) > 100 else np.nan

    # --- Non-null rate ---
    row["non_null_pct"] = df[m].notna().mean()

    # --- Per-config means ---
    row["mean_overall"] = df[m].mean()
    row["std_overall"] = df[m].std()

    passport_rows.append(row)

df_passport = pd.DataFrame(passport_rows).sort_values("icc", ascending=True)

print("=" * 100)
print("METRIC PASSPORT TABLE")
print("=" * 100)
print(f"{'Metric':45s} {'ICC':>6s} {'MaxR':>6s} {'Tied':>5s} {'r(fc)':>7s} {'r(fth)':>7s} {'NaN%':>5s}")
print("-" * 100)
for _, r in df_passport.iterrows():
    tied = "YES" if r["structurally_tied"] else ""
    print(
        f"{r['metric']:45s} "
        f"{r['icc']:6.3f} "
        f"{r['struct_max_abs_r']:6.3f} "
        f"{tied:>5s} "
        f"{r['r_factual_correctness']:+7.3f} "
        f"{r['r_faithfulness']:+7.3f} "
        f"{1 - r['non_null_pct']:5.1%}"
    )

# %%
# Categorize each metric
categories = []
for _, r in df_passport.iterrows():
    if r["structurally_tied"]:
        cat = "STRUCTURALLY CONFOUNDED"
    elif r["icc"] > 0.8:
        cat = "QUERY-DOMINATED"
    elif abs(r["r_factual_correctness"]) < 0.05 and abs(r["r_faithfulness"]) < 0.05:
        cat = "NO QUALITY SIGNAL"
    elif r["icc"] < 0.7:
        cat = "ROUTING POTENTIAL"
    else:
        cat = "MIXED"
    categories.append(cat)

df_passport["category"] = categories

print("\n=== CATEGORY SUMMARY ===")
for cat in ["ROUTING POTENTIAL", "MIXED", "NO QUALITY SIGNAL", "QUERY-DOMINATED", "STRUCTURALLY CONFOUNDED"]:
    members = df_passport[df_passport["category"] == cat]["metric"].tolist()
    if members:
        print(f"\n{cat} ({len(members)}):")
        for m in members:
            print(f"  {m}")

# %% [markdown]
# ## 2. Retrieval Score Bifurcation
#
# Dense configs score ~0.61, hybrid configs ~0.03: completely different scales.

# %%
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Panel A: retrieval_pre_top1_score by config
ax = axes[0]
for cid in sorted(CONFIGS.keys()):
    sub = df[df["config_id"] == cid]["retrieval_pre_top1_score"].dropna()
    ax.hist(sub, bins=50, alpha=0.5, label=cid, density=True)
ax.set_xlabel("retrieval_pre_top1_score")
ax.set_ylabel("Density")
ax.set_title("Pre-Rerank Top-1 Score by Config")
ax.legend(fontsize=7)

# Panel B: dense vs hybrid grouped
ax = axes[1]
dense = df[df["is_hybrid"] == 0]["retrieval_pre_top1_score"].dropna()
hybrid = df[df["is_hybrid"] == 1]["retrieval_pre_top1_score"].dropna()
ax.hist(dense, bins=50, alpha=0.6, label=f"Dense (n={len(dense)})", density=True, color="tab:blue")
ax.hist(hybrid, bins=50, alpha=0.6, label=f"Hybrid (n={len(hybrid)})", density=True, color="tab:orange")
ax.set_xlabel("retrieval_pre_top1_score")
ax.set_title("Score Bifurcation: Dense vs Hybrid")
ax.legend()

# Panel C: per-config mean with error bars
ax = axes[2]
means = df.groupby("config_id")["retrieval_pre_top1_score"].mean()
stds = df.groupby("config_id")["retrieval_pre_top1_score"].std()
colors = ["tab:blue" if CONFIGS[c]["search_type"] == "dense" else "tab:orange" for c in means.index]
ax.bar(means.index, means.values, yerr=stds.values, color=colors, capsize=3)
ax.set_ylabel("Mean Score")
ax.set_title("Mean Pre-Rerank Score by Config")
ax.axhline(y=0.1, color="red", linestyle="--", alpha=0.5, label="scale boundary")
ax.legend()

fig.suptitle("Retrieval Score Bifurcation: Dense (~0.6) vs Hybrid (~0.03)", fontweight="bold")
fig.tight_layout()
plt.savefig(SCRIPT_DIR / "metric_audit_bifurcation.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 3. Within-Hybrid-Only Analysis
#
# Restrict to C3, C5, C6, C7. Do metrics become useful when search_type is constant?

# %%
df_hybrid = df[df["config_id"].isin(HYBRID_CONFIGS)].copy()
print(f"Hybrid-only sessions: {len(df_hybrid)} ({df_hybrid['query_id'].nunique()} queries × {len(HYBRID_CONFIGS)} configs)")

hybrid_passport_rows = []
for m in METRIC_COLS:
    row = {"metric": m}

    pivot = df_hybrid.pivot_table(index="query_id", columns="config_id", values=m)
    pivot_clean = pivot.dropna()
    if len(pivot_clean) < 10:
        row["icc_hybrid"] = np.nan
        row["within_var_hybrid"] = np.nan
        hybrid_passport_rows.append(row)
        continue

    between_var = np.var(pivot_clean.mean(axis=1))
    within_var = pivot_clean.var(axis=1).mean()
    denom = between_var + within_var
    row["icc_hybrid"] = between_var / denom if denom > 0 else np.nan
    row["within_var_hybrid"] = within_var

    # Structural dependency within hybrid (only hyde and reranking vary)
    for feat in ["has_hyde", "has_reranking"]:
        common = df_hybrid[[m, feat]].dropna()
        row[f"r_{feat}_hybrid"] = common[m].corr(common[feat]) if len(common) > 50 else np.nan

    # Quality correlation within hybrid
    for q_metric in ["factual_correctness", "faithfulness"]:
        if m == q_metric:
            row[f"r_{q_metric}_hybrid"] = 1.0
        else:
            common = df_hybrid[[m, q_metric]].dropna()
            row[f"r_{q_metric}_hybrid"] = common[m].corr(common[q_metric]) if len(common) > 50 else np.nan

    hybrid_passport_rows.append(row)

df_hybrid_passport = pd.DataFrame(hybrid_passport_rows)

# Merge with full passport
df_combined = df_passport.merge(df_hybrid_passport, on="metric", how="left")

print("\n=== HYBRID-ONLY vs FULL COMPARISON ===")
print(f"{'Metric':45s} {'ICC_all':>8s} {'ICC_hyb':>8s} {'r(fc)_all':>10s} {'r(fc)_hyb':>10s}")
print("-" * 90)
for _, r in df_combined.sort_values("icc_hybrid", ascending=True).iterrows():
    icc_h = f"{r['icc_hybrid']:.3f}" if pd.notna(r["icc_hybrid"]) else "N/A"
    r_fc_h = f"{r['r_factual_correctness_hybrid']:+.3f}" if pd.notna(r.get("r_factual_correctness_hybrid")) else "N/A"
    print(
        f"{r['metric']:45s} "
        f"{r['icc']:8.3f} "
        f"{icc_h:>8s} "
        f"{r['r_factual_correctness']:+10.3f} "
        f"{r_fc_h:>10s}"
    )

# %% [markdown]
# ## 4. SkewRoute-Style Features from Raw Retrieval Scores
#
# Compute higher-order statistics from top-k score distributions.
# Test if skewness, kurtosis, entropy predict quality better than mean/std/gap.

# %%
print("Loading raw retrieval scores from retrieval.json...")
retrieval_path = SCRIPT_DIR / "retrieval.json"

skew_rows = []
with open(retrieval_path) as f:
    for line in f:
        entry = json.loads(line)
        sid = entry["session_id"]
        qid = entry["query_id"]
        cid = entry["config_id"]

        # Pre-rerank scores
        pre_scores = [d["score"] for d in entry["retrieved_docs"]]
        # Post-rerank scores (if available)
        post_scores = [d.get("rerank_score", d.get("score", 0)) for d in entry["reranked_docs"]]

        row = {
            "session_id": sid,
            "query_id": qid,
            "config_id": cid,
        }

        # Pre-rerank distribution features
        if len(pre_scores) >= 3:
            arr = np.array(pre_scores)
            row["pre_skewness"] = scipy_stats.skew(arr)
            row["pre_kurtosis"] = scipy_stats.kurtosis(arr)
            row["pre_range"] = arr.max() - arr.min()
            row["pre_cv"] = arr.std() / arr.mean() if arr.mean() > 0 else 0
            # Entropy of normalized scores
            p = arr / arr.sum() if arr.sum() > 0 else np.ones_like(arr) / len(arr)
            row["pre_entropy"] = scipy_stats.entropy(p)
            row["pre_n_docs"] = len(pre_scores)

        # Post-rerank distribution features
        if len(post_scores) >= 3:
            arr = np.array(post_scores)
            row["post_skewness"] = scipy_stats.skew(arr)
            row["post_kurtosis"] = scipy_stats.kurtosis(arr)
            row["post_range"] = arr.max() - arr.min()
            row["post_cv"] = arr.std() / arr.mean() if arr.mean() > 0 else 0
            p = arr / arr.sum() if arr.sum() > 0 else np.ones_like(arr) / len(arr)
            row["post_entropy"] = scipy_stats.entropy(p)

        skew_rows.append(row)

df_skew = pd.DataFrame(skew_rows)
print(f"SkewRoute features: {df_skew.shape}")

# Merge with quality metrics
df_skew_merged = df_skew.merge(
    df[["session_id", "factual_correctness", "faithfulness", "ans_f1"]],
    on="session_id",
    how="left",
)

# %%
# Analyze SkewRoute feature correlations with quality
SKEW_FEATURES = [c for c in df_skew.columns if c.startswith("pre_") or c.startswith("post_")]

print("=== SKEWROUTE FEATURES: QUALITY CORRELATION (ALL CONFIGS) ===")
print(f"{'Feature':25s} {'r(fc)':>8s} {'r(fth)':>8s} {'r(f1)':>8s} {'mean':>8s} {'std':>8s}")
print("-" * 70)
for feat in SKEW_FEATURES:
    vals = df_skew_merged[feat].dropna()
    r_fc = df_skew_merged[feat].corr(df_skew_merged["factual_correctness"])
    r_fth = df_skew_merged[feat].corr(df_skew_merged["faithfulness"])
    r_f1 = df_skew_merged[feat].corr(df_skew_merged["ans_f1"])
    print(f"{feat:25s} {r_fc:+8.3f} {r_fth:+8.3f} {r_f1:+8.3f} {vals.mean():8.3f} {vals.std():8.3f}")

# %%
# SkewRoute features within hybrid configs only
df_skew_hybrid = df_skew_merged[df_skew_merged["config_id"].isin(HYBRID_CONFIGS)].copy()

print("\n=== SKEWROUTE FEATURES: QUALITY CORRELATION (HYBRID ONLY) ===")
print(f"{'Feature':25s} {'r(fc)':>8s} {'r(fth)':>8s} {'r(f1)':>8s}")
print("-" * 55)
for feat in SKEW_FEATURES:
    r_fc = df_skew_hybrid[feat].corr(df_skew_hybrid["factual_correctness"])
    r_fth = df_skew_hybrid[feat].corr(df_skew_hybrid["faithfulness"])
    r_f1 = df_skew_hybrid[feat].corr(df_skew_hybrid["ans_f1"])
    print(f"{feat:25s} {r_fc:+8.3f} {r_fth:+8.3f} {r_f1:+8.3f}")

# %%
# ICC for SkewRoute features
print("\n=== SKEWROUTE FEATURES: ICC (ALL CONFIGS) ===")
for feat in SKEW_FEATURES:
    pivot = df_skew_merged.pivot_table(index="query_id", columns="config_id", values=feat)
    pivot_clean = pivot.dropna()
    if len(pivot_clean) < 10:
        print(f"  {feat:25s}  SKIPPED (too few non-null)")
        continue
    between_var = np.var(pivot_clean.mean(axis=1))
    within_var = pivot_clean.var(axis=1).mean()
    denom = between_var + within_var
    icc = between_var / denom if denom > 0 else np.nan
    print(f"  {feat:25s}  ICC={icc:.3f}  between={between_var:.4f}  within={within_var:.4f}")

# ICC within hybrid only
print("\n=== SKEWROUTE FEATURES: ICC (HYBRID ONLY) ===")
for feat in SKEW_FEATURES:
    pivot = df_skew_hybrid.pivot_table(index="query_id", columns="config_id", values=feat)
    pivot_clean = pivot.dropna()
    if len(pivot_clean) < 10:
        print(f"  {feat:25s}  SKIPPED")
        continue
    between_var = np.var(pivot_clean.mean(axis=1))
    within_var = pivot_clean.var(axis=1).mean()
    denom = between_var + within_var
    icc = between_var / denom if denom > 0 else np.nan
    print(f"  {feat:25s}  ICC={icc:.3f}")

# %% [markdown]
# ## 5. Post-Reranking Score Distribution (Reranking Configs Only)
#
# The reranker produces scores in [0, 1] with much more spread than pre-rerank.
# If we have a probe that includes reranking (e.g., C6), do post-rerank distribution
# features predict quality?

# %%
# Focus on C6 as probe (hybrid + reranking, no HyDE — cheapest reranking config)
df_skew_c6 = df_skew_merged[df_skew_merged["config_id"] == "C6"].copy()
print(f"C6 probe sessions: {len(df_skew_c6)}")

post_feats = [f for f in SKEW_FEATURES if f.startswith("post_")]
print("\n=== C6 PROBE: POST-RERANK FEATURES vs QUALITY ===")
print(f"{'Feature':25s} {'r(fc)':>8s} {'r(fth)':>8s} {'mean':>8s} {'std':>8s}")
print("-" * 55)
for feat in post_feats:
    vals = df_skew_c6[feat].dropna()
    r_fc = df_skew_c6[feat].corr(df_skew_c6["factual_correctness"])
    r_fth = df_skew_c6[feat].corr(df_skew_c6["faithfulness"])
    print(f"{feat:25s} {r_fc:+8.3f} {r_fth:+8.3f} {vals.mean():8.3f} {vals.std():8.3f}")

# Can C6 post-rerank features predict whether C7 would do better?
# (i.e., whether adding HyDE on top of C6 improves quality)
df_c6_quality = df[df["config_id"] == "C6"][["query_id", "factual_correctness"]].rename(
    columns={"factual_correctness": "fc_c6"}
)
df_c7_quality = df[df["config_id"] == "C7"][["query_id", "factual_correctness"]].rename(
    columns={"factual_correctness": "fc_c7"}
)
df_compare = df_c6_quality.merge(df_c7_quality, on="query_id")
df_compare["c7_better"] = (df_compare["fc_c7"] > df_compare["fc_c6"]).astype(int)

df_compare = df_compare.merge(
    df_skew_c6[["query_id"] + post_feats].drop_duplicates(subset=["query_id"]),
    on="query_id",
    how="inner",
)

print(f"\n=== C6 POST-RERANK FEATURES: PREDICT 'C7 BETTER THAN C6' ===")
print(f"C7 better than C6: {df_compare['c7_better'].mean():.1%} of queries")
for feat in post_feats:
    r = df_compare[feat].corr(df_compare["c7_better"])
    print(f"  {feat:25s}  r(c7_better)={r:+.3f}")

# %% [markdown]
# ## 6. Summary Visualization

# %%
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# Panel A: Metric passport — ICC vs structural dependency
ax = axes[0, 0]
colors_cat = {
    "ROUTING POTENTIAL": "#2ecc71",
    "MIXED": "#f39c12",
    "NO QUALITY SIGNAL": "#95a5a6",
    "QUERY-DOMINATED": "#3498db",
    "STRUCTURALLY CONFOUNDED": "#e74c3c",
}
for cat, group in df_passport.groupby("category"):
    ax.scatter(group["icc"], group["struct_max_abs_r"],
               label=cat, color=colors_cat.get(cat, "gray"), s=60, alpha=0.7)
    for _, r in group.iterrows():
        ax.annotate(r["metric"].replace("retrieval_pre_", "ret_pre_").replace("retrieval_post_", "ret_post_"),
                     (r["icc"], r["struct_max_abs_r"]),
                     fontsize=5, alpha=0.7, rotation=15)
ax.axhline(y=0.5, color="red", linestyle="--", alpha=0.3, label="structural threshold")
ax.axvline(x=0.8, color="blue", linestyle="--", alpha=0.3, label="query-dominated threshold")
ax.set_xlabel("ICC (higher = query dominates)")
ax.set_ylabel("|r| with config feature (higher = structurally tied)")
ax.set_title("A) Metric Passport: ICC vs Structural Dependency")
ax.legend(fontsize=6, loc="upper left")

# Panel B: Quality correlation for all metrics
ax = axes[0, 1]
df_sorted = df_passport.sort_values("r_factual_correctness")
colors_bar = [colors_cat.get(c, "gray") for c in df_sorted["category"]]
ax.barh(df_sorted["metric"], df_sorted["r_factual_correctness"], color=colors_bar, alpha=0.7)
ax.axvline(x=0, color="black", linewidth=0.5)
ax.axvline(x=0.1, color="green", linewidth=0.5, linestyle="--", alpha=0.5)
ax.axvline(x=-0.1, color="green", linewidth=0.5, linestyle="--", alpha=0.5)
ax.set_xlabel("r(factual_correctness)")
ax.set_title("B) Quality Correlation (all metrics)")
ax.tick_params(axis="y", labelsize=6)

# Panel C: ICC comparison full vs hybrid-only
ax = axes[1, 0]
compare_cols = df_combined[["metric", "icc", "icc_hybrid"]].dropna(subset=["icc_hybrid"])
x = np.arange(len(compare_cols))
width = 0.35
ax.barh(x - width / 2, compare_cols["icc"], width, label="All 8 configs", alpha=0.7)
ax.barh(x + width / 2, compare_cols["icc_hybrid"], width, label="Hybrid only (C3/C5/C6/C7)", alpha=0.7)
ax.set_yticks(x)
ax.set_yticklabels(compare_cols["metric"], fontsize=5)
ax.set_xlabel("ICC")
ax.set_title("C) ICC: All Configs vs Hybrid Only")
ax.legend(fontsize=7)

# Panel D: SkewRoute feature correlations
ax = axes[1, 1]
skew_corrs = []
for feat in SKEW_FEATURES:
    r_fc = df_skew_merged[feat].corr(df_skew_merged["factual_correctness"])
    r_fth = df_skew_merged[feat].corr(df_skew_merged["faithfulness"])
    skew_corrs.append({"feature": feat, "r_fc": r_fc, "r_fth": r_fth})
df_skew_corrs = pd.DataFrame(skew_corrs).sort_values("r_fc")
x = np.arange(len(df_skew_corrs))
ax.barh(x - width / 2, df_skew_corrs["r_fc"], width, label="r(fc)", alpha=0.7)
ax.barh(x + width / 2, df_skew_corrs["r_fth"], width, label="r(faithfulness)", alpha=0.7)
ax.set_yticks(x)
ax.set_yticklabels(df_skew_corrs["feature"], fontsize=7)
ax.axvline(x=0, color="black", linewidth=0.5)
ax.set_xlabel("Pearson r")
ax.set_title("D) SkewRoute Features: Quality Correlation")
ax.legend(fontsize=7)

fig.suptitle("Performance Metric Audit — HotPotQA (1200 queries × 8 configs)",
             fontsize=13, fontweight="bold")
fig.tight_layout()
plt.savefig(SCRIPT_DIR / "metric_audit_summary.png", dpi=150, bbox_inches="tight")
plt.show()

# %%
# Final summary
print("\n" + "=" * 80)
print("FINAL SUMMARY")
print("=" * 80)

routing_potential = df_passport[df_passport["category"] == "ROUTING POTENTIAL"]["metric"].tolist()
confounded = df_passport[df_passport["category"] == "STRUCTURALLY CONFOUNDED"]["metric"].tolist()
query_dom = df_passport[df_passport["category"] == "QUERY-DOMINATED"]["metric"].tolist()
no_signal = df_passport[df_passport["category"] == "NO QUALITY SIGNAL"]["metric"].tolist()

print(f"\nMetrics with routing potential ({len(routing_potential)}): {routing_potential}")
print(f"Structurally confounded ({len(confounded)}): {confounded}")
print(f"Query-dominated ({len(query_dom)}): {query_dom}")
print(f"No quality signal ({len(no_signal)}): {no_signal}")

# Best SkewRoute feature correlation
best_skew_fc = max(SKEW_FEATURES, key=lambda f: abs(df_skew_merged[f].corr(df_skew_merged["factual_correctness"])))
best_r = df_skew_merged[best_skew_fc].corr(df_skew_merged["factual_correctness"])
print(f"\nBest SkewRoute feature: {best_skew_fc} (r={best_r:+.3f} with fc)")
print(f"  → {'Promising (|r| > 0.1)' if abs(best_r) > 0.1 else 'Negligible (|r| < 0.1)'}")

print("\nConclusion: ", end="")
if abs(best_r) > 0.1:
    print("SkewRoute features show weak but non-negligible quality correlation.")
    print("Consider adding to probe feature set (Model 41).")
else:
    print("No performance metric — including SkewRoute distribution features —")
    print("provides a usable routing signal. The routing bottleneck is not in")
    print("metric choice but in the fundamental disconnect between retrieval")
    print("scores and answer quality (r < 0.15).")
    print("\nNext steps require NEW signals: self-evaluation, answer consistency,")
    print("or reference-free NLI checks.")

# %%
