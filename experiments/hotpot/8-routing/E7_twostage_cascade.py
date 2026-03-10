# %% [markdown]
# # E7: Two-Stage Cascade Router
#
# Sequential cascade architecture:
# 1. Stage 1: Predict search_type (dense vs hybrid) from query features
# 2. Execute retrieval with predicted search type
# 3. Stage 2: Predict reranking from search-type-specific retrieval quality
#
# Variants:
# - V1: Stage 2 uses retrieval features only (5 features)
# - V2: Stage 2 uses retrieval + query features (28 features)

# %%
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    FEATURE_SETS,
    LAMBDA_GRID,
    RETRIEVAL_PRE_COLS,
    available_cols,
    build_stage2_features,
    ensure_bool_int,
    extract_search_specific_retrieval,
    full_evaluation,
    load_experiment_data,
    train_gbt_two_models,
    train_stage2_rerank,
)

OUT_DIR = Path(__file__).resolve().parent

# %%
# ============================================================
#  DATA
# ============================================================
df_train, df_sessions, df_labels = load_experiment_data("fc_faith")

# Extract search-type-specific retrieval features
df_dense_ret, df_hybrid_ret = extract_search_specific_retrieval(df_sessions)

# Stage 1 features: full query features (same as E2)
fset = FEATURE_SETS["full"]
num_cols = available_cols(df_train, fset["num"])
bool_cols = available_cols(df_train, fset["bool"])
cat_cols = available_cols(df_train, fset["cat"])
feature_cols = num_cols + bool_cols + cat_cols

X_stage1 = df_train[feature_cols].copy()
ensure_bool_int(X_stage1, bool_cols)

query_ids = df_train["query_id"].values
y_hybrid = df_train["needs_hybrid"].values
y_rerank = df_train["needs_reranking"].values
y_strat = df_train["label"].values

print(f"Queries: {len(df_train)}")
print(f"Stage 1 features: {len(feature_cols)} (num={len(num_cols)}, bool={len(bool_cols)}, cat={len(cat_cols)})")
print(f"Label dist:\n{df_train['label'].value_counts().sort_index().to_string()}")
print(f"needs_hybrid: {y_hybrid.mean():.3f}, needs_reranking: {y_rerank.mean():.3f}")

# %%
# ============================================================
#  STAGE 1: SEARCH TYPE ROUTER (query features only)
# ============================================================
print("\n" + "=" * 80)
print("STAGE 1: Search type prediction (query features)")
print("=" * 80)

stage1_results = train_gbt_two_models(
    X_stage1, y_hybrid, y_rerank, y_strat, num_cols, bool_cols, cat_cols,
)

# Extract OOF p_hybrid per Stage 1 model
stage1_p_hybrid = {
    name: probs["p_hybrid"] for name, probs in stage1_results.items()
}

# %%
# ============================================================
#  STAGE 2 VARIANT 1: Retrieval features only (5 features)
# ============================================================
cascade_results = {}

print("\n" + "=" * 80)
print("STAGE 2 VARIANT 1: Retrieval features only")
print("=" * 80)

for s1_name, p_hybrid_oof in stage1_p_hybrid.items():
    print(f"\n--- Stage1={s1_name}, V1=retrieval_only ---")

    X_s2 = build_stage2_features(
        df_train, df_dense_ret, df_hybrid_ret,
        p_hybrid_oof=p_hybrid_oof,
    )

    num_s2 = available_cols(X_s2, RETRIEVAL_PRE_COLS)
    print(f"  Stage 2 features: {len(num_s2)} retrieval")

    s2_results = train_stage2_rerank(X_s2, y_rerank, y_strat, num_s2, [], [])

    for s2_name, s2_probs in s2_results.items():
        tag = f"{s1_name}_S1+{s2_name}_S2_V1"
        cascade_results[tag] = {
            "p_hybrid": p_hybrid_oof,
            "p_rerank": s2_probs["p_rerank"],
        }

# %%
# ============================================================
#  STAGE 2 VARIANT 2: Retrieval + query features (28 features)
# ============================================================
print("\n" + "=" * 80)
print("STAGE 2 VARIANT 2: Retrieval + query features")
print("=" * 80)

for s1_name, p_hybrid_oof in stage1_p_hybrid.items():
    print(f"\n--- Stage1={s1_name}, V2=retrieval+query ---")

    X_s2 = build_stage2_features(
        df_train, df_dense_ret, df_hybrid_ret,
        p_hybrid_oof=p_hybrid_oof,
        query_feature_cols=feature_cols,
    )

    num_s2 = available_cols(X_s2, RETRIEVAL_PRE_COLS + num_cols)
    bool_s2 = available_cols(X_s2, bool_cols)
    cat_s2 = available_cols(X_s2, cat_cols)
    print(f"  Stage 2 features: {len(num_s2)} num + {len(bool_s2)} bool + {len(cat_s2)} cat")

    s2_results = train_stage2_rerank(X_s2, y_rerank, y_strat, num_s2, bool_s2, cat_s2)

    for s2_name, s2_probs in s2_results.items():
        tag = f"{s1_name}_S1+{s2_name}_S2_V2"
        cascade_results[tag] = {
            "p_hybrid": p_hybrid_oof,
            "p_rerank": s2_probs["p_rerank"],
        }

# %%
# ============================================================
#  EVALUATE
# ============================================================
df_results = full_evaluation(
    query_ids, cascade_results, df_sessions, df_labels,
    lambda_grid=LAMBDA_GRID, experiment_name="E7: Cascade",
)

out_path = OUT_DIR / "E7_results.csv"
df_results.to_csv(out_path, index=False)
print(f"\nSaved: {out_path}")

print("\nTop 20 policies by config_acc:")
top = df_results.sort_values("config_acc", ascending=False).head(20)
print(top[["policy", "config_acc", "config_f1_macro", "pass_rate", "mean_energy_j"]].to_string(index=False))

# %%
# ============================================================
#  COMPARISON WITH E2 BASELINE
# ============================================================
e2_path = OUT_DIR / "E2_results.csv"
if e2_path.exists():
    df_e2 = pd.read_csv(e2_path)
    e2_learned = df_e2[df_e2["strategy"] == "E2: GBT Full"]
    e2_best = e2_learned.sort_values("config_acc", ascending=False).iloc[0]

    e7_learned = df_results[df_results["strategy"] == "E7: Cascade"]
    e7_best = e7_learned.sort_values("config_acc", ascending=False).iloc[0]

    print("\n" + "=" * 80)
    print("COMPARISON: E2 (Simultaneous) vs E7 (Cascade)")
    print("=" * 80)
    print(f"\nE2 Best: {e2_best['policy']}")
    print(f"  config_acc:      {e2_best['config_acc']:.4f}")
    print(f"  config_f1_macro: {e2_best['config_f1_macro']:.4f}")
    print(f"  mean_energy_j:   {e2_best['mean_energy_j']:.2f}")

    print(f"\nE7 Best: {e7_best['policy']}")
    print(f"  config_acc:      {e7_best['config_acc']:.4f}")
    print(f"  config_f1_macro: {e7_best['config_f1_macro']:.4f}")
    print(f"  mean_energy_j:   {e7_best['mean_energy_j']:.2f}")

    delta = (e7_best["config_acc"] - e2_best["config_acc"]) * 100
    print(f"\nDelta config_acc: {delta:+.2f}pp")

    # V1 vs V2 comparison
    v1_rows = e7_learned[e7_learned["policy"].str.contains("_V1")]
    v2_rows = e7_learned[e7_learned["policy"].str.contains("_V2")]
    if len(v1_rows) > 0 and len(v2_rows) > 0:
        v1_best = v1_rows.sort_values("config_acc", ascending=False).iloc[0]
        v2_best = v2_rows.sort_values("config_acc", ascending=False).iloc[0]
        print(f"\nV1 (retrieval only) best: {v1_best['policy']} → {v1_best['config_acc']:.4f}")
        print(f"V2 (retrieval+query) best: {v2_best['policy']} → {v2_best['config_acc']:.4f}")

# %%
