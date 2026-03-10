# %% [markdown]
# # E4: GBT with Richer Labels (fc + faith + sup_f1)
#
# Same two-model GBT approach but with richer oracle labels:
# A config "passes" if fc >= 0.7 AND faith >= 0.7 AND sup_f1 >= 0.3.
# sup_f1 measures supporting fact retrieval quality — directly relevant
# since routing changes the retrieval strategy.
#
# Tests all three feature sets to measure label impact across feature dims.

# %%
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    FEATURE_SETS,
    LAMBDA_GRID,
    available_cols,
    ensure_bool_int,
    extract_probe_features,
    full_evaluation,
    load_experiment_data,
    train_gbt_two_models,
)

OUT_DIR = Path(__file__).resolve().parent

# %%
# ============================================================
#  DATA — richer labels
# ============================================================
df_train, df_sessions, df_labels = load_experiment_data("fc_faith_sup")

# Add probe features (needed for "probe" feature set)
probe_df = extract_probe_features(df_sessions)
df_train = df_train.merge(probe_df, on="query_id", how="left")

query_ids = df_train["query_id"].values
y_hybrid = df_train["needs_hybrid"].values
y_rerank = df_train["needs_reranking"].values
y_strat = df_train["label"].values

print(f"Queries: {len(df_train)}")
print(f"Label dist (fc+faith+sup_f1):\n{df_train['label'].value_counts().sort_index().to_string()}")
print(f"needs_hybrid: {y_hybrid.mean():.3f}, needs_reranking: {y_rerank.mean():.3f}")

# %%
# ============================================================
#  TRAIN + EVALUATE — all three feature sets
# ============================================================
all_results = []

for fset_name in ["minimal", "full", "probe"]:
    print(f"\n{'#'*70}")
    print(f"  FEATURE SET: {fset_name}")
    print(f"{'#'*70}")

    fset = FEATURE_SETS[fset_name]
    num_cols = available_cols(df_train, fset["num"])
    bool_cols = available_cols(df_train, fset["bool"])
    cat_cols = available_cols(df_train, fset["cat"])
    feature_cols = num_cols + bool_cols + cat_cols

    X = df_train[feature_cols].copy()
    ensure_bool_int(X, bool_cols)

    print(f"Features: {len(feature_cols)} (num={len(num_cols)}, bool={len(bool_cols)}, cat={len(cat_cols)})")

    model_results = train_gbt_two_models(
        X, y_hybrid, y_rerank, y_strat, num_cols, bool_cols, cat_cols,
    )

    df_res = full_evaluation(
        query_ids, model_results, df_sessions, df_labels,
        lambda_grid=LAMBDA_GRID,
        experiment_name=f"E4: Rich-{fset_name}",
    )
    all_results.append(df_res)

# %%
# ============================================================
#  SAVE
# ============================================================
df_all = pd.concat(all_results, ignore_index=True)
# Deduplicate baselines (same across feature sets)
baselines = df_all[df_all["strategy"] == "Baseline"].drop_duplicates(subset=["policy"])
models = df_all[df_all["strategy"] != "Baseline"]
df_all = pd.concat([baselines, models], ignore_index=True)

out_path = OUT_DIR / "E4_results.csv"
df_all.to_csv(out_path, index=False)
print(f"\nSaved: {out_path}")

print("\nTop 15 policies by config_acc:")
top = df_all.sort_values("config_acc", ascending=False).head(15)
print(top[["policy", "strategy", "config_acc", "config_f1_macro", "pass_rate", "mean_energy_j"]].to_string(index=False))

# %%
