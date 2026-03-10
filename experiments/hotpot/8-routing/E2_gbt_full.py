# %% [markdown]
# # E2: GBT with Full Handcrafted Features (23)
#
# Two separate GBT models (hybrid + rerank) with all handcrafted
# query features + semantic features.
# Feature set: 12 numeric + 9 boolean + 2 categorical = ~23 features.
# Energy-aware via utility scoring (lambda sweep) at inference.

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
    full_evaluation,
    load_experiment_data,
    train_gbt_two_models,
)

OUT_DIR = Path(__file__).resolve().parent

# %%
# ============================================================
#  DATA
# ============================================================
df_train, df_sessions, df_labels = load_experiment_data("fc_faith")

fset = FEATURE_SETS["full"]
num_cols = available_cols(df_train, fset["num"])
bool_cols = available_cols(df_train, fset["bool"])
cat_cols = available_cols(df_train, fset["cat"])
feature_cols = num_cols + bool_cols + cat_cols

X = df_train[feature_cols].copy()
ensure_bool_int(X, bool_cols)

query_ids = df_train["query_id"].values
y_hybrid = df_train["needs_hybrid"].values
y_rerank = df_train["needs_reranking"].values
y_strat = df_train["label"].values

print(f"Queries: {len(df_train)}")
print(f"Features: {len(feature_cols)} (num={len(num_cols)}, bool={len(bool_cols)}, cat={len(cat_cols)})")
print(f"Label dist:\n{df_train['label'].value_counts().sort_index().to_string()}")
print(f"needs_hybrid: {y_hybrid.mean():.3f}, needs_reranking: {y_rerank.mean():.3f}")

# %%
# ============================================================
#  TRAIN
# ============================================================
model_results = train_gbt_two_models(
    X, y_hybrid, y_rerank, y_strat, num_cols, bool_cols, cat_cols,
)

# %%
# ============================================================
#  EVALUATE
# ============================================================
df_results = full_evaluation(
    query_ids, model_results, df_sessions, df_labels,
    lambda_grid=LAMBDA_GRID, experiment_name="E2: GBT Full",
)

out_path = OUT_DIR / "E2_results.csv"
df_results.to_csv(out_path, index=False)
print(f"\nSaved: {out_path}")

print("\nTop 15 policies by config_acc:")
top = df_results.sort_values("config_acc", ascending=False).head(15)
print(top[["policy", "config_acc", "config_f1_macro", "pass_rate", "mean_energy_j"]].to_string(index=False))

# %%
