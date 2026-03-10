# %% [markdown]
# # E5: Two Separate NNs with Energy-Aware Loss
#
# Two independent single-head MLPs — one for hybrid, one for reranking.
# No shared backbone (avoids coupled gradient interference).
#
# Energy-aware loss: BCE + alpha * delta * sigmoid(logit).mean()
# - delta_hybrid: marginal energy cost of switching to hybrid search
# - delta_rerank: marginal energy cost of adding reranking
# - alpha: sweep [0.0, 0.05, 0.1, 0.2, 0.5]
#
# At inference: utility scoring with lambda sweep (same as GBT experiments).
# Tests full handcrafted features + optional PCA embeddings ablation.

# %%
import sys
from pathlib import Path
import json

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    ALPHA_GRID,
    FEATURE_SETS,
    LAMBDA_GRID,
    available_cols,
    compute_energy_deltas,
    ensure_bool_int,
    full_evaluation,
    load_experiment_data,
    train_nn_two_models,
)

OUT_DIR = Path(__file__).resolve().parent
HOTPOT_DIR = OUT_DIR.parent
EMB_FILE = HOTPOT_DIR / "4-prefeatures" / "query_embeddings.npy"
EMB_IDS_FILE = HOTPOT_DIR / "4-prefeatures" / "query_ids_embeddings.json"

# %%
# ============================================================
#  DATA
# ============================================================
df_train, df_sessions, df_labels = load_experiment_data("fc_faith")

fset = FEATURE_SETS["full"]
num_cols = available_cols(df_train, fset["num"])
bool_cols = available_cols(df_train, fset["bool"])
cat_cols = available_cols(df_train, fset["cat"])
ensure_bool_int(df_train, bool_cols)

query_ids = df_train["query_id"].values
y_hybrid = df_train["needs_hybrid"].values
y_rerank = df_train["needs_reranking"].values
y_strat = df_train["label"].values

delta_h, delta_r = compute_energy_deltas(df_sessions)
print(f"Queries: {len(df_train)}")
print(f"Energy deltas: hybrid={delta_h:.3f}, rerank={delta_r:.3f}")
print(f"Label dist:\n{df_train['label'].value_counts().sort_index().to_string()}")

# Load embeddings
X_emb = None
if EMB_FILE.exists() and EMB_IDS_FILE.exists():
    raw_emb = np.load(EMB_FILE)
    emb_ids = json.loads(EMB_IDS_FILE.read_text())
    emb_lookup = {qid: i for i, qid in enumerate(emb_ids)}
    emb_idx = [emb_lookup[qid] for qid in query_ids]
    X_emb = raw_emb[emb_idx]
    print(f"Embeddings loaded: {X_emb.shape}")

# %%
# ============================================================
#  TRAIN — handcrafted only
# ============================================================
print("\n" + "#" * 70)
print("  HANDCRAFTED FEATURES ONLY")
print("#" * 70)

nn_hc_results = train_nn_two_models(
    df_train, y_hybrid, y_rerank, y_strat,
    num_cols, bool_cols, cat_cols,
    delta_h, delta_r,
    alpha_grid=ALPHA_GRID,
    X_emb=None,
)

# Rename keys with suffix
nn_hc_results = {f"{k}_hc": v for k, v in nn_hc_results.items()}

# %%
# ============================================================
#  TRAIN — handcrafted + PCA embeddings
# ============================================================
nn_emb_results = {}
if X_emb is not None:
    print("\n" + "#" * 70)
    print("  HANDCRAFTED + PCA EMBEDDINGS (32D)")
    print("#" * 70)

    nn_emb_results = train_nn_two_models(
        df_train, y_hybrid, y_rerank, y_strat,
        num_cols, bool_cols, cat_cols,
        delta_h, delta_r,
        alpha_grid=ALPHA_GRID,
        X_emb=X_emb,
        pca_dim=32,
    )
    nn_emb_results = {f"{k}_emb": v for k, v in nn_emb_results.items()}

# %%
# ============================================================
#  EVALUATE
# ============================================================
all_model_results = {**nn_hc_results, **nn_emb_results}

df_results = full_evaluation(
    query_ids, all_model_results, df_sessions, df_labels,
    lambda_grid=LAMBDA_GRID, experiment_name="E5: NN Energy",
)

out_path = OUT_DIR / "E5_results.csv"
df_results.to_csv(out_path, index=False)
print(f"\nSaved: {out_path}")

print("\nTop 20 policies by config_acc:")
top = df_results.sort_values("config_acc", ascending=False).head(20)
print(top[["policy", "config_acc", "config_f1_macro", "pass_rate", "mean_energy_j"]].to_string(index=False))

# %%
