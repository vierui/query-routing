# %% [markdown]
# # E6: Two Separate NNs with Energy-Aware Loss + Richer Labels
#
# Same architecture as E5 but with richer oracle labels:
# pass if fc >= 0.7 AND faith >= 0.7 AND sup_f1 >= 0.3.
#
# Tests whether better label construction combined with
# energy-aware training yields improved routing.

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
#  DATA — richer labels
# ============================================================
df_train, df_sessions, df_labels = load_experiment_data("fc_faith_sup")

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
print(f"Label dist (fc+faith+sup_f1):\n{df_train['label'].value_counts().sort_index().to_string()}")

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
print("  HANDCRAFTED FEATURES ONLY (rich labels)")
print("#" * 70)

nn_hc_results = train_nn_two_models(
    df_train, y_hybrid, y_rerank, y_strat,
    num_cols, bool_cols, cat_cols,
    delta_h, delta_r,
    alpha_grid=ALPHA_GRID,
    X_emb=None,
)
nn_hc_results = {f"{k}_hc": v for k, v in nn_hc_results.items()}

# %%
# ============================================================
#  TRAIN — handcrafted + PCA embeddings
# ============================================================
nn_emb_results = {}
if X_emb is not None:
    print("\n" + "#" * 70)
    print("  HANDCRAFTED + PCA EMBEDDINGS 32D (rich labels)")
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
    lambda_grid=LAMBDA_GRID, experiment_name="E6: NN Rich",
)

out_path = OUT_DIR / "E6_results.csv"
df_results.to_csv(out_path, index=False)
print(f"\nSaved: {out_path}")

print("\nTop 20 policies by config_acc:")
top = df_results.sort_values("config_acc", ascending=False).head(20)
print(top[["policy", "config_acc", "config_f1_macro", "pass_rate", "mean_energy_j"]].to_string(index=False))

# %%
