# %% [markdown]
# # E7: Stage 2 Feature Importance (V2)
#
# Train RF on V2 features (23 query + 5 retrieval) for reranking prediction.
# Plot top 10, highlighting retrieval features.

# %%
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    FEATURE_SETS,
    RETRIEVAL_PRE_COLS,
    available_cols,
    build_stage2_features,
    ensure_bool_int,
    extract_search_specific_retrieval,
    load_experiment_data,
    train_gbt_two_models,
)

SCRIPT_DIR = Path(__file__).resolve().parent
PLOTS_DIR = SCRIPT_DIR / "output" / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

# %%
# ============================================================
#  DATA (same as E7)
# ============================================================
df_train, df_sessions, df_labels = load_experiment_data("fc_faith")
df_dense_ret, df_hybrid_ret = extract_search_specific_retrieval(df_sessions)

fset = FEATURE_SETS["full"]
num_cols = available_cols(df_train, fset["num"])
bool_cols = available_cols(df_train, fset["bool"])
cat_cols = available_cols(df_train, fset["cat"])
feature_cols = num_cols + bool_cols + cat_cols

X_stage1 = df_train[feature_cols].copy()
ensure_bool_int(X_stage1, bool_cols)

y_hybrid = df_train["needs_hybrid"].values
y_rerank = df_train["needs_reranking"].values
y_strat = df_train["label"].values

# %%
# ============================================================
#  STAGE 1: get OOF p_hybrid from RF (best Stage 1 model)
# ============================================================
stage1_results = train_gbt_two_models(
    X_stage1, y_hybrid, y_rerank, y_strat, num_cols, bool_cols, cat_cols,
)
p_hybrid_rf = stage1_results["RF"]["p_hybrid"]

# %%
# ============================================================
#  STAGE 2 V2: RF feature importance on retrieval + query
# ============================================================
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_sample_weight

from common import N_SPLITS, make_preprocessor

SEED = 42

X_s2 = build_stage2_features(
    df_train, df_dense_ret, df_hybrid_ret,
    p_hybrid_oof=p_hybrid_rf,
    query_feature_cols=feature_cols,
)

num_s2 = available_cols(X_s2, RETRIEVAL_PRE_COLS + num_cols)
bool_s2 = available_cols(X_s2, bool_cols)
cat_s2 = available_cols(X_s2, cat_cols)
all_s2_features = num_s2 + bool_s2 + cat_s2

print(f"Stage 2 V2 features: {len(all_s2_features)}")
print(f"  num: {len(num_s2)}, bool: {len(bool_s2)}, cat: {len(cat_s2)}")

# Train RF with 5-fold CV, aggregate feature importances per original feature
skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

# Use original feature names (before one-hot encoding) and aggregate
# importances back to original features
fold_importances = []

for fold_i, (tr_idx, te_idx) in enumerate(skf.split(X_s2, y_strat)):
    X_tr = X_s2.iloc[tr_idx][all_s2_features]
    y_tr = y_rerank[tr_idx]

    pre_fold = make_preprocessor(num_s2, bool_s2, cat_s2)
    X_tr_t = pre_fold.fit_transform(X_tr)

    transformed_names = pre_fold.get_feature_names_out()
    clean_names = [n.split("__", 1)[-1] if "__" in n else n for n in transformed_names]

    rf = RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1)
    sw = compute_sample_weight("balanced", y_tr)
    rf.fit(X_tr_t, y_tr, sample_weight=sw)

    # Map back to original features (sum one-hot encoded importances)
    imp_map = {}
    for name, imp in zip(clean_names, rf.feature_importances_):
        # One-hot names look like "feature_value", map back to original
        orig = name
        for col in all_s2_features:
            if name == col or name.startswith(col + "_"):
                orig = col
                break
        imp_map[orig] = imp_map.get(orig, 0.0) + imp
    fold_importances.append(imp_map)
    print(f"  Fold {fold_i+1}/{N_SPLITS} done")

# Average across folds
all_features_seen = sorted(set().union(*fold_importances))
mean_imp = {f: np.mean([fi.get(f, 0.0) for fi in fold_importances]) for f in all_features_seen}
df_imp = pd.DataFrame({"feature": list(mean_imp.keys()), "importance": list(mean_imp.values())})
df_imp = df_imp.sort_values("importance", ascending=False)

print("\nAll features by importance:")
print(df_imp.to_string(index=False))

# %%
# ============================================================
#  PLOT: Top 10 features, retrieval highlighted
# ============================================================
RETRIEVAL_SET = set(RETRIEVAL_PRE_COLS)

READABLE = {
    "q_has_logical_operator": "has logical op.",
    "q_emb_sim_gap_top1_top2": "emb. sim gap (1-2)",
    "q_content_word_ratio": "content word ratio",
    "q_multi_entity": "multi-entity",
    "q_has_number_entity": "has number entity",
    "q_len_chars": "query length (chars)",
    "q_ner_count": "NER count",
    "q_is_definition": "is definition",
    "q_emb_top2_sim_to_centroid": "emb. top-2 sim",
    "constraint_count": "constraint count",
    "q_len_tokens": "query length (tokens)",
    "q_has_date_entity": "has date entity",
    "q_np_count": "noun phrase count",
    "reasoning_marker": "reasoning marker",
    "has_code": "has code",
    "num_sentences": "num. sentences",
    "q_emb_top1_sim_to_centroid": "emb. top-1 sim",
    "q_emb_norm": "emb. norm",
    "q_ner_type_diversity": "NER type diversity",
    "q_is_list_request": "is list request",
    "has_math": "has math",
    "retrieval_pre_top1_score": "retrieval top-1 score",
    "retrieval_pre_topk_mean_score": "retrieval top-k mean",
    "retrieval_pre_topk_std_score": "retrieval top-k std",
    "retrieval_pre_score_gap_1_2": "retrieval score gap (1-2)",
    "retrieval_pre_num_unique_sources": "retrieval source diversity",
}

top10 = df_imp.head(10).copy()
top10 = top10.iloc[::-1]  # ascending order for horizontal bars

labels = [READABLE.get(f, f) for f in top10["feature"]]
is_retrieval = [f in RETRIEVAL_SET for f in top10["feature"]]
colors = ["#e67e22" if r else "#2c3e50" for r in is_retrieval]

fig, ax = plt.subplots(figsize=(5, 4))
ax.barh(range(len(top10)), top10["importance"].values, color=colors, height=0.7,
        alpha=0.85, edgecolor="white", linewidth=0.5)
ax.set_yticks(range(len(top10)))
ax.set_yticklabels(labels, fontsize=8)
ax.set_xlabel("RF feature importance (Gini)")

# Frameless style
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["left"].set_visible(False)
ax.spines["bottom"].set_edgecolor("black")
ax.spines["bottom"].set_linewidth(0.8)
ax.xaxis.grid(True, alpha=0.3)
ax.yaxis.grid(False)
ax.tick_params(axis="y", rotation=0, length=0)

# Legend
has_retrieval_in_top10 = any(is_retrieval)
handles = [Patch(color="#2c3e50", label="Query features")]
if has_retrieval_in_top10:
    handles.append(Patch(color="#e67e22", label="Retrieval features"))
ax.legend(handles=handles, fontsize=8, loc="lower right", frameon=False)

plt.tight_layout()
for ext in ["pdf", "png"]:
    path = PLOTS_DIR / f"fig_e7_feature_importance.{ext}"
    fig.savefig(path, dpi=300, bbox_inches="tight")
print(f"Saved: {PLOTS_DIR / 'fig_e7_feature_importance'}")
plt.show()

# %%
# Print summary
n_retrieval_top10 = sum(is_retrieval)
print(f"\nRetrieval features in top 10: {n_retrieval_top10}/5")
if n_retrieval_top10 > 0:
    ret_in_top = [(f, i) for f, i in zip(top10["feature"][::-1], top10["importance"][::-1].values) if f in RETRIEVAL_SET]
    for f, i in ret_in_top:
        print(f"  {READABLE.get(f, f)}: {i:.4f}")
