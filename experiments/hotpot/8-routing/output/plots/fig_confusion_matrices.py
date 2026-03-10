# %% [markdown]
# # Strategy Survey Figures (S1–S5)
# Regenerates OOF predictions and plots visual diagnostics for each strategy.

# %%
import sys
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn.base
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_sample_weight

# Resolve nohyde_common location
_MODELS_DIR = Path(__file__).resolve().parents[5] / "router" / "models"
if str(_MODELS_DIR) not in sys.path:
    sys.path.insert(0, str(_MODELS_DIR))

from nohyde_common import (
    NOHYDE_CONFIGS,
    NOHYDE_CONFIG_IDS,
    N_SPLITS,
    QUERY_BOOL_FEATURES,
    QUERY_CAT_FEATURES,
    QUERY_NUM_FEATURES,
    SEMANTIC_CAT_FEATURES,
    SEMANTIC_NUM_FEATURES,
    TAU_C,
    TAU_F,
    available_cols,
    build_nohyde_labels,
    build_train_frame,
    energy_order,
    ensure_bool_int,
    get_models,
    label_dir_from_here,
    load_nohyde_data,
    make_preprocessor,
    normalized_energy_penalty,
    pass_matrix,
    pick_argmax_tiebreak,
)

OUT_DIR = Path(__file__).resolve().parent
LABEL_DIR = label_dir_from_here(__file__)
CONFIG_LABELS = [f"$\\mathbf{{{c}}}$" for c in NOHYDE_CONFIG_IDS]

# %%
# ============================================================
#  DATA
# ============================================================
df_features, df_sessions = load_nohyde_data(LABEL_DIR)
df_labels = build_nohyde_labels(df_sessions)
df_train = build_train_frame(df_features, df_labels)

num_cols = available_cols(df_train, QUERY_NUM_FEATURES + SEMANTIC_NUM_FEATURES)
bool_cols = available_cols(df_train, QUERY_BOOL_FEATURES)
cat_cols = available_cols(df_train, QUERY_CAT_FEATURES + SEMANTIC_CAT_FEATURES)
feature_cols = num_cols + bool_cols + cat_cols

X = df_train[feature_cols].copy()
ensure_bool_int(X, bool_cols)
query_ids = df_train["query_id"].values
groups = df_train["query_id"]
oracle_map = df_labels.set_index("query_id")["label"].to_dict()

print(f"Queries: {len(df_train)}")
print(f"Label distribution:\n{df_train['label'].value_counts().sort_index().to_string()}")


# %%
# ============================================================
#  PLOTTING HELPER
# ============================================================
def plot_confusion_matrix(cm, title, out_name):
    """Plot a row-normalized confusion matrix with counts as annotations."""
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    # Build annotation strings: count + percentage
    annot = np.empty_like(cm, dtype=object)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            annot[i, j] = f"{cm[i, j]}\n({cm_norm[i, j]:.0%})"

    fig, ax = plt.subplots(figsize=(4, 3.5))
    sns.heatmap(
        cm_norm,
        annot=annot,
        fmt="",
        cmap="Blues",
        vmin=0,
        vmax=1,
        xticklabels=CONFIG_LABELS,
        yticklabels=CONFIG_LABELS,
        linewidths=0.5,
        linecolor="white",
        cbar_kws={"label": "Row proportion"},
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True (oracle)")
    ax.set_title(title, fontsize=11)
    ax.tick_params(axis="both", rotation=0)

    # Frameless style
    for spine in ax.spines.values():
        spine.set_visible(False)

    plt.tight_layout()
    fig.savefig(OUT_DIR / f"{out_name}.pdf", bbox_inches="tight", dpi=150)
    fig.savefig(OUT_DIR / f"{out_name}.png", bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"Saved: {OUT_DIR / f'{out_name}.pdf'}")


# %%
# ============================================================
#  S1: MULTICLASS XGB (OOF)
# ============================================================
print("\n" + "=" * 60)
print("S1: Multiclass XGB")
print("=" * 60)

label_to_int = {c: i for i, c in enumerate(NOHYDE_CONFIG_IDS)}
int_to_label = {i: c for c, i in label_to_int.items()}
y_multi = df_train["label"].map(label_to_int)

cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=42)
xgb_template = get_models("multiclass")["XGB"]

y_true_s1, y_pred_s1 = [], []
for train_idx, test_idx in cv.split(X, y_multi, groups=groups):
    sw = compute_sample_weight("balanced", y_multi.iloc[train_idx])
    model = sklearn.base.clone(xgb_template)
    pipe = Pipeline([
        ("pre", make_preprocessor(num_cols, bool_cols, cat_cols)),
        ("model", model),
    ])
    pipe.fit(X.iloc[train_idx], y_multi.iloc[train_idx], model__sample_weight=sw)
    pred = pipe.predict(X.iloc[test_idx])
    y_true_s1.extend(y_multi.iloc[test_idx].values)
    y_pred_s1.extend(pred)

y_true_s1_labels = [int_to_label[v] for v in y_true_s1]
y_pred_s1_labels = [int_to_label[v] for v in y_pred_s1]

cm_s1 = confusion_matrix(y_true_s1_labels, y_pred_s1_labels, labels=NOHYDE_CONFIG_IDS)
print(f"S1 config accuracy: {np.mean(np.array(y_true_s1) == np.array(y_pred_s1)):.3f}")
plot_confusion_matrix(cm_s1, "S1: Multiclass XGB", "fig_cm_s1_multiclass")

# %%
# ============================================================
#  S5: UTILITY SCORING RF (OOF, lambda=0.75)
# ============================================================
print("\n" + "=" * 60)
print("S5: Utility scoring RF (lambda=0.75)")
print("=" * 60)

BEST_LAMBDA = 0.75

pass_pivot = pass_matrix(df_sessions, query_ids)
for cid in NOHYDE_CONFIG_IDS:
    if cid not in pass_pivot.columns:
        pass_pivot[cid] = 0
pass_pivot = pass_pivot[NOHYDE_CONFIG_IDS]

penalty_by_cfg = normalized_energy_penalty(df_sessions)
e_rank = energy_order(df_sessions)

rf_template = get_models("binary")["RF"]
oof_probs = {cid: np.zeros(len(df_train), dtype=float) for cid in NOHYDE_CONFIG_IDS}

for fold_id, (train_idx, test_idx) in enumerate(cv.split(X, df_train["label"], groups=groups), 1):
    for cid in NOHYDE_CONFIG_IDS:
        y_all = pass_pivot[cid].values.astype(int)
        y_train = y_all[train_idx]

        if np.unique(y_train).size < 2:
            oof_probs[cid][test_idx] = float(y_train[0])
            continue

        model = sklearn.base.clone(rf_template)
        pipe = Pipeline([
            ("pre", make_preprocessor(num_cols, bool_cols, cat_cols)),
            ("model", model),
        ])
        sw = compute_sample_weight("balanced", y_train)
        pipe.fit(X.iloc[train_idx], y_train, model__sample_weight=sw)
        prob = pipe.predict_proba(X.iloc[test_idx])
        oof_probs[cid][test_idx] = prob[:, 1] if prob.shape[1] == 2 else pipe.predict(X.iloc[test_idx]).astype(float)
    print(f"  Fold {fold_id}/{N_SPLITS} done")

# Apply utility scoring at best lambda
assignments_s6 = {}
for i, qid in enumerate(query_ids):
    scores = {
        cid: float(oof_probs[cid][i] - BEST_LAMBDA * penalty_by_cfg[cid])
        for cid in NOHYDE_CONFIG_IDS
    }
    assignments_s6[qid] = pick_argmax_tiebreak(scores, e_rank)

y_true_s6 = [oracle_map[qid] for qid in query_ids]
y_pred_s6 = [assignments_s6[qid] for qid in query_ids]

cm_s6 = confusion_matrix(y_true_s6, y_pred_s6, labels=NOHYDE_CONFIG_IDS)
acc_s6 = np.mean(np.array(y_true_s6) == np.array(y_pred_s6))
print(f"S5 config accuracy (lambda={BEST_LAMBDA}): {acc_s6:.3f}")
plot_confusion_matrix(cm_s6, f"S5: Utility RF ($\\lambda$={BEST_LAMBDA})", "fig_cm_s5_utility")

# %%
# ============================================================
#  S2: BINARY DECOMPOSITION RF (OOF, two 2x2 CMs)
# ============================================================
print("\n" + "=" * 60)
print("S2: Binary decomposition RF")
print("=" * 60)

BINARY_TARGETS = {
    "hybrid": {c: int(NOHYDE_CONFIGS[c]["search_type"] == "hybrid") for c in NOHYDE_CONFIG_IDS},
    "reranking": {c: int(NOHYDE_CONFIGS[c]["reranking"]) for c in NOHYDE_CONFIG_IDS},
}
for tname, mapping in BINARY_TARGETS.items():
    df_train[f"y_{tname}"] = df_train["label"].map(mapping)

fig_s2, axes_s2 = plt.subplots(1, 2, figsize=(7, 3))
head_labels = {
    "hybrid": ["Dense", "Hybrid"],
    "reranking": ["No rerank", "Rerank"],
}

for ax, target in zip(axes_s2, ["hybrid", "reranking"]):
    y = df_train[f"y_{target}"]
    y_true_all, y_pred_all = [], []

    for train_idx, test_idx in cv.split(X, y, groups=groups):
        sw = compute_sample_weight("balanced", y.iloc[train_idx])
        model = sklearn.base.clone(rf_template)
        pipe = Pipeline([
            ("pre", make_preprocessor(num_cols, bool_cols, cat_cols)),
            ("model", model),
        ])
        pipe.fit(X.iloc[train_idx], y.iloc[train_idx], model__sample_weight=sw)
        y_true_all.extend(y.iloc[test_idx].values)
        y_pred_all.extend(pipe.predict(X.iloc[test_idx]))

    cm = confusion_matrix(y_true_all, y_pred_all, labels=[0, 1])
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    annot = np.empty_like(cm, dtype=object)
    for i in range(2):
        for j in range(2):
            annot[i, j] = f"{cm[i, j]}\n({cm_norm[i, j]:.0%})"

    sns.heatmap(
        cm_norm, annot=annot, fmt="", cmap="Blues", vmin=0, vmax=1,
        xticklabels=head_labels[target], yticklabels=head_labels[target],
        linewidths=0.5, linecolor="white", cbar=False, ax=ax,
    )
    acc = accuracy_score(y_true_all, y_pred_all)
    ax.set_title(f"{target.capitalize()} head (acc={acc:.2f})", fontsize=10)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.tick_params(axis="both", rotation=0)
    for spine in ax.spines.values():
        spine.set_visible(False)

fig_s2.suptitle("S2: Binary decomposition (RF)", fontsize=11, y=1.02)
plt.tight_layout()
fig_s2.savefig(OUT_DIR / "fig_cm_s2_binary.pdf", bbox_inches="tight", dpi=150)
fig_s2.savefig(OUT_DIR / "fig_cm_s2_binary.png", bbox_inches="tight", dpi=150)
plt.close(fig_s2)
print(f"Saved: {OUT_DIR / 'fig_cm_s2_binary.pdf'}")


# %%
# ============================================================
#  S3: PAIRWISE CONFUSION MATRICES (RF, OOF, 6 pairs)
# ============================================================
print("\n" + "=" * 60)
print("S3: Pairwise preference RF — six 2x2 CMs")
print("=" * 60)

# Build pivot tables for pairwise comparison
fc_pivot = df_sessions.pivot_table(index="query_id", columns="config_id", values="factual_correctness", aggfunc="first")
faith_pivot = df_sessions.pivot_table(index="query_id", columns="config_id", values="faithfulness", aggfunc="first")
energy_pivot = df_sessions.pivot_table(index="query_id", columns="config_id", values="energy_total_j", aggfunc="first")

fc_pivot = fc_pivot.reindex(query_ids).fillna(0)
faith_pivot = faith_pivot.reindex(query_ids).fillna(0)
energy_pivot = energy_pivot.reindex(query_ids).fillna(0)
pass_pivot_aligned = pass_pivot.reindex(query_ids).fillna(0)

pairs = list(combinations(NOHYDE_CONFIG_IDS, 2))


def compare_configs(idx, a, b):
    """1 if config a is better than b at query index idx."""
    pa = int(pass_pivot_aligned.iloc[idx].get(a, 0))
    pb = int(pass_pivot_aligned.iloc[idx].get(b, 0))
    if pa != pb:
        return int(pa > pb)
    fa = float(fc_pivot.iloc[idx].get(a, 0))
    fb = float(fc_pivot.iloc[idx].get(b, 0))
    if fa != fb:
        return int(fa > fb)
    ffa = float(faith_pivot.iloc[idx].get(a, 0))
    ffb = float(faith_pivot.iloc[idx].get(b, 0))
    if ffa != ffb:
        return int(ffa > ffb)
    ea = float(energy_pivot.iloc[idx].get(a, 0))
    eb = float(energy_pivot.iloc[idx].get(b, 0))
    if ea != eb:
        return int(ea < eb)
    return int(a < b)


pair_targets = {}
for a, b in pairs:
    pair_targets[(a, b)] = np.array([compare_configs(i, a, b) for i in range(len(df_train))], dtype=int)

# Train pairwise RF classifiers and collect OOF predictions
pair_data = {}  # (a,b) -> (y_true, y_pred)
for a, b in pairs:
    y = pair_targets[(a, b)]
    y_true_all, y_pred_all = [], []

    for train_idx, test_idx in cv.split(X, df_train["label"], groups=groups):
        y_train = y[train_idx]
        if np.unique(y_train).size < 2:
            y_true_all.extend(y[test_idx])
            y_pred_all.extend([y_train[0]] * len(test_idx))
            continue

        model = sklearn.base.clone(rf_template)
        pipe = Pipeline([
            ("pre", make_preprocessor(num_cols, bool_cols, cat_cols)),
            ("model", model),
        ])
        sw = compute_sample_weight("balanced", y_train)
        pipe.fit(X.iloc[train_idx], y_train, model__sample_weight=sw)
        y_true_all.extend(y[test_idx])
        y_pred_all.extend(pipe.predict(X.iloc[test_idx]))

    pair_data[(a, b)] = (np.array(y_true_all), np.array(y_pred_all))
    acc = accuracy_score(y_true_all, y_pred_all)
    print(f"  {a} > {b}: acc={acc:.3f}  (positive rate={np.mean(y):.3f})")

# Plot six 2x2 confusion matrices in a 2x3 grid
fig_s4, axes_s4 = plt.subplots(2, 3, figsize=(9, 5.5))
axes_flat = axes_s4.flatten()

for idx, (a, b) in enumerate(pairs):
    ax = axes_flat[idx]
    yt, yp = pair_data[(a, b)]
    cm = confusion_matrix(yt, yp, labels=[0, 1])
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    annot = np.empty_like(cm, dtype=object)
    for i in range(2):
        for j in range(2):
            annot[i, j] = f"{cm[i, j]}\n({cm_norm[i, j]:.0%})"

    pair_labels = [f"$\\mathbf{{{b}}}$", f"$\\mathbf{{{a}}}$"]
    sns.heatmap(
        cm_norm, annot=annot, fmt="", cmap="Blues", vmin=0, vmax=1,
        xticklabels=pair_labels, yticklabels=pair_labels,
        linewidths=0.5, linecolor="white", cbar=False, ax=ax,
    )
    acc = accuracy_score(yt, yp)
    ax.set_title(f"{a} vs {b} ({acc:.2f})", fontsize=9)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.tick_params(axis="both", rotation=0, labelsize=8)
    for spine in ax.spines.values():
        spine.set_visible(False)

fig_s4.suptitle("S3: Pairwise preference confusion matrices (RF)", fontsize=11, y=1.01)
plt.tight_layout()
fig_s4.savefig(OUT_DIR / "fig_cm_s3_pairwise.pdf", bbox_inches="tight", dpi=150)
fig_s4.savefig(OUT_DIR / "fig_cm_s3_pairwise.png", bbox_inches="tight", dpi=150)
plt.close(fig_s4)
print(f"Saved: {OUT_DIR / 'fig_cm_s3_pairwise.pdf'}")


# %%
# ============================================================
#  S4: ABSTENTION CURVE (reuses S5 oof_probs)
# ============================================================
print("\n" + "=" * 60)
print("S4: Abstention curve")
print("=" * 60)

LAMBDA_S5 = 0.75
FALLBACK = "C0"
MIN_TOP_PROB_GRID = np.arange(0.0, 0.85, 0.05)

util_scores = {
    cid: oof_probs[cid] - LAMBDA_S5 * penalty_by_cfg[cid]
    for cid in NOHYDE_CONFIG_IDS
}

sweep_points = []
for min_prob in MIN_TOP_PROB_GRID:
    assignments = {}
    abstain_count = 0

    for i, qid in enumerate(query_ids):
        score_items = [(cid, float(util_scores[cid][i])) for cid in NOHYDE_CONFIG_IDS]
        score_items.sort(key=lambda x: x[1], reverse=True)
        best_cid = score_items[0][0]
        best_prob = float(oof_probs[best_cid][i])

        if best_prob < min_prob:
            assignments[qid] = FALLBACK
            abstain_count += 1
        else:
            assignments[qid] = best_cid

    abstain_rate = abstain_count / len(query_ids)
    config_acc = np.mean([assignments[qid] == oracle_map[qid] for qid in query_ids])
    sweep_points.append((abstain_rate, config_acc, min_prob))
    print(f"  min_prob={min_prob:.2f}: abstain={abstain_rate:.1%}, config_acc={config_acc:.3f}")

abstain_rates = [p[0] for p in sweep_points]
config_accs = [p[1] for p in sweep_points]

# Static C0 reference
static_c0_acc = np.mean([oracle_map[qid] == "C0" for qid in query_ids])

fig_s5, ax_s5 = plt.subplots(figsize=(5, 3.5))
ax_s5.plot(abstain_rates, config_accs, "o-", color="#2c3e50", markersize=4, linewidth=1.5, label="Selective router")
ax_s5.axhline(static_c0_acc, color="#e74c3c", linestyle="--", linewidth=1, alpha=0.7, label=f"Static C0 ({static_c0_acc:.3f})")

ax_s5.set_xlabel("Abstention rate")
ax_s5.set_ylabel("Config accuracy")
ax_s5.set_title("S4: Selective abstention ($\\lambda$=0.75, fallback=C0)", fontsize=11)
ax_s5.legend(fontsize=9)

ax_s5.spines["top"].set_visible(False)
ax_s5.spines["right"].set_visible(False)
ax_s5.spines["left"].set_visible(False)
ax_s5.spines["bottom"].set_edgecolor("black")
ax_s5.spines["bottom"].set_linewidth(0.8)
ax_s5.yaxis.grid(True, alpha=0.3)
ax_s5.xaxis.grid(False)
ax_s5.tick_params(axis="x", rotation=0)

plt.tight_layout()
fig_s5.savefig(OUT_DIR / "fig_s4_abstention_curve.pdf", bbox_inches="tight", dpi=150)
fig_s5.savefig(OUT_DIR / "fig_s4_abstention_curve.png", bbox_inches="tight", dpi=150)
plt.close(fig_s5)
print(f"Saved: {OUT_DIR / 'fig_s4_abstention_curve.pdf'}")


# %%
# ============================================================
#  E1: FEATURE IMPORTANCE BAR CHART
# ============================================================
print("\n" + "=" * 60)
print("E1: Feature importance (top-10 highlighted)")
print("=" * 60)

IMPORTANCE_CSV = _MODELS_DIR / "134-feature_importance.csv"
df_imp = pd.read_csv(IMPORTANCE_CSV)
df_imp = df_imp[df_imp["importance"] > 0].sort_values("importance", ascending=True)

TOP_10 = {
    "q_has_logical_operator", "q_emb_sim_gap_top1_top2",
    "q_content_word_ratio", "q_multi_entity", "q_has_number_entity",
    "q_len_chars", "q_ner_count", "q_is_definition",
    "q_emb_top2_sim_to_centroid", "constraint_count",
}

# Readable labels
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
}

labels = [READABLE.get(f, f) for f in df_imp["feature"]]
colors = ["#2c3e50" if f in TOP_10 else "#bdc3c7" for f in df_imp["feature"]]

fig_imp, ax_imp = plt.subplots(figsize=(5, 4.5))
ax_imp.barh(range(len(df_imp)), df_imp["importance"].values, color=colors, height=0.7)
ax_imp.set_yticks(range(len(df_imp)))
ax_imp.set_yticklabels(labels, fontsize=8)
ax_imp.set_xlabel("Mean |correlation|")

# Frameless
ax_imp.spines["top"].set_visible(False)
ax_imp.spines["right"].set_visible(False)
ax_imp.spines["left"].set_visible(False)
ax_imp.spines["bottom"].set_edgecolor("black")
ax_imp.spines["bottom"].set_linewidth(0.8)
ax_imp.xaxis.grid(True, alpha=0.3)
ax_imp.yaxis.grid(False)
ax_imp.tick_params(axis="y", rotation=0, length=0)

# Legend
from matplotlib.patches import Patch
ax_imp.legend(
    handles=[Patch(color="#2c3e50", label="Top 10 (E1)"), Patch(color="#bdc3c7", label="Remaining")],
    fontsize=8, loc="lower right", frameon=False,
)

plt.tight_layout()
fig_imp.savefig(OUT_DIR / "fig_e1_feature_importance.pdf", bbox_inches="tight", dpi=150)
fig_imp.savefig(OUT_DIR / "fig_e1_feature_importance.png", bbox_inches="tight", dpi=150)
plt.close(fig_imp)
print(f"Saved: {OUT_DIR / 'fig_e1_feature_importance.pdf'}")


# %%
print("\nDone — all figures generated.")
