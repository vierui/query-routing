"""
Shared utilities for hotpot/8-routing experiments.

Extends nohyde_common with:
- Feature set definitions (minimal, full, probe)
- Label variants (fc+faith, fc+faith+sup_f1, composite)
- Two-model GBT pipeline (separate hybrid + rerank classifiers)
- Two-model NN pipeline with energy-aware loss
- Probabilistic utility scoring (combine P(hybrid) × P(rerank) - lambda*energy)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn.base
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.utils.class_weight import compute_sample_weight
from torch.utils.data import DataLoader, TensorDataset

# ---------------------------------------------------------------------------
# Path setup: import nohyde_common from routing/
# ---------------------------------------------------------------------------
_THIS_DIR = Path(__file__).resolve().parent
_ROUTING_DIR = _THIS_DIR.parents[2].parent / "routing"
if str(_ROUTING_DIR) not in sys.path:
    sys.path.insert(0, str(_ROUTING_DIR))

from nohyde_common import (  # noqa: E402
    NOHYDE_CONFIG_IDS,
    FALLBACK_CONFIG,
    TAU_C,
    TAU_F,
    N_SPLITS,
    QUERY_NUM_FEATURES,
    QUERY_BOOL_FEATURES,
    QUERY_CAT_FEATURES,
    SEMANTIC_NUM_FEATURES,
    SEMANTIC_CAT_FEATURES,
    available_cols,
    build_lookups,
    build_train_frame,
    energy_order,
    ensure_bool_int,
    evaluate_policy,
    get_models,
    label_dir_from_here,
    load_nohyde_data,
    make_preprocessor,
    mean_energy_by_config,
    normalized_energy_penalty,
    pick_argmax_tiebreak,
    static_assignments,
)

# ===========================================================================
#  FEATURE SET DEFINITIONS
# ===========================================================================

# Top-10 features from Model 134 importance analysis
MINIMAL_NUM = [
    "q_emb_sim_gap_top1_top2",
    "q_content_word_ratio",
    "q_len_chars",
    "q_ner_count",
    "q_emb_top2_sim_to_centroid",
    "constraint_count",
]
MINIMAL_BOOL = [
    "q_has_logical_operator",
    "q_multi_entity",
    "q_has_number_entity",
    "q_is_definition",
]

FULL_NUM = QUERY_NUM_FEATURES + SEMANTIC_NUM_FEATURES
FULL_BOOL = QUERY_BOOL_FEATURES
FULL_CAT = QUERY_CAT_FEATURES + SEMANTIC_CAT_FEATURES

PROBE_NUM_FEATURES = [
    "probe_retrieval_pre_top1_score",
    "probe_retrieval_pre_topk_mean_score",
    "probe_retrieval_pre_topk_std_score",
    "probe_retrieval_pre_score_gap_1_2",
    "probe_retrieval_pre_num_unique_sources",
]

FEATURE_SETS = {
    "minimal": {"num": MINIMAL_NUM, "bool": MINIMAL_BOOL, "cat": []},
    "full":    {"num": FULL_NUM, "bool": FULL_BOOL, "cat": FULL_CAT},
    "probe":   {"num": FULL_NUM + PROBE_NUM_FEATURES, "bool": FULL_BOOL, "cat": FULL_CAT},
}

RETRIEVAL_PRE_COLS = [
    "retrieval_pre_top1_score",
    "retrieval_pre_topk_mean_score",
    "retrieval_pre_topk_std_score",
    "retrieval_pre_score_gap_1_2",
    "retrieval_pre_num_unique_sources",
]

LAMBDA_GRID = [0.00, 0.10, 0.25, 0.50, 0.75, 1.00, 1.25, 1.50]
ALPHA_GRID = [0.0, 0.05, 0.1, 0.2, 0.5]

SEED = 42

# ===========================================================================
#  DATA LOADING
# ===========================================================================

def load_experiment_data(label_variant: str = "fc_faith"):
    """Load data and build labels for routing experiments."""
    label_dir = label_dir_from_here(Path(__file__))
    df_features, df_sessions = load_nohyde_data(label_dir)
    df_labels = build_labels(df_sessions, variant=label_variant)
    df_train = build_train_frame(df_features, df_labels, label_col="label")
    ensure_bool_int(df_train, QUERY_BOOL_FEATURES)

    df_train["needs_hybrid"] = df_train["label"].isin(["C3", "C6"]).astype(int)
    df_train["needs_reranking"] = df_train["label"].isin(["C2", "C6"]).astype(int)

    return df_train, df_sessions, df_labels


def extract_probe_features(df_sessions: pd.DataFrame) -> pd.DataFrame:
    """Extract C0 retrieval stats as probe features (one row per query)."""
    c0 = df_sessions[df_sessions["config_id"] == "C0"].copy()

    raw_cols = [
        "retrieval_pre_top1_score",
        "retrieval_pre_topk_mean_score",
        "retrieval_pre_topk_std_score",
        "retrieval_pre_score_gap_1_2",
        "retrieval_pre_num_unique_sources",
    ]
    avail = [c for c in raw_cols if c in c0.columns]
    probe = c0[["query_id"] + avail].copy()
    probe = probe.rename(columns={c: f"probe_{c}" for c in avail})
    return probe


def extract_search_specific_retrieval(
    df_sessions: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Extract retrieval_pre_* stats for dense (C0) and hybrid (C3) search.

    C0 and C2 share the same dense retrieval; C3 and C6 share hybrid retrieval.
    Returns (df_dense, df_hybrid) with prefixed column names.
    """
    avail = [c for c in RETRIEVAL_PRE_COLS if c in df_sessions.columns]

    c0 = df_sessions[df_sessions["config_id"] == "C0"][["query_id"] + avail].copy()
    c0 = c0.rename(columns={c: f"dense_{c}" for c in avail})

    c3 = df_sessions[df_sessions["config_id"] == "C3"][["query_id"] + avail].copy()
    c3 = c3.rename(columns={c: f"hybrid_{c}" for c in avail})

    return c0, c3


def build_stage2_features(
    df_train: pd.DataFrame,
    df_dense_retrieval: pd.DataFrame,
    df_hybrid_retrieval: pd.DataFrame,
    p_hybrid_oof: np.ndarray,
    query_feature_cols: list[str] | None = None,
) -> pd.DataFrame:
    """Build Stage 2 features conditioned on Stage 1 search-type prediction.

    For each query, selects retrieval_pre_* from the predicted search type:
    - p_hybrid < 0.5 → use dense retrieval stats (from C0)
    - p_hybrid >= 0.5 → use hybrid retrieval stats (from C3)
    """
    avail = [c for c in RETRIEVAL_PRE_COLS
             if f"dense_{c}" in df_dense_retrieval.columns]

    merged = df_train[["query_id"]].copy()
    merged = merged.merge(df_dense_retrieval, on="query_id", how="left")
    merged = merged.merge(df_hybrid_retrieval, on="query_id", how="left")

    pred_dense = p_hybrid_oof < 0.5
    out = pd.DataFrame({"query_id": merged["query_id"].values})
    for col in avail:
        out[col] = np.where(pred_dense, merged[f"dense_{col}"].values,
                            merged[f"hybrid_{col}"].values)

    if query_feature_cols is not None:
        for c in query_feature_cols:
            if c in df_train.columns:
                out[c] = df_train[c].values

    return out


def train_stage2_rerank(
    X: pd.DataFrame,
    y_rerank: np.ndarray,
    y_strat: np.ndarray,
    num_cols: list[str],
    bool_cols: list[str],
    cat_cols: list[str],
) -> dict:
    """Train reranking-only classifiers for Stage 2 of the cascade.

    Returns {model_name: {"p_rerank": array}}.
    """
    models = get_models(task="binary")
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    results = {}

    for model_name, model_template in models.items():
        print(f"\n{'='*60}\n  {model_name} (Stage 2: rerank)\n{'='*60}")

        oof = np.zeros(len(X), dtype=float)
        for fold_i, (tr_idx, te_idx) in enumerate(skf.split(X, y_strat)):
            X_tr, X_te = X.iloc[tr_idx], X.iloc[te_idx]
            y_tr = y_rerank[tr_idx]

            model = sklearn.base.clone(model_template)
            pipe = Pipeline([
                ("pre", make_preprocessor(num_cols, bool_cols, cat_cols)),
                ("model", model),
            ])
            sw = compute_sample_weight("balanced", y_tr)
            pipe.fit(X_tr, y_tr, model__sample_weight=sw)

            if hasattr(pipe, "predict_proba"):
                prob = pipe.predict_proba(X_te)
                oof[te_idx] = prob[:, 1] if prob.shape[1] == 2 else pipe.predict(X_te).astype(float)
            else:
                oof[te_idx] = pipe.predict(X_te).astype(float)

            print(f"  Fold {fold_i+1}/{N_SPLITS} done")

        results[model_name] = {"p_rerank": oof.copy()}

        y_pred = (oof >= 0.5).astype(int)
        acc = accuracy_score(y_rerank, y_pred)
        f1 = f1_score(y_rerank, y_pred, zero_division=0)
        auc = roc_auc_score(y_rerank, oof) if len(np.unique(y_rerank)) > 1 else float("nan")
        print(f"  rerank: acc={acc:.3f} f1={f1:.3f} auc={auc:.3f}")

    return results


def build_labels(df_sessions: pd.DataFrame, variant: str = "fc_faith") -> pd.DataFrame:
    """Build oracle labels with different quality thresholds.

    Variants:
    - "fc_faith": pass if fc >= 0.7 AND faith >= 0.7
    - "fc_faith_sup": pass if fc >= 0.7 AND faith >= 0.7 AND sup_f1 >= 0.3
    - "composite": 0.4*fc + 0.3*faith + 0.3*sup_f1 >= 0.6
    """
    df = df_sessions[
        df_sessions["factual_correctness"].notna() & df_sessions["faithfulness"].notna()
    ].copy()

    rows = []
    for qid, qdf in df.groupby("query_id"):
        if variant == "fc_faith":
            passing = qdf[
                (qdf["factual_correctness"] >= TAU_C) & (qdf["faithfulness"] >= TAU_F)
            ]
        elif variant == "fc_faith_sup":
            passing = qdf[
                (qdf["factual_correctness"] >= TAU_C)
                & (qdf["faithfulness"] >= TAU_F)
                & (qdf["sup_f1"].fillna(0) >= 0.3)
            ]
        elif variant == "composite":
            qdf = qdf.copy()
            qdf["_score"] = (
                0.4 * qdf["factual_correctness"]
                + 0.3 * qdf["faithfulness"]
                + 0.3 * qdf["sup_f1"].fillna(0)
            )
            passing = qdf[qdf["_score"] >= 0.6]
        else:
            raise ValueError(f"Unknown label variant: {variant}")

        if len(passing) > 0:
            best = passing.sort_values(["energy_total_j", "config_id"]).iloc[0]
        else:
            best = qdf.sort_values(
                ["factual_correctness", "faithfulness", "energy_total_j"],
                ascending=[False, False, True],
            ).iloc[0]

        rows.append({
            "query_id": qid,
            "label": best["config_id"],
            "label_energy_j": best["energy_total_j"],
            "label_fc": best["factual_correctness"],
            "label_faith": best["faithfulness"],
            "had_passing": len(passing) > 0,
            "num_passing": len(passing),
        })

    return pd.DataFrame(rows)


# ===========================================================================
#  GBT TWO-MODEL PIPELINE
# ===========================================================================

def train_gbt_two_models(
    X: pd.DataFrame,
    y_hybrid: np.ndarray,
    y_rerank: np.ndarray,
    y_strat: np.ndarray,
    num_cols: list[str],
    bool_cols: list[str],
    cat_cols: list[str],
) -> dict:
    """Train separate GBT models for hybrid and rerank decisions.

    Returns {model_name: {"p_hybrid": array, "p_rerank": array}}
    """
    models = get_models(task="binary")
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    results = {}

    for model_name, model_template in models.items():
        print(f"\n{'='*60}\n  {model_name}\n{'='*60}")

        oof_hybrid = np.zeros(len(X), dtype=float)
        oof_rerank = np.zeros(len(X), dtype=float)

        for fold_i, (tr_idx, te_idx) in enumerate(skf.split(X, y_strat)):
            X_tr, X_te = X.iloc[tr_idx], X.iloc[te_idx]

            for y_all, oof_arr, tname in [
                (y_hybrid, oof_hybrid, "hybrid"),
                (y_rerank, oof_rerank, "rerank"),
            ]:
                y_tr = y_all[tr_idx]
                model = sklearn.base.clone(model_template)
                pipe = Pipeline([
                    ("pre", make_preprocessor(num_cols, bool_cols, cat_cols)),
                    ("model", model),
                ])
                sw = compute_sample_weight("balanced", y_tr)
                pipe.fit(X_tr, y_tr, model__sample_weight=sw)

                if hasattr(pipe, "predict_proba"):
                    prob = pipe.predict_proba(X_te)
                    oof_arr[te_idx] = prob[:, 1] if prob.shape[1] == 2 else pipe.predict(X_te).astype(float)
                else:
                    oof_arr[te_idx] = pipe.predict(X_te).astype(float)

            print(f"  Fold {fold_i+1}/{N_SPLITS} done")

        results[model_name] = {"p_hybrid": oof_hybrid.copy(), "p_rerank": oof_rerank.copy()}

        for name, y_true, y_prob in [("hybrid", y_hybrid, oof_hybrid), ("rerank", y_rerank, oof_rerank)]:
            y_pred = (y_prob >= 0.5).astype(int)
            acc = accuracy_score(y_true, y_pred)
            f1 = f1_score(y_true, y_pred, zero_division=0)
            auc = roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else float("nan")
            print(f"  {name}: acc={acc:.3f} f1={f1:.3f} auc={auc:.3f}")

    return results


# ===========================================================================
#  NN TWO-MODEL PIPELINE
# ===========================================================================

_BATCH_SIZE = 64
_LR = 1e-3
_WEIGHT_DECAY = 1e-2
_MAX_EPOCHS = 200
_PATIENCE = 20
_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class SingleHeadMLP(nn.Module):
    """Single-output binary classifier (one hidden layer)."""

    def __init__(self, input_dim: int, hidden: int = 64, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def compute_energy_deltas(df_sessions: pd.DataFrame) -> tuple[float, float]:
    """Compute marginal energy cost of hybrid and reranking decisions.

    Returns (delta_hybrid, delta_rerank) normalized to ~[0, 1].
    """
    penalty = normalized_energy_penalty(df_sessions)
    # Marginal cost: mean penalty when feature ON minus mean when OFF
    delta_h = (penalty["C3"] + penalty["C6"]) / 2 - (penalty["C0"] + penalty["C2"]) / 2
    delta_r = (penalty["C2"] + penalty["C6"]) / 2 - (penalty["C0"] + penalty["C3"]) / 2
    return float(delta_h), float(delta_r)


def _preprocess_fold(
    df: pd.DataFrame,
    tr_idx: np.ndarray,
    te_idx: np.ndarray,
    num_cols: list[str],
    bool_cols: list[str],
    cat_cols: list[str],
    X_emb: np.ndarray | None = None,
    pca_dim: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-fold preprocessing: scale numeric, OHE categorical, optional PCA embeddings."""
    parts_tr, parts_te = [], []

    # PCA embeddings
    if X_emb is not None:
        from sklearn.decomposition import PCA
        pca = PCA(n_components=pca_dim, random_state=SEED)
        parts_tr.append(pca.fit_transform(X_emb[tr_idx]))
        parts_te.append(pca.transform(X_emb[te_idx]))

    # Numeric
    if num_cols:
        scaler = StandardScaler()
        parts_tr.append(scaler.fit_transform(df[num_cols].iloc[tr_idx].values.astype(np.float32)))
        parts_te.append(scaler.transform(df[num_cols].iloc[te_idx].values.astype(np.float32)))

    # Boolean
    if bool_cols:
        parts_tr.append(df[bool_cols].iloc[tr_idx].values.astype(np.float32))
        parts_te.append(df[bool_cols].iloc[te_idx].values.astype(np.float32))

    # Categorical
    if cat_cols:
        ohe = OneHotEncoder(handle_unknown="infrequent_if_exist", sparse_output=False)
        cat_tr = df[cat_cols].fillna("__missing__").iloc[tr_idx]
        cat_te = df[cat_cols].fillna("__missing__").iloc[te_idx]
        parts_tr.append(ohe.fit_transform(cat_tr))
        parts_te.append(ohe.transform(cat_te))

    return np.hstack(parts_tr).astype(np.float32), np.hstack(parts_te).astype(np.float32)


def train_nn_two_models(
    df_train: pd.DataFrame,
    y_hybrid: np.ndarray,
    y_rerank: np.ndarray,
    y_strat: np.ndarray,
    num_cols: list[str],
    bool_cols: list[str],
    cat_cols: list[str],
    delta_hybrid: float,
    delta_rerank: float,
    alpha_grid: list[float] | None = None,
    X_emb: np.ndarray | None = None,
    pca_dim: int = 32,
) -> dict:
    """Train two separate NNs for hybrid and rerank decisions.

    For each alpha in alpha_grid, trains fresh models.
    Energy-aware loss: BCE + alpha * delta * sigmoid(logit).mean()

    Returns {f"NN_a{alpha:.2f}": {"p_hybrid": array, "p_rerank": array}}
    """
    if alpha_grid is None:
        alpha_grid = ALPHA_GRID

    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    results = {}

    for alpha in alpha_grid:
        tag = f"NN_a{alpha:.2f}"
        print(f"\n{'='*60}\n  {tag}\n{'='*60}")

        oof_hybrid = np.zeros(len(df_train), dtype=float)
        oof_rerank = np.zeros(len(df_train), dtype=float)

        for fold_i, (tr_idx, te_idx) in enumerate(skf.split(np.arange(len(df_train)), y_strat)):
            X_tr, X_te = _preprocess_fold(
                df_train, tr_idx, te_idx, num_cols, bool_cols, cat_cols,
                X_emb=X_emb, pca_dim=pca_dim,
            )
            input_dim = X_tr.shape[1]

            for y_all, oof_arr, tname, delta in [
                (y_hybrid, oof_hybrid, "hybrid", delta_hybrid),
                (y_rerank, oof_rerank, "rerank", delta_rerank),
            ]:
                y_tr = y_all[tr_idx]
                y_te = y_all[te_idx]
                pen = alpha * abs(delta)

                pos_w = (1 - y_tr.mean()) / max(y_tr.mean(), 1e-6)

                torch.manual_seed(SEED + fold_i)
                model = SingleHeadMLP(input_dim).to(_DEVICE)
                optimizer = torch.optim.AdamW(model.parameters(), lr=_LR, weight_decay=_WEIGHT_DECAY)
                scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                    optimizer, mode="min", patience=10, factor=0.5,
                )
                bce_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_w], device=_DEVICE))

                ds_tr = TensorDataset(
                    torch.from_numpy(X_tr), torch.from_numpy(y_tr.astype(np.float32)),
                )
                ds_te = TensorDataset(
                    torch.from_numpy(X_te), torch.from_numpy(y_te.astype(np.float32)),
                )
                dl_tr = DataLoader(ds_tr, batch_size=_BATCH_SIZE, shuffle=True)
                dl_te = DataLoader(ds_te, batch_size=len(te_idx), shuffle=False)

                best_val, patience_cnt, best_state = float("inf"), 0, None

                for epoch in range(_MAX_EPOCHS):
                    model.train()
                    for xb, yb in dl_tr:
                        xb, yb = xb.to(_DEVICE), yb.to(_DEVICE)
                        logit = model(xb)
                        loss = bce_fn(logit, yb)
                        if pen > 0:
                            loss = loss + pen * torch.sigmoid(logit).mean()
                        optimizer.zero_grad()
                        loss.backward()
                        optimizer.step()

                    model.eval()
                    with torch.no_grad():
                        for xb, yb in dl_te:
                            xb, yb = xb.to(_DEVICE), yb.to(_DEVICE)
                            val_loss = bce_fn(model(xb), yb).item()

                    scheduler.step(val_loss)
                    if val_loss < best_val:
                        best_val = val_loss
                        patience_cnt = 0
                        best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                    else:
                        patience_cnt += 1
                    if patience_cnt >= _PATIENCE:
                        break

                model.load_state_dict(best_state)
                model.eval()
                with torch.no_grad():
                    for xb, _ in dl_te:
                        xb = xb.to(_DEVICE)
                        oof_arr[te_idx] = torch.sigmoid(model(xb)).cpu().numpy()

            print(f"  Fold {fold_i+1}/{N_SPLITS} done")

        results[tag] = {"p_hybrid": oof_hybrid.copy(), "p_rerank": oof_rerank.copy()}

        for name, y_true, y_prob in [("hybrid", y_hybrid, oof_hybrid), ("rerank", y_rerank, oof_rerank)]:
            y_pred = (y_prob >= 0.5).astype(int)
            acc = accuracy_score(y_true, y_pred)
            f1 = f1_score(y_true, y_pred, zero_division=0)
            auc = roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else float("nan")
            print(f"  {name}: acc={acc:.3f} f1={f1:.3f} auc={auc:.3f}")

    return results


# ===========================================================================
#  UTILITY SCORING + EVALUATION
# ===========================================================================

def utility_assignments(
    p_hybrid: np.ndarray,
    p_rerank: np.ndarray,
    query_ids: np.ndarray,
    penalty_by_cfg: dict[str, float],
    e_rank: list[str],
    lam: float,
) -> dict:
    """Combine P(hybrid) x P(rerank) with energy penalty -> config assignments."""
    assignments = {}
    for i, qid in enumerate(query_ids):
        ph, pr = float(p_hybrid[i]), float(p_rerank[i])
        config_probs = {
            "C0": (1 - ph) * (1 - pr),
            "C2": (1 - ph) * pr,
            "C3": ph * (1 - pr),
            "C6": ph * pr,
        }
        scores = {
            cid: prob - lam * penalty_by_cfg[cid]
            for cid, prob in config_probs.items()
        }
        assignments[qid] = pick_argmax_tiebreak(scores, e_rank)
    return assignments


def full_evaluation(
    query_ids: np.ndarray,
    model_results: dict,
    df_sessions: pd.DataFrame,
    df_labels: pd.DataFrame,
    lambda_grid: list[float] | None = None,
    experiment_name: str = "",
) -> pd.DataFrame:
    """Evaluate all models with lambda sweep + baselines. Returns results DataFrame."""
    if lambda_grid is None:
        lambda_grid = LAMBDA_GRID

    energy_lookup, quality_lookup, ans_f1_lookup = build_lookups(df_sessions)
    oracle_map = df_labels.set_index("query_id")["label"].to_dict()
    penalty_by_cfg = normalized_energy_penalty(df_sessions)
    e_rank = energy_order(df_sessions)

    rows = []

    # Baselines
    for cid in NOHYDE_CONFIG_IDS:
        row = evaluate_policy(
            static_assignments(query_ids, cid), query_ids,
            energy_lookup, quality_lookup, oracle_map,
            TAU_C, TAU_F, ans_f1_lookup, policy_name=f"Static {cid}",
        )
        row.update({"strategy": "Baseline", "model": "-", "lambda": float("nan")})
        rows.append(row)

    row = evaluate_policy(
        oracle_map, query_ids, energy_lookup, quality_lookup, oracle_map,
        TAU_C, TAU_F, ans_f1_lookup, policy_name="Oracle",
    )
    row.update({"strategy": "Baseline", "model": "-", "lambda": float("nan")})
    rows.append(row)

    rng = np.random.default_rng(SEED)
    row = evaluate_policy(
        {qid: rng.choice(NOHYDE_CONFIG_IDS) for qid in query_ids},
        query_ids, energy_lookup, quality_lookup, oracle_map,
        TAU_C, TAU_F, ans_f1_lookup, policy_name="Random",
    )
    row.update({"strategy": "Baseline", "model": "-", "lambda": float("nan")})
    rows.append(row)

    # Model results with lambda sweep
    for model_name, probs in model_results.items():
        for lam in lambda_grid:
            assignments = utility_assignments(
                probs["p_hybrid"], probs["p_rerank"],
                query_ids, penalty_by_cfg, e_rank, lam,
            )
            row = evaluate_policy(
                assignments, query_ids, energy_lookup, quality_lookup, oracle_map,
                TAU_C, TAU_F, ans_f1_lookup,
                policy_name=f"{model_name} \u03bb={lam:.2f}",
            )
            row.update({"strategy": experiment_name, "model": model_name, "lambda": lam})
            rows.append(row)

    return pd.DataFrame(rows)
