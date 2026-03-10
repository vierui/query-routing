"""
Shared utilities for no-HyDE routing experiments.

Config space: {C0, C2, C3, C6} — all configs without HyDE.
Two binary routing decisions: hybrid search? + reranking?

This is the 1XX-series counterpart of hybrid_fixed_common.py.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable

import numpy as np
import pandas as pd
import sklearn.base
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    from xgboost import XGBClassifier
except Exception:
    XGBClassifier = None


TAU_C = 0.7
TAU_F = 0.7
N_SPLITS = 5

NOHYDE_CONFIGS = {
    "C0": {"hyde": False, "reranking": False, "search_type": "dense"},
    "C2": {"hyde": False, "reranking": True, "search_type": "dense"},
    "C3": {"hyde": False, "reranking": False, "search_type": "hybrid"},
    "C6": {"hyde": False, "reranking": True, "search_type": "hybrid"},
}
NOHYDE_CONFIG_IDS = list(NOHYDE_CONFIGS.keys())

# Most expensive non-HyDE config (used as fallback)
FALLBACK_CONFIG = "C6"

QUERY_NUM_FEATURES = [
    "q_len_tokens",
    "q_len_chars",
    "num_sentences",
    "q_np_count",
    "q_ner_count",
    "q_ner_type_diversity",
    "constraint_count",
    "q_content_word_ratio",
]
QUERY_BOOL_FEATURES = [
    "q_has_date_entity",
    "q_has_number_entity",
    "q_is_definition",
    "q_is_list_request",
    "q_has_logical_operator",
    "has_math",
    "has_code",
    "reasoning_marker",
    "q_multi_entity",
]
QUERY_CAT_FEATURES = ["q_qword"]

SEMANTIC_NUM_FEATURES = [
    "q_emb_norm",
    "q_emb_top1_sim_to_centroid",
    "q_emb_top2_sim_to_centroid",
    "q_emb_sim_gap_top1_top2",
]
SEMANTIC_CAT_FEATURES = ["q_sem_cluster_id"]


def label_dir_from_here(file_path: str | Path | None = None) -> Path:
    starts = []
    if file_path is not None:
        p = Path(file_path)
        starts.append(p.parent if p.suffix else p)
    starts.append(Path.cwd())

    checked = set()
    rels = (
        "experiments/hotpot/output/label",
        "scripts/experiments/hotpot/output/label",
        "src/lkc-llm/scripts/experiments/hotpot/output/label",
    )

    for start in starts:
        start = start.resolve()
        if str(start) in checked:
            continue
        checked.add(str(start))

        for base in [start, *start.parents]:
            for rel in rels:
                cand = base / rel
                if (
                    (cand / "features_decision_nohyde.parquet").exists()
                    and (cand / "aggregated_sessions.parquet").exists()
                ):
                    return cand

    raise FileNotFoundError(
        "Could not locate HotPot label directory. "
        "Expected a path containing features_decision_nohyde.parquet "
        "and aggregated_sessions.parquet."
    )


def load_nohyde_data(label_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    df_features = pd.read_parquet(label_dir / "features_decision_nohyde.parquet")
    df_sessions = pd.read_parquet(label_dir / "aggregated_sessions.parquet")

    df_sessions = df_sessions[df_sessions["config_id"].isin(NOHYDE_CONFIG_IDS)].copy()
    df_sessions = df_sessions[df_sessions["query_id"].isin(df_features["query_id"])].copy()

    return df_features, df_sessions


def build_nohyde_labels(
    df_sessions: pd.DataFrame,
    tau_c: float = TAU_C,
    tau_f: float = TAU_F,
    label_col: str = "label",
) -> pd.DataFrame:
    rows = []
    df_valid = df_sessions[
        df_sessions["factual_correctness"].notna() & df_sessions["faithfulness"].notna()
    ].copy()

    for qid, qdf in df_valid.groupby("query_id"):
        passing = qdf[
            (qdf["factual_correctness"] >= tau_c) &
            (qdf["faithfulness"] >= tau_f)
        ]

        if len(passing) > 0:
            best = passing.sort_values(["energy_total_j", "config_id"]).iloc[0]
        else:
            best = qdf.sort_values(
                ["factual_correctness", "faithfulness", "energy_total_j"],
                ascending=[False, False, True],
            ).iloc[0]

        rows.append(
            {
                "query_id": qid,
                label_col: best["config_id"],
                "label_energy_j": best["energy_total_j"],
                "label_fc": best["factual_correctness"],
                "label_faith": best["faithfulness"],
                "had_passing": len(passing) > 0,
                "num_passing": len(passing),
            }
        )

    return pd.DataFrame(rows)


def build_train_frame(
    df_features: pd.DataFrame,
    df_labels: pd.DataFrame,
    label_col: str = "label",
) -> pd.DataFrame:
    return df_features.drop(columns=["label_config_id"], errors="ignore").merge(
        df_labels[["query_id", label_col]], on="query_id", how="inner"
    )


def ensure_bool_int(df: pd.DataFrame, bool_cols: Iterable[str]) -> None:
    cols = [c for c in bool_cols if c in df.columns]
    if cols:
        df[cols] = df[cols].fillna(0).astype(int)


def available_cols(df: pd.DataFrame, cols: Iterable[str]) -> list[str]:
    return [c for c in cols if c in df.columns]


def make_preprocessor(
    num_cols: list[str],
    bool_cols: list[str],
    cat_cols: list[str],
) -> ColumnTransformer:
    transformers = []

    if num_cols:
        num_pipe = Pipeline(
            [
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
            ]
        )
        transformers.append(("num", num_pipe, num_cols))

    if bool_cols:
        bool_pipe = Pipeline(
            [
                ("impute", SimpleImputer(strategy="most_frequent")),
            ]
        )
        transformers.append(("bool", bool_pipe, bool_cols))

    if cat_cols:
        cat_pipe = Pipeline(
            [
                ("impute", SimpleImputer(strategy="most_frequent")),
                (
                    "ohe",
                    OneHotEncoder(
                        handle_unknown="infrequent_if_exist",
                        sparse_output=False,
                    ),
                ),
            ]
        )
        transformers.append(("cat", cat_pipe, cat_cols))

    return ColumnTransformer(transformers=transformers)


def get_models(task: str) -> Dict[str, object]:
    if task not in {"binary", "multiclass"}:
        raise ValueError(f"Unknown task: {task}")

    models: Dict[str, object] = {
        "LogReg": LogisticRegression(
            solver="lbfgs",
            C=0.1,
            max_iter=2000,
            random_state=42,
        ),
        "RF": RandomForestClassifier(
            n_estimators=300,
            max_depth=8,
            min_samples_leaf=5,
            random_state=42,
            n_jobs=-1,
        ),
    }

    if XGBClassifier is not None:
        if task == "binary":
            models["XGB"] = XGBClassifier(
                objective="binary:logistic",
                eval_metric="logloss",
                n_estimators=400,
                learning_rate=0.05,
                max_depth=4,
                subsample=0.8,
                colsample_bytree=0.8,
                min_child_weight=2,
                reg_lambda=1.0,
                tree_method="hist",
                random_state=42,
                n_jobs=-1,
            )
        else:
            models["XGB"] = XGBClassifier(
                objective="multi:softprob",
                eval_metric="mlogloss",
                num_class=len(NOHYDE_CONFIG_IDS),
                n_estimators=400,
                learning_rate=0.05,
                max_depth=4,
                subsample=0.8,
                colsample_bytree=0.8,
                min_child_weight=2,
                reg_lambda=1.0,
                tree_method="hist",
                random_state=42,
                n_jobs=-1,
            )

    return models


def build_lookups(df_sessions: pd.DataFrame) -> tuple[dict, pd.DataFrame, dict | None]:
    energy_lookup = df_sessions.set_index(["query_id", "config_id"])["energy_total_j"].to_dict()
    quality_lookup = df_sessions.set_index(["query_id", "config_id"])[
        ["factual_correctness", "faithfulness"]
    ]

    ans_f1_lookup = None
    if "ans_f1" in df_sessions.columns:
        ans_f1_lookup = df_sessions.set_index(["query_id", "config_id"])["ans_f1"].to_dict()

    return energy_lookup, quality_lookup, ans_f1_lookup


def evaluate_policy(
    assignments: dict,
    query_ids: np.ndarray,
    energy_lookup: dict,
    quality_lookup: pd.DataFrame,
    oracle_map: dict,
    tau_c: float = TAU_C,
    tau_f: float = TAU_F,
    ans_f1_lookup: dict | None = None,
    policy_name: str | None = None,
) -> dict:
    energies, passes, fcs, faiths, ans_f1s = [], [], [], [], []
    y_true_cfg, y_pred_cfg = [], []

    for qid in query_ids:
        cid = assignments.get(qid, FALLBACK_CONFIG)
        energies.append(energy_lookup.get((qid, cid), np.nan))
        y_pred_cfg.append(cid)
        y_true_cfg.append(oracle_map.get(qid, ""))

        if (qid, cid) in quality_lookup.index:
            q = quality_lookup.loc[(qid, cid)]
            fc = q["factual_correctness"]
            faith = q["faithfulness"]
        else:
            fc = np.nan
            faith = np.nan

        fcs.append(fc)
        faiths.append(faith)
        passes.append((fc >= tau_c) and (faith >= tau_f) if pd.notna(fc) and pd.notna(faith) else False)

        if ans_f1_lookup is not None:
            ans_f1s.append(ans_f1_lookup.get((qid, cid), np.nan))

    out = {
        "policy": policy_name,
        "pass_rate": float(np.mean(passes)),
        "mean_fc": float(np.nanmean(fcs)),
        "mean_faith": float(np.nanmean(faiths)),
        "mean_energy_j": float(np.nanmean(energies)),
        "median_energy_j": float(np.nanmedian(energies)),
        "config_acc": float(
            np.mean([assignments.get(qid, FALLBACK_CONFIG) == oracle_map.get(qid, "") for qid in query_ids])
        ),
        "config_f1_macro": float(f1_score(y_true_cfg, y_pred_cfg, average="macro", zero_division=0)),
        "config_f1_weighted": float(f1_score(y_true_cfg, y_pred_cfg, average="weighted", zero_division=0)),
    }

    if ans_f1_lookup is not None:
        out["mean_ans_f1"] = float(np.nanmean(ans_f1s))

    return out


def pass_matrix(
    df_sessions: pd.DataFrame,
    query_ids: np.ndarray,
    tau_c: float = TAU_C,
    tau_f: float = TAU_F,
) -> pd.DataFrame:
    df = df_sessions.copy()
    df["_pass"] = (
        (df["factual_correctness"] >= tau_c) &
        (df["faithfulness"] >= tau_f)
    ).astype(int)

    pivot = df.pivot_table(
        index="query_id",
        columns="config_id",
        values="_pass",
        aggfunc="first",
    )
    pivot = pivot.reindex(query_ids)
    return pivot.fillna(0).astype(int)


def score_matrix(
    probs_by_config: dict[str, np.ndarray],
    config_penalty: dict[str, float],
    lambda_cost: float,
) -> dict[str, np.ndarray]:
    return {
        cid: probs_by_config[cid] - lambda_cost * config_penalty[cid]
        for cid in NOHYDE_CONFIG_IDS
    }


def mean_energy_by_config(df_sessions: pd.DataFrame) -> pd.Series:
    return (
        df_sessions.groupby("config_id")["energy_total_j"]
        .mean()
        .reindex(NOHYDE_CONFIG_IDS)
    )


def normalized_energy_penalty(df_sessions: pd.DataFrame) -> dict[str, float]:
    mean_e = mean_energy_by_config(df_sessions)
    mn, mx = mean_e.min(), mean_e.max()
    if pd.isna(mn) or pd.isna(mx) or mx <= mn:
        return {cid: 0.0 for cid in NOHYDE_CONFIG_IDS}

    norm = (mean_e - mn) / (mx - mn)
    return {cid: float(norm.get(cid, 0.0)) for cid in NOHYDE_CONFIG_IDS}


def energy_order(df_sessions: pd.DataFrame) -> list[str]:
    return (
        df_sessions.groupby("config_id")["energy_total_j"]
        .mean()
        .sort_values()
        .index.tolist()
    )


def pick_argmax_tiebreak(scores: dict[str, float], tie_break_order: list[str]) -> str:
    best_score = max(scores.values())
    winners = [cid for cid, s in scores.items() if s == best_score]
    if len(winners) == 1:
        return winners[0]

    rank = {cid: i for i, cid in enumerate(tie_break_order)}
    return sorted(winners, key=lambda c: rank.get(c, 10**6))[0]


def static_assignments(query_ids: np.ndarray, cid: str) -> dict:
    return {qid: cid for qid in query_ids}
