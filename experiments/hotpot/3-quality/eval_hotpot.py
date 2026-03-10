#!/usr/bin/env python3
"""
HotpotQA-specific quality metrics for full batch.

Computes Ans/Sup/Joint P/R/F1 for all sessions:
- Ans: token-level precision/recall/F1 (SQuAD normalization)
- Sup: title-level precision/recall/F1 (context_doc titles vs gold_titles)
- Joint: product of Ans and Sup

Usage:
    cd src/lkc-llm
    uv run python scripts/experiments/hotpot/3-quality/eval_hotpot.py
"""

import html
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, Set, Tuple

import pandas as pd

# ---------------------------------------------------------------------------
# Path setup: import string matching utilities from kilt evaluation
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).parent.resolve()           # hotpot/3-quality/
HOTPOT_DIR = SCRIPT_DIR.parent                         # hotpot/
KILT_EVAL_DIR = HOTPOT_DIR.parent / "kilt" / "evaluation"
sys.path.insert(0, str(KILT_EVAL_DIR))

from metrics import normalize_answer

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DATA_DIR = HOTPOT_DIR / "2-output"
QUERIES_FILE = HOTPOT_DIR / "1-setup" / "queries_hotpot.json"
OUTPUT_FILE = SCRIPT_DIR / "hotpot_evaluation.csv"


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_jsonl(path: Path) -> Dict[str, dict]:
    """Load JSONL into dict keyed by session_id."""
    data = {}
    with open(path) as f:
        for line in f:
            if line.strip():
                obj = json.loads(line)
                data[obj["session_id"]] = obj
    return data


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_answer_prf(predicted: str, expected: str) -> Tuple[float, float, float]:
    """Token-level precision, recall, F1 with SQuAD normalization."""
    pred_tokens = normalize_answer(predicted).split()
    exp_tokens = normalize_answer(expected).split()

    if not pred_tokens or not exp_tokens:
        return 0.0, 0.0, 0.0

    common = Counter(pred_tokens) & Counter(exp_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0, 0.0, 0.0

    precision = num_same / len(pred_tokens)
    recall = num_same / len(exp_tokens)
    f1 = 2 * precision * recall / (precision + recall)
    return precision, recall, f1


def compute_sp_prf(predicted_titles: Set[str], gold_titles: Set[str]) -> Tuple[float, float, float]:
    """Supporting facts precision, recall, F1 at title level."""
    tp = len(predicted_titles & gold_titles)
    prec = tp / len(predicted_titles) if predicted_titles else 0.0
    rec = tp / len(gold_titles) if gold_titles else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return prec, rec, f1


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=== HotpotQA Metrics Evaluation ===")

    # Load data
    print("\nLoading data...")
    sessions = load_jsonl(DATA_DIR / "sessions.json")
    texts = load_jsonl(DATA_DIR / "text.json")
    retrievals = load_jsonl(DATA_DIR / "retrieval.json")

    with open(QUERIES_FILE) as f:
        all_queries = json.load(f)
    queries = {q["query_id"]: q for q in all_queries}

    print(f"  Sessions: {len(sessions)}, Texts: {len(texts)}, "
          f"Retrievals: {len(retrievals)}, Queries: {len(queries)}")

    # Compute metrics for each session
    print("\nComputing metrics...")
    results = []

    for sid, session in sessions.items():
        text = texts.get(sid)
        retrieval = retrievals.get(sid)
        if not text:
            continue

        query = queries.get(session.get("query_id", ""))
        if not query:
            continue

        predicted_answer = text.get("answer", "")
        expected_answer = query.get("expected_answer", "")
        gold_titles = set(query.get("gold_titles", []))

        # Predicted titles from context docs
        predicted_titles = set()
        if retrieval:
            for doc in retrieval.get("context_docs", []):
                name = doc.get("document_name")
                if name:
                    predicted_titles.add(html.unescape(name))

        # Ans metrics
        ans_p, ans_r, ans_f1 = compute_answer_prf(predicted_answer, expected_answer)

        # Sup metrics
        sup_p, sup_r, sup_f1 = compute_sp_prf(predicted_titles, gold_titles)

        # Joint metrics (product of Ans and Sup)
        joint_p = ans_p * sup_p
        joint_r = ans_r * sup_r
        joint_f1 = (
            2 * joint_p * joint_r / (joint_p + joint_r)
            if (joint_p + joint_r) > 0
            else 0.0
        )

        results.append({
            "session_id": sid,
            "config_id": session.get("config_id", ""),
            "query_id": session.get("query_id", ""),
            "query_type": session.get("query_type", ""),
            "ans_p": ans_p,
            "ans_r": ans_r,
            "ans_f1": ans_f1,
            "sup_p": sup_p,
            "sup_r": sup_r,
            "sup_f1": sup_f1,
            "joint_p": joint_p,
            "joint_r": joint_r,
            "joint_f1": joint_f1,
        })

    df = pd.DataFrame(results)
    df.to_csv(OUTPUT_FILE, index=False)

    # Summary
    print(f"\nSaved {len(df)} results to {OUTPUT_FILE}")
    print(f"\nMean metrics:")
    for col in ["ans_f1", "sup_f1", "joint_f1"]:
        print(f"  {col}: {df[col].mean():.3f}")

    print(f"\nMean metrics by config:")
    summary = df.groupby("config_id")[["ans_f1", "sup_f1", "joint_f1"]].mean()
    print(summary.round(3).to_string())


if __name__ == "__main__":
    main()
