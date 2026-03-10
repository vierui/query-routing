"""
KILT benchmark evaluation for RAG system.

Usage:
    python evaluate_kilt.py \
        --sessions results/sessions.json \
        --text results/text.json \
        --retrieval results/retrieval.json \
        --output results/kilt_evaluation.json
"""

import json
from pathlib import Path
from typing import Dict, List
from metrics import compute_exact_match, compute_f1, compute_rouge_l


class KILTEvaluator:
    """
    Evaluate RAG system against KILT benchmark metrics.

    Computes:
    - Answer quality: EM, F1, ROUGE-L
    - Retrieval quality: R-Precision, Recall@k
    - Joint KILT scores: KILT-EM, KILT-F1, KILT-RL
    """

    def __init__(self, sessions_file: Path, text_file: Path, retrieval_file: Path):
        """
        Load evaluation data.

        Args:
            sessions_file: Path to sessions.json (metadata + ground truth)
            text_file: Path to text.json (answer text)
            retrieval_file: Path to retrieval.json (document IDs)
        """
        self.sessions = self._load_sessions(sessions_file)
        self.texts = self._load_texts(text_file)
        self.retrievals = self._load_retrievals(retrieval_file)

    def _load_sessions(self, path: Path) -> Dict:
        """Load sessions.json as dict keyed by session_id."""
        sessions = {}
        with open(path, "r") as f:
            for line in f:
                session = json.loads(line)
                sessions[session["session_id"]] = session
        return sessions

    def _load_texts(self, path: Path) -> Dict:
        """Load text.json as dict keyed by session_id."""
        texts = {}
        with open(path, "r") as f:
            for line in f:
                text = json.loads(line)
                texts[text["session_id"]] = text
        return texts

    def _load_retrievals(self, path: Path) -> Dict:
        """Load retrieval.json as dict keyed by session_id."""
        retrievals = {}
        with open(path, "r") as f:
            for line in f:
                retrieval = json.loads(line)
                retrievals[retrieval["session_id"]] = retrieval
        return retrievals

    def evaluate_answer_quality(
        self,
        predicted: str,
        expected: str,
        query_type: str
    ) -> Dict[str, float]:
        """
        Compute answer quality metrics.

        Args:
            predicted: Predicted answer text
            expected: Gold answer text
            query_type: Query type (nq, hotpotqa, fever)

        Returns:
            {
                "exact_match": float (0 or 1),
                "f1": float (0-1),
                "rouge_l": float (0-1)
            }
        """
        em = compute_exact_match(predicted, expected)
        f1 = compute_f1(predicted, expected)
        rouge_l = compute_rouge_l(predicted, expected)

        return {
            "exact_match": em,
            "f1": f1,
            "rouge_l": rouge_l
        }

    def evaluate_retrieval_quality(
        self,
        retrieved_ids: List[str],
        gold_provenance: List[str]
    ) -> Dict[str, float]:
        """
        Compute retrieval quality metrics.

        Args:
            retrieved_ids: List of document IDs in rank order
            gold_provenance: List of gold document IDs

        Returns:
            {
                "r_precision": float (0-1),
                "recall_at_5": float (0 or 1),
                "recall_at_20": float (0 or 1),
                "num_gold_in_topk": int,
                "R": int (total gold docs)
            }
        """
        R = len(gold_provenance)

        # Handle edge case: no gold provenance
        if R == 0:
            return {
                "r_precision": 0.0,
                "recall_at_5": 0.0,
                "recall_at_20": 0.0,
                "num_gold_in_topk": 0,
                "R": 0
            }

        gold_set = set(gold_provenance)

        # R-Precision: r/R where r = gold docs in top-R
        top_r = set(retrieved_ids[:R])
        r = len(gold_set & top_r)
        r_precision = r / R

        # Recall@k: are ALL gold docs in top-k?
        top_5 = set(retrieved_ids[:5])
        top_20 = set(retrieved_ids[:20])

        recall_at_5 = 1.0 if gold_set.issubset(top_5) else 0.0
        recall_at_20 = 1.0 if gold_set.issubset(top_20) else 0.0

        return {
            "r_precision": r_precision,
            "recall_at_5": recall_at_5,
            "recall_at_20": recall_at_20,
            "num_gold_in_topk": len(gold_set & top_20),
            "R": R
        }

    def evaluate_attribution_quality(
        self,
        context_doc_ids: List[str],
        gold_provenance: List[str]
    ) -> Dict:
        """
        Compute attribution quality metrics.

        Measures how well the system used gold provenance documents
        in the final LLM context (documents that were actually shown to the LLM).

        Args:
            context_doc_ids: Document IDs used in LLM context
            gold_provenance: Gold document IDs

        Returns:
            {
                "gold_in_context": int,       # Count of gold docs in context
                "total_in_context": int,      # Total docs in context
                "context_precision": float,   # gold_in_context / total_in_context
                "context_recall": float,      # gold_in_context / total_gold
                "any_gold_used": bool         # At least one gold doc used
            }
        """
        if not context_doc_ids:
            return {
                "gold_in_context": 0,
                "total_in_context": 0,
                "context_precision": 0.0,
                "context_recall": 0.0,
                "any_gold_used": False
            }

        if not gold_provenance:
            return {
                "gold_in_context": 0,
                "total_in_context": len(context_doc_ids),
                "context_precision": 0.0,
                "context_recall": 0.0,
                "any_gold_used": False
            }

        context_set = set(context_doc_ids)
        gold_set = set(gold_provenance)

        # Count overlap
        gold_in_context = len(context_set & gold_set)

        # Precision: what fraction of context docs are gold?
        context_precision = gold_in_context / len(context_doc_ids)

        # Recall: what fraction of gold docs are in context?
        context_recall = gold_in_context / len(gold_provenance)

        return {
            "gold_in_context": gold_in_context,
            "total_in_context": len(context_doc_ids),
            "context_precision": context_precision,
            "context_recall": context_recall,
            "any_gold_used": gold_in_context > 0
        }

    def compute_kilt_scores(
        self,
        answer_metrics: Dict[str, float],
        retrieval_metrics: Dict[str, float]
    ) -> Dict[str, float]:
        """
        Compute joint KILT scores.

        KILT scores award answer metric ONLY if perfect retrieval (R-precision = 1).

        Args:
            answer_metrics: {exact_match, f1, rouge_l}
            retrieval_metrics: {r_precision, ...}

        Returns:
            {
                "kilt_em": float,
                "kilt_f1": float,
                "kilt_rouge_l": float
            }
        """
        r_precision = retrieval_metrics["r_precision"]

        # Award score only if perfect retrieval
        if r_precision == 1.0:
            return {
                "kilt_em": answer_metrics["exact_match"],
                "kilt_f1": answer_metrics["f1"],
                "kilt_rouge_l": answer_metrics["rouge_l"]
            }
        else:
            return {
                "kilt_em": 0.0,
                "kilt_f1": 0.0,
                "kilt_rouge_l": 0.0
            }

    def evaluate_session(self, session_id: str) -> Dict:
        """
        Evaluate a single session.

        Args:
            session_id: Session identifier

        Returns:
            Evaluation results dict with all metrics
        """
        session = self.sessions[session_id]
        text = self.texts.get(session_id, {})
        retrieval = self.retrievals.get(session_id, {})

        # Answer quality
        answer_metrics = self.evaluate_answer_quality(
            predicted=text.get("answer", ""),
            expected=session.get("expected_answer", ""),
            query_type=session.get("query_type", "")
        )

        # Retrieval quality (use post-rerank if available, else pre-rerank)
        if retrieval.get("reranked_docs"):
            retrieved_ids = [doc["document_id"] for doc in retrieval["reranked_docs"]]
        else:
            retrieved_ids = [doc["document_id"] for doc in retrieval.get("retrieved_docs", [])]

        retrieval_metrics = self.evaluate_retrieval_quality(
            retrieved_ids=retrieved_ids,
            gold_provenance=session.get("provenance", [])
        )

        # Attribution quality (which docs were actually used in LLM context)
        context_doc_ids = [doc["document_id"] for doc in retrieval.get("context_docs", [])]
        attribution_metrics = self.evaluate_attribution_quality(
            context_doc_ids=context_doc_ids,
            gold_provenance=session.get("provenance", [])
        )

        # KILT scores
        kilt_scores = self.compute_kilt_scores(answer_metrics, retrieval_metrics)

        return {
            "session_id": session_id,
            "query_id": session.get("query_id"),
            "query_type": session.get("query_type"),
            "config_id": session.get("config_id"),
            "answer_metrics": answer_metrics,
            "retrieval_metrics": retrieval_metrics,
            "attribution_metrics": attribution_metrics,
            "kilt_scores": kilt_scores
        }

    def evaluate_all(self) -> List[Dict]:
        """
        Evaluate all sessions.

        Returns:
            List of evaluation results (one per session)
        """
        results = []

        for session_id in self.sessions.keys():
            try:
                result = self.evaluate_session(session_id)
                results.append(result)
            except Exception as e:
                print(f"Error evaluating session {session_id}: {e}")
                continue

        return results


def main():
    """CLI entrypoint."""
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate KILT metrics")
    parser.add_argument("--sessions", type=Path, required=True,
                        help="Path to sessions.json")
    parser.add_argument("--text", type=Path, required=True,
                        help="Path to text.json")
    parser.add_argument("--retrieval", type=Path, required=True,
                        help="Path to retrieval.json")
    parser.add_argument("--output", type=Path, required=True,
                        help="Path to output kilt_evaluation.json")

    args = parser.parse_args()

    # Run evaluation
    print(f"Loading data from {args.sessions.parent}")
    evaluator = KILTEvaluator(args.sessions, args.text, args.retrieval)

    print("Evaluating all sessions...")
    results = evaluator.evaluate_all()

    # Save results
    print(f"Saving {len(results)} results to {args.output}")
    with open(args.output, "w") as f:
        for result in results:
            f.write(json.dumps(result) + "\n")

    print("Done!")


if __name__ == "__main__":
    main()
