"""
Ragas quality evaluation for KILT batch results.

Evaluates answer quality using ragas metrics by:
1. Loading batch results (sessions, text, retrieval)
2. Fetching context text from Milvus
3. Running ragas metrics (Faithfulness, FactualCorrectness, etc.)

Usage:
    python evaluate_ragas.py \
        --sessions ../results/sessions.json \
        --text ../results/text.json \
        --retrieval ../results/retrieval.json \
        --queries ../queries_kilt.json \
        --output ../results/ragas_evaluation.csv \
        --num-workers 4 \
        --batch-size 100

Requires env vars: NODE_MILVUS, NODE_VLLM (or --milvus-uri, --llm-url)
"""

import json
import os
import argparse
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional
from urllib.parse import urlparse


import pandas as pd
from pymilvus import connections, Collection
import warnings
# Suppress deprecation warnings for legacy metrics API (needed for evaluate() compatibility)
warnings.filterwarnings("ignore", message=".*deprecated.*ragas.metrics.*")

from ragas import evaluate, EvaluationDataset, SingleTurnSample
from ragas.llms import llm_factory
from ragas.run_config import RunConfig
# Using legacy metrics API because evaluate() requires ragas.metrics.base.Metric instances
# The collections API (ragas.metrics.collections) is not compatible with evaluate()
from ragas.metrics import (
    LLMContextPrecisionWithReference,
    LLMContextRecall,
    Faithfulness,
    FactualCorrectness,
)
from ragas.metrics._factual_correctness import (
    ClaimDecompositionInput,
    ClaimDecompositionOutput,
)
from ragas.prompt import PydanticPrompt
from openai import AsyncOpenAI


# ---------------------------------------------------------------------------
# Custom Prompt for FactualCorrectness (vLLM compatibility)
# ---------------------------------------------------------------------------

class RobustClaimDecompositionPrompt(
    PydanticPrompt[ClaimDecompositionInput, ClaimDecompositionOutput]
):
    """
    Robust claim decomposition prompt with explicit JSON formatting
    for compatibility with vLLM/local models.
    """
    instruction = """Break down the response into independent, verifiable claims.

OUTPUT FORMAT: Respond with ONLY a valid JSON object. No markdown, no explanation.
{"claims": ["claim 1", "claim 2"]}

Each claim should:
- Be a complete standalone statement
- Be factually verifiable
- Not use pronouns (replace with proper nouns)
"""
    input_model = ClaimDecompositionInput
    output_model = ClaimDecompositionOutput
    examples = [
        (
            ClaimDecompositionInput(
                response="Paris is the capital of France. It has a population of over 2 million."
            ),
            ClaimDecompositionOutput(
                claims=[
                    "Paris is the capital of France.",
                    "Paris has a population of over 2 million."
                ]
            ),
        ),
    ]


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

TOP_K_CONTEXTS = 3


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_jsonl(path: Path) -> Dict[str, dict]:
    """Load a JSONL file into a dict keyed by session_id."""
    data = {}
    with open(path) as f:
        for line in f:
            obj = json.loads(line)
            data[obj["session_id"]] = obj
    return data


def load_queries(path: Path) -> Dict[str, dict]:
    """Load queries_kilt.json into a dict keyed by query_id."""
    with open(path) as f:
        queries = json.load(f)
    return {q["query_id"]: q for q in queries}


# ---------------------------------------------------------------------------
# Milvus context fetching (load collection once)
# ---------------------------------------------------------------------------

def connect_milvus(uri: str, db_name: str = "kilt"):
    """Connect to Milvus."""
    connections.connect(alias="default", uri=uri, db_name=db_name, timeout=30)


def ensure_milvus_port(uri: str) -> str:
    """Ensure the URI uses port 19530 for gRPC connections."""
    parsed = urlparse(uri)
    return f"{parsed.scheme}://{parsed.hostname}:19530"


def get_collection(collection_name: str) -> Collection:
    """Load and return a Milvus collection (call once, reuse)."""
    coll = Collection(collection_name)
    coll.load()
    return coll


def fetch_context_by_chunk_id(
    coll: Collection,
    chunk_id: str,
    cache: Dict[str, Optional[str]],
) -> Optional[str]:
    """Fetch a single chunk by its Milvus primary key."""
    if chunk_id in cache:
        return cache[chunk_id]
    results = coll.query(
        expr=f'id == "{chunk_id}"',
        output_fields=["content"],
        limit=1,
    )
    text = results[0].get("content") if results else None
    cache[chunk_id] = text
    return text


def fetch_contexts_for_document_ids(
    coll: Collection,
    document_ids: List[str],
    cache: Dict[str, List[str]],
) -> List[str]:
    """
    Fallback: fetch chunks by document_id when chunk_id is unavailable.

    Fetches all chunks for each document_id, sorts by Milvus primary key
    for deterministic ordering, and takes the first N (where N = number of
    times that document_id appears in context_docs).
    """
    doc_counts = Counter(document_ids)
    contexts: List[str] = []

    for doc_id, needed in doc_counts.items():
        if doc_id not in cache:
            pool = max(needed * 3, 10)
            results = coll.query(
                expr=f'document_id == "{doc_id}"',
                output_fields=["id", "content"],
                limit=pool,
            )
            results.sort(key=lambda r: r.get("id", ""))
            cache[doc_id] = [r["content"] for r in results if r.get("content")]

        contexts.extend(cache[doc_id][:needed])

    return [c for c in contexts if c]


def fetch_contexts_for_context_docs(
    coll: Collection,
    context_docs: List[dict],
    chunk_cache: Dict[str, Optional[str]],
    doc_cache: Dict[str, List[str]],
) -> List[str]:
    """
    Fetch context passages for a session's context_docs.

    If chunk_id is present (new data), fetches exact chunks by primary key.
    Otherwise falls back to document_id-based fetching with deterministic ordering.
    """
    if not context_docs:
        return []

    has_chunk_ids = all(d.get("chunk_id") for d in context_docs)

    if has_chunk_ids:
        contexts = []
        for doc in context_docs:
            text = fetch_context_by_chunk_id(coll, doc["chunk_id"], chunk_cache)
            if text:
                contexts.append(text)
        return contexts

    document_ids = [d["document_id"] for d in context_docs if d.get("document_id")]
    if not document_ids:
        return []

    return fetch_contexts_for_document_ids(coll, document_ids, doc_cache)


# ---------------------------------------------------------------------------
# Build ragas samples
# ---------------------------------------------------------------------------

def build_samples(
    sessions: Dict[str, dict],
    texts: Dict[str, dict],
    retrievals: Dict[str, dict],
    queries: Dict[str, dict],
    collection_name: str,
    session_ids: Optional[List[str]] = None,
) -> List[dict]:
    """
    Build ragas SingleTurnSample list.

    Returns list of dicts with keys:
        session_id, config_id, query_id, query_type, sample (SingleTurnSample)
    """
    chunk_cache: Dict[str, Optional[str]] = {}
    doc_cache: Dict[str, List[str]] = {}
    samples: List[dict] = []

    coll = get_collection(collection_name)  # load once

    ids = session_ids or list(sessions.keys())
    total = len(ids)

    for i, sid in enumerate(ids):
        session = sessions[sid]
        text = texts.get(sid)
        retrieval = retrievals.get(sid)
        query = queries.get(session["query_id"])

        if not text or not query:
            continue

        context_docs = retrieval.get("context_docs", []) if retrieval else []
        retrieved_contexts = fetch_contexts_for_context_docs(
            coll, context_docs, chunk_cache, doc_cache
        )

        if not retrieved_contexts:
            continue

        sample = SingleTurnSample(
            user_input=query["question"],
            response=text["answer"],
            reference=session.get("expected_answer", query.get("expected_answer", "")),
            retrieved_contexts=retrieved_contexts,
        )

        samples.append({
            "session_id": sid,
            "config_id": session.get("config_id", ""),
            "query_id": session.get("query_id", ""),
            "query_type": session.get("query_type", ""),
            "sample": sample,
        })

        if (i + 1) % 200 == 0:
            print(f"  Built {i + 1}/{total} samples "
                  f"(chunk_cache: {len(chunk_cache)}, doc_cache: {len(doc_cache)})")

    print(f"  Built {len(samples)} samples total "
          f"(chunk_cache: {len(chunk_cache)}, doc_cache: {len(doc_cache)})")
    return samples


# ---------------------------------------------------------------------------
# Ragas evaluation
# ---------------------------------------------------------------------------

def run_ragas_evaluation(
    samples: List[dict],
    llm_url: str,
    model: str,
    num_workers: int,
    batch_size: int,
    output_path: Path,
    checkpoint_path: Optional[Path] = None,
    max_context_chars: int = 6000,
):
    """
    Run ragas evaluation using the proper evaluate() API.

    Uses ragas's built-in parallelization across metrics and samples,
    with automatic error handling and retries.
    """
    # Setup LLM client
    client = AsyncOpenAI(base_url=llm_url, api_key="-", timeout=180)
    evaluator_llm = llm_factory(model=model, client=client)

    # Create customized FactualCorrectness with robust prompt for vLLM compatibility
    factual_correctness_metric = FactualCorrectness(llm=evaluator_llm)
    factual_correctness_metric.claim_decomposition_prompt = RobustClaimDecompositionPrompt()

    # Define metrics once (ragas evaluates all in parallel)
    metrics = [
        Faithfulness(llm=evaluator_llm),
        factual_correctness_metric,
        LLMContextPrecisionWithReference(llm=evaluator_llm),
        LLMContextRecall(llm=evaluator_llm),
    ]
    metric_names = [m.name for m in metrics]
    print(f"  Metrics: {metric_names}")

    # Run configuration for parallelization
    run_config = RunConfig(
        max_workers=num_workers,
        timeout=180,
        max_retries=3,
    )

    # Load checkpoint if exists
    completed_ids: set = set()
    all_results: List[dict] = []
    if checkpoint_path and checkpoint_path.exists():
        existing = pd.read_csv(checkpoint_path)
        completed_ids = set(existing["session_id"].tolist())
        all_results = existing.to_dict("records")
        print(f"Loaded checkpoint with {len(completed_ids)} completed sessions")

    # Filter out already-completed
    remaining = [s for s in samples if s["session_id"] not in completed_ids]
    print(f"Evaluating {len(remaining)} remaining samples in batches of {batch_size}")

    # Process in batches for memory management and checkpointing
    for batch_start in range(0, len(remaining), batch_size):
        batch = remaining[batch_start : batch_start + batch_size]
        batch_num = batch_start // batch_size + 1
        total_batches = (len(remaining) + batch_size - 1) // batch_size

        print(f"\nBatch {batch_num}/{total_batches} ({len(batch)} samples)")
        t0 = time.time()

        # Build EvaluationDataset for this batch
        dataset_samples = []
        for s in batch:
            sample = s["sample"]
            # Limit contexts to reduce prompt size
            ctxs = [c[:max_context_chars] for c in sample.retrieved_contexts][:TOP_K_CONTEXTS]
            dataset_samples.append(SingleTurnSample(
                user_input=sample.user_input,
                response=sample.response,
                reference=sample.reference,
                retrieved_contexts=ctxs,
            ))

        eval_dataset = EvaluationDataset(samples=dataset_samples)

        # Single evaluate() call - handles all metrics in parallel
        try:
            results = evaluate(
                dataset=eval_dataset,
                metrics=metrics,
                run_config=run_config,
                raise_exceptions=False,  # Return NaN on failure instead of crashing
                show_progress=True,
            )

            # Convert results to dataframe
            result_df = results.to_pandas()

            # Merge with metadata
            for idx, row in result_df.iterrows():
                meta = batch[idx]
                record = {
                    "session_id": meta["session_id"],
                    "config_id": meta["config_id"],
                    "query_id": meta["query_id"],
                    "query_type": meta["query_type"],
                }
                # Add metric scores (ragas may include params in column names like "factual_correctness(mode=f1)")
                for m in metrics:
                    # Try exact match first, then lowercase, then partial match with params
                    metric_name = m.name
                    col_name = None
                    for col in result_df.columns:
                        if col == metric_name or col == metric_name.lower():
                            col_name = col
                            break
                        if col.startswith(metric_name) or col.startswith(metric_name.lower()):
                            col_name = col
                            break
                    record[metric_name] = row.get(col_name, float("nan")) if col_name else float("nan")
                all_results.append(record)

            # Save checkpoint after each successful batch
            df = pd.DataFrame(all_results)
            save_path = checkpoint_path or output_path
            df.to_csv(save_path, index=False)

            elapsed = time.time() - t0
            print(f"  Batch {batch_num} done in {elapsed:.1f}s — saved {len(all_results)} total")

        except Exception as e:
            print(f"  Batch {batch_num} failed: {e}")
            # Continue to next batch instead of crashing
            continue

    # Final save
    df = pd.DataFrame(all_results)
    df.to_csv(output_path, index=False)
    print(f"\nDone. Saved {len(df)} results to {output_path}")
    return df


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Ragas evaluation of KILT batch results")

    # Data paths
    parser.add_argument("--sessions", type=Path, required=True,
                        help="Path to sessions.json")
    parser.add_argument("--text", type=Path, required=True,
                        help="Path to text.json")
    parser.add_argument("--retrieval", type=Path, required=True,
                        help="Path to retrieval.json")
    parser.add_argument("--queries", type=Path, required=True,
                        help="Path to queries_kilt.json")
    parser.add_argument("--output", type=Path, required=True,
                        help="Output CSV path")

    # Infrastructure
    parser.add_argument("--milvus-uri", type=str,
                        default=os.getenv("NODE_MILVUS", "http://localhost:19530"),
                        help="Milvus URI (default: NODE_MILVUS env or localhost:19530)")
    parser.add_argument("--milvus-db", type=str, default="kilt")
    parser.add_argument("--milvus-collection", type=str, default="documents")
    parser.add_argument("--llm-url", type=str,
                        default=os.getenv("NODE_VLLM", "http://localhost:8000") + "/v1",
                        help="vLLM OpenAI-compatible endpoint")
    parser.add_argument("--model", type=str,
                        default=os.getenv("MODEL", "google/gemma-3n-E4B-it"))

    # Execution
    parser.add_argument("--num-workers", type=int, default=4,
                        help="Number of parallel workers for ragas evaluation")
    parser.add_argument("--batch-size", type=int, default=100,
                        help="Batch size for checkpointing (all metrics evaluated in parallel)")
    parser.add_argument("--limit", type=int, default=0,
                        help="Limit number of sessions to evaluate (0 = all)")
    parser.add_argument("--max-context-chars", type=int, default=4000,
                        help="Max chars per context string (truncate to fit LLM context window)")

    args = parser.parse_args()

    # Ensure Milvus URI has port
    milvus_uri = ensure_milvus_port(args.milvus_uri)

    print("=== Ragas Evaluation ===")
    print(f"Milvus: {milvus_uri} / {args.milvus_db} / {args.milvus_collection}")
    print(f"LLM: {args.llm_url} ({args.model})")
    print(f"Workers: {args.num_workers}, Batch size: {args.batch_size}")

    # Load data
    print("\nLoading data...")
    sessions = load_jsonl(args.sessions)
    texts = load_jsonl(args.text)
    retrievals = load_jsonl(args.retrieval)
    queries = load_queries(args.queries)
    print(f"  Sessions: {len(sessions)}, Texts: {len(texts)}, "
          f"Retrievals: {len(retrievals)}, Queries: {len(queries)}")

    # Connect to Milvus
    print("\nConnecting to Milvus...")
    connect_milvus(milvus_uri, args.milvus_db)

    # Build samples
    print("\nBuilding ragas samples (fetching contexts from Milvus)...")
    session_ids = list(sessions.keys())
    if args.limit > 0:
        session_ids = session_ids[: args.limit]

    samples = build_samples(
        sessions, texts, retrievals, queries,
        args.milvus_collection, session_ids
    )

    # Run evaluation
    print("\nRunning ragas evaluation...")
    checkpoint_path = args.output.with_suffix(".checkpoint.csv")
    run_ragas_evaluation(
        samples=samples,
        llm_url=args.llm_url,
        model=args.model,
        num_workers=args.num_workers,
        batch_size=args.batch_size,
        output_path=args.output,
        checkpoint_path=checkpoint_path,
        max_context_chars=args.max_context_chars,
    )

    # Cleanup checkpoint on success
    if checkpoint_path.exists():
        checkpoint_path.unlink()
        print("Removed checkpoint file")


if __name__ == "__main__":
    main()