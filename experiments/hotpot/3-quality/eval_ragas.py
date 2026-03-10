#!/usr/bin/env python3
"""
RAGAS quality evaluation for HotpotQA batch results.

Self-contained script — no external project imports.
Evaluates 4 metrics: Faithfulness, FactualCorrectness,
LLMContextPrecisionWithReference, LLMContextRecall.

Usage:
    cd src/lkc-llm
    NODE_MILVUS=http://<NODE_MILVUS> \
    NODE_VLLM=http://<NODE_VLLM> \
    MODEL=Qwen/Qwen2.5-14B-Instruct \
    uv run python scripts/experiments/hotpot/3-quality/eval_ragas.py
"""

import argparse
import hashlib
import json
import os
import time
import warnings
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional
from urllib.parse import urlparse

import pandas as pd
from pymilvus import connections, Collection
from langchain_openai import ChatOpenAI

warnings.filterwarnings("ignore", message=".*deprecated.*ragas.metrics.*")

from ragas import evaluate, EvaluationDataset, SingleTurnSample
from ragas.llms import LangchainLLMWrapper
from ragas.run_config import RunConfig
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

SCRIPT_DIR = Path(__file__).parent.resolve()           # hotpot/3-quality/
HOTPOT_DIR = SCRIPT_DIR.parent                         # hotpot/
OUTPUT_DIR = SCRIPT_DIR                                # 3-quality/
DATA_DIR = HOTPOT_DIR / "2-output"
QUERIES_FILE = HOTPOT_DIR / "1-setup" / "queries_hotpot.json"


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
    """Load queries JSON into a dict keyed by query_id."""
    with open(path) as f:
        queries = json.load(f)
    return {q["query_id"]: q for q in queries}


# ---------------------------------------------------------------------------
# Milvus context fetching
# ---------------------------------------------------------------------------

def ensure_milvus_port(uri: str) -> str:
    """Ensure the URI uses port 19530 for gRPC connections."""
    parsed = urlparse(uri)
    return f"{parsed.scheme}://{parsed.hostname}:19530"


def connect_milvus(uri: str, db_name: str = "hotpot_1000"):
    """Connect to Milvus."""
    connections.connect(alias="default", uri=uri, db_name=db_name, timeout=30)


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

MILVUS_BATCH_SIZE = 500  # max chunk_ids per IN query


def prefetch_chunks(
    coll: Collection,
    retrievals: Dict[str, dict],
    session_ids: List[str],
) -> Dict[str, Optional[str]]:
    """
    Bulk-fetch all unique chunk_ids from Milvus in batched IN queries.
    Returns a dict mapping chunk_id → content text.
    """
    all_chunk_ids: set = set()
    for sid in session_ids:
        retrieval = retrievals.get(sid)
        if not retrieval:
            continue
        for doc in retrieval.get("context_docs", []):
            cid = doc.get("chunk_id")
            if cid:
                all_chunk_ids.add(cid)

    print(f"  Prefetching {len(all_chunk_ids)} unique chunks from Milvus...")
    cache: Dict[str, Optional[str]] = {}
    chunk_list = list(all_chunk_ids)

    for i in range(0, len(chunk_list), MILVUS_BATCH_SIZE):
        batch = chunk_list[i : i + MILVUS_BATCH_SIZE]
        id_list = '", "'.join(batch)
        results = coll.query(
            expr=f'id in ["{id_list}"]',
            output_fields=["id", "content"],
            limit=len(batch),
        )
        for r in results:
            cache[r["id"]] = r.get("content")
        # Mark missing ids
        fetched = {r["id"] for r in results}
        for cid in batch:
            if cid not in fetched:
                cache[cid] = None

    print(f"  Fetched {sum(1 for v in cache.values() if v is not None)}/{len(cache)} chunks")
    return cache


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
    ids = session_ids or list(sessions.keys())
    total = len(ids)

    coll = get_collection(collection_name)

    # Bulk-fetch all chunks upfront
    chunk_cache = prefetch_chunks(coll, retrievals, ids)
    doc_cache: Dict[str, List[str]] = {}

    samples: List[dict] = []
    for i, sid in enumerate(ids):
        session = sessions[sid]
        text = texts.get(sid)
        retrieval = retrievals.get(sid)
        query = queries.get(session["query_id"])

        if not text or not query:
            continue

        context_docs = retrieval.get("context_docs", []) if retrieval else []

        # Use pre-filled cache for chunk_id lookups
        retrieved_contexts = fetch_contexts_for_context_docs(
            coll, context_docs, chunk_cache, doc_cache
        )

        if not retrieved_contexts:
            continue

        raw_answer = session.get("expected_answer", query.get("expected_answer", ""))
        enriched_ref = f"The answer to the question '{query['question']}' is: {raw_answer}"

        sample = SingleTurnSample(
            user_input=query["question"],
            response=text["answer"],
            reference=enriched_ref,
            retrieved_contexts=retrieved_contexts,
        )

        samples.append({
            "session_id": sid,
            "config_id": session.get("config_id", ""),
            "query_id": session.get("query_id", ""),
            "query_type": session.get("query_type", ""),
            "sample": sample,
        })

        if (i + 1) % 2000 == 0:
            print(f"  Built {i + 1}/{total} samples")

    print(f"  Built {len(samples)} samples total")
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
    langchain_llm = ChatOpenAI(
        model=model,
        base_url=llm_url,
        api_key="-",
        timeout=180,
    )
    evaluator_llm = LangchainLLMWrapper(langchain_llm)

    # Create customized FactualCorrectness with robust prompt for vLLM compatibility
    factual_correctness_metric = FactualCorrectness(llm=evaluator_llm, mode="recall")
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

    # --- Deduplication: group samples with identical RAGAS inputs ---
    # Configs with the same (query, answer, contexts) produce identical scores.
    # Evaluate once per unique fingerprint, then copy scores to duplicates.
    def _fingerprint(s: dict) -> str:
        sample = s["sample"]
        ctxs = [c[:max_context_chars] for c in sample.retrieved_contexts][:TOP_K_CONTEXTS]
        key = json.dumps([sample.user_input, sample.response, sample.reference, ctxs],
                         sort_keys=True)
        return hashlib.md5(key.encode()).hexdigest()

    fp_groups: Dict[str, List[dict]] = defaultdict(list)
    for s in remaining:
        fp_groups[_fingerprint(s)].append(s)

    # Pick one representative per group; track duplicates for score propagation
    unique_samples: List[dict] = []
    duplicates_map: Dict[str, List[dict]] = {}  # rep session_id → list of duplicate dicts
    total_dupes = 0
    for fp, group in fp_groups.items():
        rep = group[0]
        unique_samples.append(rep)
        if len(group) > 1:
            duplicates_map[rep["session_id"]] = group[1:]
            total_dupes += len(group) - 1

    print(f"Deduplication: {len(remaining)} samples → {len(unique_samples)} unique "
          f"({total_dupes} duplicates will copy scores)")

    # Process unique samples in batches
    for batch_start in range(0, len(unique_samples), batch_size):
        batch = unique_samples[batch_start : batch_start + batch_size]
        batch_num = batch_start // batch_size + 1
        total_batches = (len(unique_samples) + batch_size - 1) // batch_size

        print(f"\nBatch {batch_num}/{total_batches} ({len(batch)} unique samples)")
        t0 = time.time()

        # Build EvaluationDataset for this batch
        dataset_samples = []
        for s in batch:
            sample = s["sample"]
            ctxs = [c[:max_context_chars] for c in sample.retrieved_contexts][:TOP_K_CONTEXTS]
            dataset_samples.append(SingleTurnSample(
                user_input=sample.user_input,
                response=sample.response,
                reference=sample.reference,
                retrieved_contexts=ctxs,
            ))

        eval_dataset = EvaluationDataset(samples=dataset_samples)

        try:
            results = evaluate(
                dataset=eval_dataset,
                metrics=metrics,
                run_config=run_config,
                raise_exceptions=False,
                show_progress=True,
            )

            result_df = results.to_pandas()

            for idx, row in result_df.iterrows():
                meta = batch[idx]
                # Extract metric scores once
                scores = {}
                for m in metrics:
                    metric_name = m.name
                    col_name = None
                    for col in result_df.columns:
                        if col == metric_name or col == metric_name.lower():
                            col_name = col
                            break
                        if col.startswith(metric_name) or col.startswith(metric_name.lower()):
                            col_name = col
                            break
                    scores[metric_name] = row.get(col_name, float("nan")) if col_name else float("nan")

                # Record for the representative
                record = {
                    "session_id": meta["session_id"],
                    "config_id": meta["config_id"],
                    "query_id": meta["query_id"],
                    "query_type": meta["query_type"],
                    **scores,
                }
                all_results.append(record)

                # Copy scores to duplicates
                for dup in duplicates_map.get(meta["session_id"], []):
                    all_results.append({
                        "session_id": dup["session_id"],
                        "config_id": dup["config_id"],
                        "query_id": dup["query_id"],
                        "query_type": dup["query_type"],
                        **scores,
                    })

            # Checkpoint
            df = pd.DataFrame(all_results)
            save_path = checkpoint_path or output_path
            df.to_csv(save_path, index=False)

            elapsed = time.time() - t0
            print(f"  Batch {batch_num} done in {elapsed:.1f}s — saved {len(all_results)} total")

        except Exception as e:
            print(f"  Batch {batch_num} failed: {e}")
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
    parser = argparse.ArgumentParser(description="RAGAS evaluation of HotpotQA batch results")

    parser.add_argument("--sessions", type=Path,
                        default=DATA_DIR / "sessions.json")
    parser.add_argument("--text", type=Path,
                        default=DATA_DIR / "text.json")
    parser.add_argument("--retrieval", type=Path,
                        default=DATA_DIR / "retrieval.json")
    parser.add_argument("--queries", type=Path,
                        default=QUERIES_FILE)
    parser.add_argument("--output", type=Path,
                        default=OUTPUT_DIR / "ragas_evaluation.csv")

    parser.add_argument("--milvus-uri", type=str,
                        default=os.getenv("NODE_MILVUS", "http://localhost:19530"))
    parser.add_argument("--milvus-db", type=str, default="hotpot_1000")
    parser.add_argument("--milvus-collection", type=str, default="documents")
    parser.add_argument("--llm-url", type=str,
                        default=os.getenv("NODE_VLLM", "http://localhost:8000") + "/v1")
    parser.add_argument("--model", type=str,
                        default=os.getenv("MODEL", "Qwen/Qwen2.5-14B-Instruct"))

    parser.add_argument("--num-workers", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=500)
    parser.add_argument("--limit", type=int, default=0,
                        help="Limit number of sessions to evaluate (0 = all)")
    parser.add_argument("--max-context-chars", type=int, default=4000)

    args = parser.parse_args()

    milvus_uri = ensure_milvus_port(args.milvus_uri)

    print("=== RAGAS Evaluation (HotpotQA) ===")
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
    print("\nBuilding RAGAS samples (fetching contexts from Milvus)...")
    session_ids = list(sessions.keys())
    if args.limit > 0:
        session_ids = session_ids[:args.limit]

    samples = build_samples(
        sessions, texts, retrievals, queries,
        args.milvus_collection, session_ids,
    )

    # Run evaluation
    print("\nRunning RAGAS evaluation...")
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
