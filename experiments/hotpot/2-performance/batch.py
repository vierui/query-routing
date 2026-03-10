#!/usr/bin/env python3
"""
HotpotQA Batch Query Processor

Sends queries from HotpotQA benchmark through the RAG system with 8 configurations.
Adapted from KILT batch.py with minimal changes for HotpotQA.
"""

import requests
import time
import json
import sys
import os
import random
from datetime import datetime
from pathlib import Path
from tqdm import tqdm


# Configuration matrix: 8 RAG configurations (C0-C7)
# Systematic exploration of hyde × reranking × search_type
CONFIGS = {
    "C0": {"hyde": False, "reranking": False, "search_type": "dense"},    # baseline
    "C1": {"hyde": True, "reranking": False, "search_type": "dense"},     # HyDE only
    "C2": {"hyde": False, "reranking": True, "search_type": "dense"},     # rerank only
    "C3": {"hyde": False, "reranking": False, "search_type": "hybrid"},   # hybrid only
    "C4": {"hyde": True, "reranking": True, "search_type": "dense"},      # HyDE + rerank
    "C5": {"hyde": True, "reranking": False, "search_type": "hybrid"},    # HyDE + hybrid
    "C6": {"hyde": False, "reranking": True, "search_type": "hybrid"},    # rerank + hybrid
    "C7": {"hyde": True, "reranking": True, "search_type": "hybrid"},     # all enabled
}

RUNS_PER_QUERY_CONFIG = 1


def send_query(
    base_url: str,
    query: str,
    private_document_ids: list = None,
    public_document_ids: list = None,
    hyde: bool = True,
    search_type: str = "hybrid",
    reranking: bool = True,
    experiment_id: str = None,
    query_id: str = None,
    query_type: str = None,
    run_number: int = None,
    config_id: str = None,
):
    """Send a single query and display all metrics"""

    # Step 1: Send chat request
    chat_url = f"{base_url}/llm/chat"
    payload = {
        "query": query,
        "private_document_ids": private_document_ids,
        "public_document_ids": public_document_ids,
        "hyde": hyde,
        "search_type": search_type,
        "reranking": reranking,
    }

    # Add experiment tracking fields if provided (simplified)
    payload.update({k: v for k, v in {
        "experiment_id": experiment_id,
        "query_id": query_id,
        "query_type": query_type,
        "run_number": run_number,
        "config_id": config_id
    }.items() if v is not None})

    try:
        response = requests.post(chat_url, json=payload, timeout=10)
        response.raise_for_status()
        data = response.json()

        if not data.get("success"):
            return False

        task_id = data["data"].get("task_id")

    except requests.exceptions.RequestException as e:
        return False

    # Step 2: Poll for result
    status_url = f"{base_url}/llm/chat/status/{task_id}"

    max_attempts = 120
    poll_interval = 1.0

    for attempt in range(max_attempts):
        try:
            response = requests.get(status_url, timeout=10)
            response.raise_for_status()
            data = response.json()

            if not data.get("success"):
                return False

            status_data = data["data"]
            status = status_data.get("status")

            if status == "completed":
                result = status_data.get("result")
                # Display minimal output
                display_result_minimal(result, query_id, config_id)
                return True

            elif status == "error":
                print(f"  X {query_id} | {config_id} | Task error")
                return False

            elif status in ["pending", "processing"]:
                time.sleep(poll_interval)
            else:
                return False

        except requests.exceptions.RequestException as e:
            return False

    print(f"  X {query_id} | {config_id} | Timeout")
    return False


def display_result_minimal(result: dict, query_id: str, config_id: str):
    """Display minimal result summary (3-5 lines)."""
    if not result:
        print(f"  X {query_id} | {config_id} | No result")
        return

    metadata = result.get("metadata", {})
    total_time = metadata.get("total_time_ms", 0) / 1000
    num_sources = len(result.get("sources", []))
    num_web = len(result.get("web_sources", []))

    # Success line with key metrics
    sources_info = f"{num_sources} sources"
    if num_web > 0:
        sources_info += f" + {num_web} web"

    print(f"  + {query_id} | {config_id} | {total_time:.2f}s | {sources_info}")


def load_queries(queries_file: str = "queries.json") -> list:
    """Load queries from JSON file."""
    with open(queries_file, 'r') as f:
        queries = json.load(f)
    return queries


def log_error(query_id: str, config_id: str, run_number: int, error: str, log_file: str = "output/errors.log"):
    """Log failed query execution."""
    timestamp = datetime.now().isoformat()
    error_entry = {
        "timestamp": timestamp,
        "query_id": query_id,
        "config_id": config_id,
        "run_number": run_number,
        "error": str(error)
    }

    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    with open(log_file, 'a') as f:
        f.write(json.dumps(error_entry) + '\n')


# Checkpoint functions for resume capability
CHECKPOINT_FILE = Path("checkpoint.json")


def load_checkpoint() -> dict:
    """Load existing checkpoint or create new one."""
    if CHECKPOINT_FILE.exists():
        with open(CHECKPOINT_FILE, 'r') as f:
            return json.load(f)
    return {
        "experiment_id": None,
        "start_time": None,
        "last_update": None,
        "total_executions": 0,
        "completed_count": 0,
        "failed_count": 0,
        "completed_executions": []
    }


def save_checkpoint(checkpoint: dict):
    """Save checkpoint atomically (write to temp, then rename)."""
    checkpoint["last_update"] = datetime.now().isoformat()
    temp_file = CHECKPOINT_FILE.with_suffix('.tmp')
    with open(temp_file, 'w') as f:
        json.dump(checkpoint, f, indent=2)
    temp_file.rename(CHECKPOINT_FILE)


def is_execution_completed(checkpoint: dict, query_id: str, config_id: str, run_number: int) -> bool:
    """Check if specific execution already completed successfully."""
    return any(
        e["query_id"] == query_id and
        e["config_id"] == config_id and
        e["run_number"] == run_number and
        e["success"]
        for e in checkpoint["completed_executions"]
    )


def mark_execution_completed(checkpoint: dict, query_id: str, config_id: str,
                             run_number: int, success: bool):
    """Mark execution as completed in checkpoint."""
    checkpoint["completed_executions"].append({
        "query_id": query_id,
        "config_id": config_id,
        "run_number": run_number,
        "timestamp": datetime.now().isoformat(),
        "success": success
    })
    if success:
        checkpoint["completed_count"] += 1
    else:
        checkpoint["failed_count"] += 1

    # Save checkpoint every 10 completions (balance safety vs I/O)
    if len(checkpoint["completed_executions"]) % 10 == 0:
        save_checkpoint(checkpoint)


def main():
    """Execute batch query processing with checkpoint resume."""
    # Configuration
    base_url = "http://localhost:5001"
    script_dir = os.path.dirname(os.path.abspath(__file__))
    queries_file = os.path.join(script_dir, "input", "queries_hotpot.json")
    experiment_id = "hotpot_experiment_001"

    # Load queries
    print(f"Loading queries from {queries_file}...")
    queries = load_queries(queries_file)
    print(f"Loaded {len(queries)} queries (HotpotQA benchmark)")

    # Create all query-config combinations
    query_config_pairs = []
    for query in queries:
        for config_id, config in CONFIGS.items():
            query_config_pairs.append({
                "query_id": query["query_id"],
                "query_type": query["type"],
                "query_text": query["question"],
                "context_doc_ids": query.get("context_doc_ids", []),  # 10 paragraphs for filtering
                "provenance": query.get("provenance", []),  # Gold doc IDs for evaluation
                "config_id": config_id,
                "config": config
            })

    # Calculate total executions
    total_executions = len(query_config_pairs) * RUNS_PER_QUERY_CONFIG

    # Load or create checkpoint
    checkpoint = load_checkpoint()

    # Check if resuming existing experiment
    if checkpoint["experiment_id"] == experiment_id and checkpoint["completed_count"] > 0:
        print(f"\n{'='*60}")
        print(f"CHECKPOINT FOUND")
        print(f"{'='*60}")
        print(f"Experiment ID: {experiment_id}")
        print(f"Previously completed: {checkpoint['completed_count']} queries")
        print(f"Previously failed: {checkpoint['failed_count']} queries")
        print(f"Last update: {checkpoint['last_update']}")
        resume = input("\nContinue from checkpoint? (y/n): ")
        if resume.lower() != 'y':
            print("Starting fresh experiment...")
            checkpoint = {
                "experiment_id": experiment_id,
                "start_time": datetime.now().isoformat(),
                "last_update": None,
                "total_executions": total_executions,
                "completed_count": 0,
                "failed_count": 0,
                "completed_executions": []
            }
        else:
            print("Resuming from checkpoint...\n")
    else:
        # New experiment
        checkpoint["experiment_id"] = experiment_id
        checkpoint["start_time"] = datetime.now().isoformat()
        checkpoint["total_executions"] = total_executions

    # Track statistics
    stats = {
        "total": total_executions,
        "completed": checkpoint["completed_count"],
        "failed": checkpoint["failed_count"],
        "start_time": datetime.now()
    }

    print(f"\nStarting batch processing:")
    print(f"  Queries: {len(queries)}")
    print(f"  Configs: {len(CONFIGS)}")
    print(f"  Query-config combinations: {len(query_config_pairs)}")
    print(f"  Runs (full passes): {RUNS_PER_QUERY_CONFIG}")
    print(f"  Total executions: {total_executions}")
    if checkpoint["completed_count"] > 0:
        remaining = total_executions - checkpoint["completed_count"] - checkpoint["failed_count"]
        print(f"  Remaining to process: {remaining}")
    print()

    # Execute with progress bar
    with tqdm(
        total=total_executions,
        desc="Processing queries",
        unit="query",
        bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]'
    ) as pbar:
        # Execute RUNS_PER_QUERY_CONFIG complete passes through all combinations
        for run in range(1, RUNS_PER_QUERY_CONFIG + 1):
            # CRITICAL: Use deterministic shuffle for reproducibility (needed for checkpoint resume)
            random.seed(run)  # Same seed = same order for each run
            random.shuffle(query_config_pairs)
            pbar.write(f"\nStarting RUN {run}/{RUNS_PER_QUERY_CONFIG} (randomized order, seed={run})")

            # Execute all query-config combinations in random order
            for pair in query_config_pairs:
                # Skip if already completed (checkpoint resume)
                if is_execution_completed(checkpoint, pair["query_id"], pair["config_id"], run):
                    pbar.update(1)
                    continue

                # Update progress bar description
                pbar.set_description(f"Run {run} | {pair['config_id']} | {pair['query_id'][:20]}")

                try:
                    # Send query with metadata
                    # Use context_doc_ids to filter to only the 10 paragraphs (2 gold + 8 distractors)
                    # This matches the HotpotQA distractor evaluation setting
                    success = send_query(
                        base_url=base_url,
                        query=pair["query_text"],
                        private_document_ids=None,
                        public_document_ids=pair["context_doc_ids"],  # Filter to 10 context paragraphs
                        hyde=pair["config"]["hyde"],
                        search_type=pair["config"]["search_type"],
                        reranking=pair["config"]["reranking"],
                        experiment_id=experiment_id,
                        query_id=pair["query_id"],
                        query_type=pair["query_type"],
                        run_number=run,
                        config_id=pair["config_id"]
                    )

                    if success:
                        stats["completed"] += 1
                    else:
                        stats["failed"] += 1

                    # Mark execution in checkpoint
                    mark_execution_completed(checkpoint, pair["query_id"],
                                            pair["config_id"], run, success)

                except Exception as e:
                    pbar.write(f"  X ERROR: {str(e)}")
                    log_error(pair["query_id"], pair["config_id"], run, str(e))
                    stats["failed"] += 1

                    # Mark as failed in checkpoint
                    mark_execution_completed(checkpoint, pair["query_id"],
                                            pair["config_id"], run, False)

                # Update progress bar
                pbar.update(1)
                pbar.set_postfix(success=stats["completed"], failed=stats["failed"])

        # Save final checkpoint
        save_checkpoint(checkpoint)

    # Print final statistics
    end_time = datetime.now()
    duration = end_time - stats["start_time"]

    print(f"\n{'='*60}")
    print("BATCH PROCESSING COMPLETE")
    print(f"{'='*60}")
    print(f"Total executions: {stats['total']}")
    print(f"Completed: {stats['completed']}")
    print(f"Failed: {stats['failed']}")
    print(f"Duration: {duration}")
    if stats['completed'] > 0:
        print(f"Average time per query: {duration / stats['completed']:.2f}s")
    print(f"\nResults saved to: output/sessions.json")
    print(f"Errors logged to: output/errors.log")
    print(f"Checkpoint saved to: {CHECKPOINT_FILE}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
