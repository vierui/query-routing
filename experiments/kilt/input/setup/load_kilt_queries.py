#!/usr/bin/env python3
"""
KILT Query Loader

Loads KILT benchmark queries from HuggingFace and converts them to batch.py format.
Samples queries from multiple tasks (nq, triviaqa, hotpotqa) for comprehensive evaluation.
"""

import json
import random
from pathlib import Path
from typing import List, Dict, Any

from datasets import load_dataset
from tqdm import tqdm

# Configuration
TASKS = ["nq", "hotpotqa", "fever"]  # Using fever instead of triviaqa (empty inputs)
SAMPLES_PER_TASK = 250
OUTPUT_FILE = Path(__file__).parent / "queries_kilt.json"
RANDOM_SEED = 42


def extract_provenance_ids(output_list: List[Dict]) -> List[str]:
    """
    Extract unique Wikipedia IDs from provenance.

    Args:
        output_list: List of output dictionaries from KILT

    Returns:
        List of unique wikipedia_id strings
    """
    ids = set()
    for output in output_list:
        provenance = output.get("provenance", [])
        for prov in provenance:
            wiki_id = prov.get("wikipedia_id")
            if wiki_id:
                ids.add(str(wiki_id))
    return list(ids)


def extract_answer(output_list: List[Dict]) -> str:
    """
    Extract the first answer from KILT output.

    Args:
        output_list: List of output dictionaries from KILT

    Returns:
        Answer string (empty if not found)
    """
    if not output_list:
        return ""

    first_output = output_list[0]
    answer = first_output.get("answer", "")

    # Handle both string and list formats
    if isinstance(answer, list) and answer:
        return str(answer[0]) if answer[0] else ""

    # Handle empty string
    if answer == "":
        return ""

    return str(answer) if answer else ""


def sample_queries_from_task(task_name: str, num_samples: int) -> List[Dict[str, Any]]:
    """
    Load and sample queries from a KILT task.

    Args:
        task_name: KILT task name (nq, triviaqa_support_only, hotpotqa)
        num_samples: Number of queries to sample

    Returns:
        List of query dictionaries in batch.py format
    """
    print(f"\nLoading KILT task: {task_name}")

    try:
        # Load dataset (use validation split for evaluation)
        dataset = load_dataset("facebook/kilt_tasks", name=task_name, split="validation")
        total_queries = len(dataset)
        print(f"  Total queries in validation split: {total_queries}")

        # Sample random indices
        num_to_sample = min(num_samples, total_queries)
        random.seed(RANDOM_SEED)
        sampled_indices = random.sample(range(total_queries), num_to_sample)

        queries = []
        for idx in tqdm(sampled_indices, desc=f"  Sampling {task_name}"):
            sample = dataset[idx]

            # Extract fields
            original_id = sample.get("id", f"{idx}")
            query_text = sample.get("input", "")
            output_list = sample.get("output", [])

            # Skip queries without input
            if not query_text:
                continue

            # Skip if no output at all
            if not output_list:
                continue

            answer = extract_answer(output_list)
            provenance = extract_provenance_ids(output_list)

            # For debugging: if both empty, skip but don't count as error
            # Some tasks might have answers without provenance or vice versa
            # We'll be lenient and accept queries with at least one
            if not answer and not provenance:
                continue

            # Create query in batch.py format
            query = {
                "query_id": f"{task_name}_{original_id}",
                "type": task_name,
                "question": query_text,
                "expected_answer": answer,
                "provenance": provenance
            }
            queries.append(query)

        print(f"  ✓ Sampled {len(queries)} valid queries")
        return queries

    except Exception as e:
        print(f"  ✗ Error loading {task_name}: {e}")
        return []


def load_all_kilt_queries() -> List[Dict[str, Any]]:
    """
    Load and combine queries from all KILT tasks.

    Returns:
        Combined list of queries from all tasks
    """
    all_queries = []

    for task in TASKS:
        queries = sample_queries_from_task(task, SAMPLES_PER_TASK)
        all_queries.extend(queries)

    return all_queries


def save_queries(queries: List[Dict[str, Any]], output_file: Path):
    """
    Save queries to JSON file.

    Args:
        queries: List of query dictionaries
        output_file: Path to output JSON file
    """
    print(f"\nSaving {len(queries)} queries to {output_file}")

    # Ensure directory exists
    output_file.parent.mkdir(parents=True, exist_ok=True)

    # Save as JSON
    with open(output_file, 'w') as f:
        json.dump(queries, f, indent=2, ensure_ascii=False)

    print(f"✓ Saved successfully")

    # Print statistics
    print("\nDataset Statistics:")
    print(f"  Total queries: {len(queries)}")

    task_counts = {}
    for query in queries:
        task = query["type"]
        task_counts[task] = task_counts.get(task, 0) + 1

    for task, count in sorted(task_counts.items()):
        print(f"  {task}: {count} queries")

    # Print sample
    if queries:
        print("\nSample query:")
        sample = queries[0]
        print(f"  ID: {sample['query_id']}")
        print(f"  Type: {sample['type']}")
        print(f"  Question: {sample['question'][:80]}...")
        print(f"  Answer: {sample['expected_answer'][:50]}...")
        print(f"  Provenance: {len(sample['provenance'])} documents")


def main():
    """Main execution."""
    print("="*60)
    print("KILT Query Loader")
    print("="*60)
    print(f"\nConfiguration:")
    print(f"  Tasks: {', '.join(TASKS)}")
    print(f"  Samples per task: {SAMPLES_PER_TASK}")
    print(f"  Output file: {OUTPUT_FILE}")
    print(f"  Random seed: {RANDOM_SEED}")

    # Load queries
    queries = load_all_kilt_queries()

    if not queries:
        print("\n✗ No queries loaded. Exiting.")
        return 1

    # Save queries
    save_queries(queries, OUTPUT_FILE)

    print("\n✓ KILT query loading complete!")
    return 0


if __name__ == "__main__":
    exit(main())
