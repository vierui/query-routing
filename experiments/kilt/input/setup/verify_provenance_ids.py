#!/usr/bin/env python3
"""
Verify that all provenance IDs from KILT queries exist in facebook/kilt_wikipedia.
Run this before load_kilt_docs.py to confirm no IDs are missing.
"""

import json
from pathlib import Path
from datasets import load_dataset
from tqdm import tqdm

QUERIES_FILE = Path(__file__).parent.parent / "queries_kilt.json"


def main():
    # Load provenance IDs
    with open(QUERIES_FILE, "r") as f:
        queries = json.load(f)

    target_ids = set()
    for q in queries:
        target_ids.update(q.get("provenance", []))

    print(f"Provenance IDs to verify: {len(target_ids)}")

    # Stream facebook/kilt_wikipedia and check
    print("Loading facebook/kilt_wikipedia (split=full)...")
    dataset = load_dataset("facebook/kilt_wikipedia", split="full")
    print(f"Dataset size: {len(dataset)} documents")

    found_ids = set()
    for doc in tqdm(dataset, desc="Scanning"):
        wiki_id = str(doc.get("wikipedia_id", ""))
        if wiki_id in target_ids:
            found_ids.add(wiki_id)
        if found_ids == target_ids:
            break

    missing = target_ids - found_ids
    print(f"\nResults:")
    print(f"  Found: {len(found_ids)} / {len(target_ids)}")
    print(f"  Missing: {len(missing)}")

    if missing:
        print(f"\nMissing IDs: {sorted(missing)}")
        return 1

    print("\nAll provenance IDs found in facebook/kilt_wikipedia!")
    return 0


if __name__ == "__main__":
    exit(main())
