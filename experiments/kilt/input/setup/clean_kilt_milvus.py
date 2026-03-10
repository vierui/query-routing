#!/usr/bin/env python3
"""
Delete all KILT documents from Milvus by their document_id (wikipedia_id).
Uses the wikipedia_ids.json mapping and the /vdb/delete endpoint.
Run this before re-ingesting documents with load_kilt_docs.py.
"""

import json
import os
from pathlib import Path
import requests
from tqdm import tqdm

WIKIPEDIA_IDS_FILE = Path(__file__).parent / "wikipedia_ids.json"
CHECKPOINT_FILE = Path(__file__).parent / "load_checkpoint.json"
API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:5001")


def main():
    if not WIKIPEDIA_IDS_FILE.exists():
        print(f"No wikipedia_ids.json found at {WIKIPEDIA_IDS_FILE}")
        return 1

    with open(WIKIPEDIA_IDS_FILE, "r") as f:
        id_mapping = json.load(f)

    doc_ids = list(id_mapping.keys())
    print(f"Found {len(doc_ids)} KILT documents to delete from Milvus")
    print(f"API target: {API_BASE_URL}")
    print(f"NOTE: Deletes only KILT wikipedia_id entries, not the entire 'rui' database.")
    print(f"Sample IDs to delete: {doc_ids[:5]}...")

    confirm = input("Proceed with deletion? [y/N]: ").strip().lower()
    if confirm != "y":
        print("Aborted.")
        return 0

    # Delete via API (DELETE /vdb/delete/many for batch)
    try:
        response = requests.delete(
            f"{API_BASE_URL}/vdb/delete/many",
            json={"document_ids": doc_ids},
            timeout=300,
        )
        response.raise_for_status()
        result = response.json()
        print(f"Deletion result: {result}")
    except Exception as e:
        print(f"Bulk delete failed: {e}")
        print("Falling back to individual deletion...")
        success = 0
        for doc_id in tqdm(doc_ids, desc="Deleting"):
            try:
                r = requests.delete(
                    f"{API_BASE_URL}/vdb/delete",
                    json={"document_id": doc_id},
                    timeout=30,
                )
                r.raise_for_status()
                success += 1
            except Exception as ex:
                print(f"  Failed to delete {doc_id}: {ex}")
        print(f"Deleted {success}/{len(doc_ids)} documents")

    # Remove checkpoint to force re-ingestion
    if CHECKPOINT_FILE.exists():
        CHECKPOINT_FILE.unlink()
        print(f"Removed checkpoint: {CHECKPOINT_FILE}")

    print("Done. Now run load_kilt_docs.py to re-ingest.")
    return 0


if __name__ == "__main__":
    exit(main())
