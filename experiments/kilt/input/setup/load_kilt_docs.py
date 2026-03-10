#!/usr/bin/env python3
"""
KILT Wikipedia Document Loader

Loads Wikipedia documents from facebook/kilt_wikipedia into CITI KMS Milvus vector store.
Only loads documents referenced in KILT queries (provenance field).
Uses user_id="kilt" for batch evaluation.

Note: Previously used corag/kilt-corpus which splits documents into passages
(multiple rows per wikipedia_id). Switched to facebook/kilt_wikipedia which has
one row per wikipedia_id with the full document text.
"""

import json
import os
import time
from pathlib import Path
from typing import Set, Dict, Any
import requests
from datasets import load_dataset
from tqdm import tqdm

# Configuration
QUERIES_FILE = Path(__file__).parent.parent / "queries_kilt.json"
WIKIPEDIA_IDS_FILE = Path(__file__).parent / "wikipedia_ids.json"
CHECKPOINT_FILE = Path(__file__).parent / "load_checkpoint.json"

# API Configuration
API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:5001")
EMBED_ENDPOINT = f"{API_BASE_URL}/embed/"

# KILT Configuration
USER_ID = "kilt"  # Changed from "kilt_benchmark" to "kilt"
IS_PUBLIC = True

# Performance Configuration
BATCH_SIZE = 10  # Process this many docs before saving checkpoint
REQUEST_TIMEOUT = 120  # Seconds (increased from 30 to handle large documents)
REQUEST_DELAY = 0.1  # Seconds between API calls to avoid overwhelming server


def load_provenance_ids() -> Set[str]:
    """
    Load Wikipedia IDs from KILT queries.

    Returns:
        Set of wikipedia_id strings to load
    """
    print(f"\nLoading provenance IDs from {QUERIES_FILE}")

    if not QUERIES_FILE.exists():
        raise FileNotFoundError(
            f"Queries file not found: {QUERIES_FILE}\n"
            f"Run load_kilt_queries.py first!"
        )

    with open(QUERIES_FILE, 'r') as f:
        queries = json.load(f)

    # Extract all unique Wikipedia IDs from provenance
    ids = set()
    for query in queries:
        provenance = query.get("provenance", [])
        ids.update(provenance)

    print(f"  Found {len(ids)} unique Wikipedia IDs in provenance")
    return ids


def load_checkpoint() -> Dict[str, Any]:
    """
    Load checkpoint from previous run.

    Returns:
        Dict with processed_ids and statistics
    """
    if not CHECKPOINT_FILE.exists():
        return {"processed_ids": set(), "success": 0, "failed": 0, "skipped": 0}

    print(f"\nLoading checkpoint from {CHECKPOINT_FILE}")
    with open(CHECKPOINT_FILE, 'r') as f:
        checkpoint = json.load(f)

    # Convert processed_ids list back to set
    checkpoint["processed_ids"] = set(checkpoint.get("processed_ids", []))
    print(f"  Previously processed: {len(checkpoint['processed_ids'])} documents")
    return checkpoint


def save_checkpoint(checkpoint: Dict[str, Any]):
    """
    Save checkpoint for resume capability.

    Args:
        checkpoint: Dict with processed_ids and statistics
    """
    # Convert set to list for JSON serialization
    checkpoint_copy = checkpoint.copy()
    checkpoint_copy["processed_ids"] = list(checkpoint["processed_ids"])

    with open(CHECKPOINT_FILE, 'w') as f:
        json.dump(checkpoint_copy, f, indent=2)


def send_to_embedding_api(
    document_id: str,
    document_name: str,
    content: str
) -> bool:
    """
    Send document to embedding API for ingestion.

    Args:
        document_id: Wikipedia ID
        document_name: Wikipedia title
        content: Combined paragraph text

    Returns:
        True if successful, False otherwise
    """
    payload = {
        "content": content,
        "user_id": USER_ID,
        "document_id": document_id,
        "document_name": document_name,
        "is_public": IS_PUBLIC
    }

    try:
        response = requests.post(
            EMBED_ENDPOINT,
            json=payload,
            timeout=REQUEST_TIMEOUT
        )
        response.raise_for_status()

        data = response.json()
        if not data.get("success"):
            error_msg = data.get("message", "Unknown error")
            print(f"\n  API Error for {document_id}: {error_msg}")
            return False

        return True

    except requests.exceptions.Timeout:
        print(f"\n  Timeout for {document_id}")
        return False
    except requests.exceptions.RequestException as e:
        print(f"\n  Request failed for {document_id}: {e}")
        return False
    except Exception as e:
        print(f"\n  Unexpected error for {document_id}: {e}")
        return False


def process_wikipedia_document(doc: Dict, target_ids: Set[str]) -> tuple[str, str, str]:
    """
    Process a Wikipedia document from facebook/kilt_wikipedia.

    Args:
        doc: Document dictionary from facebook/kilt_wikipedia
        target_ids: Set of wikipedia_id strings to process

    Returns:
        Tuple of (wikipedia_id, title, content) or (None, None, None) if skip
    """
    wikipedia_id = str(doc.get("wikipedia_id", ""))

    # Skip if not in target IDs
    if wikipedia_id not in target_ids:
        return None, None, None

    # facebook/kilt_wikipedia: title in "wikipedia_title", text in "text.paragraph" (list of strings)
    title = doc.get("wikipedia_title", "Unknown")
    paragraphs = doc.get("text", {}).get("paragraph", [])
    content = "\n".join(p for p in paragraphs if p and p.strip())

    # Skip if no content
    if not content.strip():
        return None, None, None

    return wikipedia_id, title, content


def load_wikipedia_documents(target_ids: Set[str]) -> Dict[str, str]:
    """
    Load Wikipedia documents from KILT corpus and send to embedding API.

    Args:
        target_ids: Set of wikipedia_id strings to load

    Returns:
        Dict mapping wikipedia_id to document_name
    """
    print(f"\nLoading facebook/kilt_wikipedia dataset")
    print(f"  Target documents: {len(target_ids)}")

    # Load checkpoint
    checkpoint = load_checkpoint()
    processed_ids = checkpoint["processed_ids"]
    stats = {
        "success": checkpoint.get("success", 0),
        "failed": checkpoint.get("failed", 0),
        "skipped": checkpoint.get("skipped", 0)
    }

    # Calculate remaining IDs
    remaining_ids = target_ids - processed_ids
    print(f"  Remaining to process: {len(remaining_ids)}")

    if not remaining_ids:
        print("\n✓ All documents already processed!")
        return {}

    # Load full dataset (one row per wikipedia_id)
    print("  Loading dataset from HuggingFace...")
    dataset = load_dataset("facebook/kilt_wikipedia", split="full")
    print(f"  Dataset loaded: {len(dataset)} documents")

    # Create lookup for faster access
    print("  Building Wikipedia ID index...")
    wiki_docs = {}
    for doc in tqdm(dataset, desc="  Indexing"):
        wiki_id = str(doc.get("wikipedia_id", ""))
        if wiki_id in remaining_ids:
            wiki_docs[wiki_id] = doc

    print(f"  Found {len(wiki_docs)} / {len(remaining_ids)} target documents")

    # Track Wikipedia ID to name mapping
    id_to_name = {}

    # Process documents with progress bar
    progress_bar = tqdm(total=len(wiki_docs), desc="  Uploading to Milvus")

    batch_count = 0
    for wikipedia_id, doc in wiki_docs.items():
        # Skip if already processed
        if wikipedia_id in processed_ids:
            continue

        # Extract document info (facebook/kilt_wikipedia schema)
        title = doc.get("wikipedia_title", "Unknown")
        paragraphs = doc.get("text", {}).get("paragraph", [])
        content = "\n".join(p for p in paragraphs if p and p.strip())

        if not content.strip():
            stats["skipped"] += 1
            continue

        # Send to embedding API
        success = send_to_embedding_api(wikipedia_id, title, content)

        if success:
            stats["success"] += 1
            processed_ids.add(wikipedia_id)
            id_to_name[wikipedia_id] = title
            progress_bar.update(1)
        else:
            stats["failed"] += 1

        # Delay to avoid overwhelming server
        time.sleep(REQUEST_DELAY)

        # Save checkpoint periodically
        batch_count += 1
        if batch_count >= BATCH_SIZE:
            checkpoint["processed_ids"] = processed_ids
            checkpoint.update(stats)
            save_checkpoint(checkpoint)
            batch_count = 0

    progress_bar.close()

    # Final checkpoint save
    checkpoint["processed_ids"] = processed_ids
    checkpoint.update(stats)
    save_checkpoint(checkpoint)

    return id_to_name


def save_wikipedia_id_mapping(id_to_name: Dict[str, str]):
    """
    Save Wikipedia ID to name mapping.

    Args:
        id_to_name: Dict mapping wikipedia_id to document_name
    """
    print(f"\nSaving Wikipedia ID mapping to {WIKIPEDIA_IDS_FILE}")

    with open(WIKIPEDIA_IDS_FILE, 'w') as f:
        json.dump(id_to_name, f, indent=2, ensure_ascii=False)

    print(f"✓ Saved {len(id_to_name)} document mappings")


def main():
    """Main execution."""
    print("="*60)
    print("KILT Wikipedia Document Loader")
    print("="*60)
    print(f"\nConfiguration:")
    print(f"  Queries file: {QUERIES_FILE}")
    print(f"  API endpoint: {EMBED_ENDPOINT}")
    print(f"  User ID: {USER_ID}")
    print(f"  Public: {IS_PUBLIC}")
    print(f"  Batch size: {BATCH_SIZE}")
    print(f"  Request delay: {REQUEST_DELAY}s")

    # Load provenance IDs
    try:
        target_ids = load_provenance_ids()
    except FileNotFoundError as e:
        print(f"\n✗ Error: {e}")
        return 1

    # Load Wikipedia documents
    id_to_name = load_wikipedia_documents(target_ids)

    # Load existing mapping if any
    if WIKIPEDIA_IDS_FILE.exists():
        with open(WIKIPEDIA_IDS_FILE, 'r') as f:
            existing_mapping = json.load(f)
        id_to_name.update(existing_mapping)

    # Save mapping
    save_wikipedia_id_mapping(id_to_name)

    # Load final checkpoint for stats
    checkpoint = load_checkpoint()
    stats = {
        "success": checkpoint.get("success", 0),
        "failed": checkpoint.get("failed", 0),
        "skipped": checkpoint.get("skipped", 0)
    }

    # Print final statistics
    print("\n" + "="*60)
    print("Loading Complete!")
    print("="*60)
    print(f"  Target documents: {len(target_ids)}")
    print(f"  Successfully loaded: {stats['success']}")
    print(f"  Failed: {stats['failed']}")
    print(f"  Already in checkpoint: {len(checkpoint['processed_ids']) - stats['success']}")
    print(f"\nCheckpoint saved to: {CHECKPOINT_FILE}")
    print(f"Mapping saved to: {WIKIPEDIA_IDS_FILE}")

    if stats['failed'] > 0:
        print(f"\n⚠️  {stats['failed']} documents failed to load")
        print("   Run the script again to retry failed documents")

    print("\n✓ Wikipedia document loading complete!")
    return 0


if __name__ == "__main__":
    exit(main())