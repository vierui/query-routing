#!/usr/bin/env python3
"""
Bulk loader for HotpotQA documents into Milvus.

Uses direct service calls (no HTTP overhead) with async concurrency
and batched Milvus inserts for high throughput.
"""
import asyncio
import json
import os
import sys
import time
import re
import hashlib
from pathlib import Path
from typing import Dict, Any, List
from tqdm import tqdm

# Add project root to path so we can import app modules
PROJECT_ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(PROJECT_ROOT))

from app.services.llamaindex.index import LlamaIndexService
from app.services.milvus.index import MilvusService
from app.modules.embedding.service import split_oversized_content, MAX_CONTENT_LENGTH

INPUT_FILE = Path(__file__).parent.parent / "hotpot_dev_distractor_v1.json"
DOCUMENTS_FILE = Path(__file__).parent.parent / "documents_hotpot.json"
CHECKPOINT_FILE = Path(__file__).parent / "load_checkpoint.json"

USER_ID = "hotpot"
IS_PUBLIC = True

# Performance tuning
EMBED_CONCURRENCY = 10       # Concurrent embedding API calls
MILVUS_BATCH_SIZE = 50       # Entries per Milvus insert
FLUSH_EVERY = 500            # Flush Milvus every N documents
CHECKPOINT_EVERY = 50        # Save checkpoint every N documents


def sanitize_document_id(title: str, max_bytes: int = 40) -> str:
    doc_id = re.sub(r"[^\w\-]", "_", title)
    doc_id = re.sub(r"_+", "_", doc_id)
    doc_id = doc_id.strip("_")
    # Milvus VARCHAR max_length is measured in bytes, not characters
    if len(doc_id.encode("utf-8")) <= max_bytes:
        return doc_id
    # Truncate and append short hash for uniqueness (hash is always ASCII = 8 bytes)
    hash_suffix = hashlib.md5(doc_id.encode()).hexdigest()[:8]
    # Truncate by characters until prefix + "_" + hash fits in max_bytes
    prefix = doc_id
    while len((prefix + "_" + hash_suffix).encode("utf-8")) > max_bytes:
        prefix = prefix[:-1]
    return prefix + "_" + hash_suffix


def extract_all_paragraphs(input_file: Path) -> Dict[str, Dict[str, Any]]:
    print(f"Loading dataset from {input_file}")
    with open(input_file, "r") as f:
        data = json.load(f)
    print(f"  Loaded {len(data)} questions")
    documents = {}
    total_paragraphs = 0
    for question in tqdm(data, desc="  Extracting paragraphs"):
        context = question.get("context", [])
        for title, sentences in context:
            total_paragraphs += 1
            doc_id = sanitize_document_id(title)
            if doc_id in documents:
                continue
            content = " ".join(sentences)
            if content.strip():
                documents[doc_id] = {
                    "document_id": doc_id,
                    "document_name": title,
                    "content": content
                }
    print(f"  Total paragraphs seen: {total_paragraphs}")
    print(f"  Unique documents: {len(documents)}")
    return documents


def load_checkpoint() -> Dict[str, Any]:
    if not CHECKPOINT_FILE.exists():
        return {"processed_ids": set(), "success": 0, "failed": 0}
    print(f"\nLoading checkpoint from {CHECKPOINT_FILE}")
    with open(CHECKPOINT_FILE, "r") as f:
        checkpoint = json.load(f)
    checkpoint["processed_ids"] = set(checkpoint.get("processed_ids", []))
    print(f"  Previously processed: {len(checkpoint['processed_ids'])} documents")
    return checkpoint


def save_checkpoint(checkpoint: Dict[str, Any]):
    checkpoint_copy = checkpoint.copy()
    checkpoint_copy["processed_ids"] = list(checkpoint["processed_ids"])
    with open(CHECKPOINT_FILE, "w") as f:
        json.dump(checkpoint_copy, f, indent=2)


async def embed_single_doc(
    llamaindex_service: LlamaIndexService,
    doc_info: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Chunk and embed a single document, returning Milvus-ready entries."""
    doc_id = doc_info["document_id"]
    doc_name = doc_info["document_name"]
    content = doc_info["content"]

    # Chunk text
    chunks = llamaindex_service.chunk_text(content)
    if not chunks:
        return []

    # Generate embeddings for each chunk
    chunks_with_embeddings = []
    for chunk in chunks:
        embeddings = await llamaindex_service.generate_embeddings(chunk)
        chunks_with_embeddings.append({"content": chunk, **embeddings})

    # Prepare entries, handling oversized content
    entries = []
    for chunk_data in chunks_with_embeddings:
        chunk_content = chunk_data["content"]
        content_bytes = len(chunk_content.encode("utf-8"))

        if content_bytes > MAX_CONTENT_LENGTH:
            sub_chunks = split_oversized_content(chunk_content, MAX_CONTENT_LENGTH)
            for sub_chunk in sub_chunks:
                sub_embeddings = await llamaindex_service.generate_embeddings(sub_chunk)
                entries.append({
                    "user_id": USER_ID,
                    "content": sub_chunk,
                    "dense_vector": sub_embeddings["dense_embeddings"],
                    "sparse_vector": sub_embeddings["sparse_embeddings"],
                    "document_id": doc_id,
                    "document_name": doc_name,
                    "is_public": IS_PUBLIC,
                })
        else:
            entries.append({
                "user_id": USER_ID,
                "content": chunk_content,
                "dense_vector": chunk_data["dense_embeddings"],
                "sparse_vector": chunk_data["sparse_embeddings"],
                "document_id": doc_id,
                "document_name": doc_name,
                "is_public": IS_PUBLIC,
            })

    return entries


async def process_batch(
    llamaindex_service: LlamaIndexService,
    docs: List[Dict[str, Any]],
    semaphore: asyncio.Semaphore,
) -> Dict[str, List[Dict[str, Any]]]:
    """Process a batch of documents concurrently, returning {doc_id: entries}."""

    async def _embed_with_semaphore(doc_info):
        async with semaphore:
            try:
                entries = await embed_single_doc(llamaindex_service, doc_info)
                return doc_info["document_id"], entries, None
            except Exception as e:
                return doc_info["document_id"], [], str(e)

    tasks = [_embed_with_semaphore(doc) for doc in docs]
    results = await asyncio.gather(*tasks)

    output = {}
    for doc_id, entries, error in results:
        if error:
            print(f"\n  Error embedding {doc_id}: {error}")
            output[doc_id] = []
        else:
            output[doc_id] = entries
    return output


async def upload_documents(documents: Dict[str, Dict[str, Any]]):
    print(f"\nUploading {len(documents)} documents to Milvus (direct mode)")

    # Initialize services
    llamaindex_service = LlamaIndexService()
    milvus_service = MilvusService()
    milvus_service.connect()

    checkpoint = load_checkpoint()
    processed_ids = checkpoint["processed_ids"]
    stats = {"success": checkpoint.get("success", 0), "failed": checkpoint.get("failed", 0)}

    remaining = {k: v for k, v in documents.items() if k not in processed_ids}
    print(f"  Remaining to process: {len(remaining)}")

    if not remaining:
        print("\n  All documents already processed!")
        return

    semaphore = asyncio.Semaphore(EMBED_CONCURRENCY)
    doc_list = list(remaining.values())

    # Accumulate entries for batch insert
    pending_entries: List[Dict[str, Any]] = []
    docs_since_flush = 0
    docs_since_checkpoint = 0
    docs_processed_this_run = 0
    start_time = time.time()

    progress_bar = tqdm(total=len(doc_list), desc="  Uploading")

    # Process documents in groups for concurrency
    group_size = EMBED_CONCURRENCY * 2  # Process 2x concurrency at a time
    for i in range(0, len(doc_list), group_size):
        group = doc_list[i:i + group_size]

        # Embed all docs in this group concurrently
        results = await process_batch(llamaindex_service, group, semaphore)

        for doc_id, entries in results.items():
            if entries:
                stats["success"] += 1
                processed_ids.add(doc_id)
                pending_entries.extend(entries)
            else:
                stats["failed"] += 1

            progress_bar.update(1)
            docs_since_flush += 1
            docs_since_checkpoint += 1
            docs_processed_this_run += 1

        # Batch insert to Milvus when we have enough entries
        if len(pending_entries) >= MILVUS_BATCH_SIZE:
            try:
                milvus_service.batch_create_entries(entries=pending_entries, flush=False)
            except Exception as e:
                print(f"\n  Batch insert error: {e}")
                print(f"  Skipping batch of {len(pending_entries)} entries")
            pending_entries = []

        # Periodic flush
        if docs_since_flush >= FLUSH_EVERY:
            from pymilvus import Collection
            coll = Collection(milvus_service.config.COLLECTION_NAME)
            coll.flush()
            docs_since_flush = 0

        # Periodic checkpoint
        if docs_since_checkpoint >= CHECKPOINT_EVERY:
            checkpoint["processed_ids"] = processed_ids
            checkpoint.update(stats)
            save_checkpoint(checkpoint)
            docs_since_checkpoint = 0

            # Print progress stats
            elapsed = time.time() - start_time
            if docs_processed_this_run > 0:
                rate = docs_processed_this_run / elapsed
                remaining_count = len(doc_list) - (i + len(group))
                eta_seconds = remaining_count / rate
                eta_h = int(eta_seconds // 3600)
                eta_m = int((eta_seconds % 3600) // 60)
                progress_bar.set_postfix({"rate": f"{rate:.1f} docs/s", "ETA": f"{eta_h}h{eta_m}m"})

    # Insert remaining entries
    if pending_entries:
        try:
            milvus_service.batch_create_entries(entries=pending_entries, flush=False)
        except Exception as e:
            print(f"\n  Final batch insert error: {e}")

    # Final flush
    from pymilvus import Collection
    coll = Collection(milvus_service.config.COLLECTION_NAME)
    coll.flush()

    progress_bar.close()

    # Final checkpoint
    checkpoint["processed_ids"] = processed_ids
    checkpoint.update(stats)
    save_checkpoint(checkpoint)


def save_document_mapping(documents: Dict[str, Dict[str, Any]], output_file: Path):
    print(f"\nSaving document mapping to {output_file}")
    mapping = {doc_id: info["document_name"] for doc_id, info in documents.items()}
    with open(output_file, "w") as f:
        json.dump(mapping, f, indent=2, ensure_ascii=False)
    print(f"  Saved {len(mapping)} document mappings")


def main():
    print("=" * 60)
    print("HotpotQA Document Loader (Bulk Mode)")
    print("=" * 60)
    print(f"  Concurrency: {EMBED_CONCURRENCY}")
    print(f"  Milvus batch size: {MILVUS_BATCH_SIZE}")
    print(f"  Flush every: {FLUSH_EVERY} docs")

    if not INPUT_FILE.exists():
        print(f"\nInput file not found: {INPUT_FILE}")
        return 1

    documents = extract_all_paragraphs(INPUT_FILE)
    save_document_mapping(documents, DOCUMENTS_FILE)

    start = time.time()
    asyncio.run(upload_documents(documents))
    elapsed = time.time() - start

    checkpoint = load_checkpoint()
    print("\n" + "=" * 60)
    print("Loading Complete!")
    print("=" * 60)
    print(f"  Total unique documents: {len(documents)}")
    print(f"  Successfully loaded: {checkpoint.get('success', 0)}")
    print(f"  Failed: {checkpoint.get('failed', 0)}")
    print(f"  Time elapsed: {elapsed/3600:.1f} hours ({elapsed:.0f} seconds)")
    return 0


if __name__ == "__main__":
    exit(main())
