#!/usr/bin/env python3
"""
Precompute all query features offline (text + NLP + embeddings).

Reads:  kilt/queries_kilt.json
Writes: kilt/query_prefeatures.jsonl  (one JSON object per query, keyed by query_id)
        kilt/centroids.json           (mean embedding per query_type)

Usage:
    cd src/lkc-llm
    uv run python scripts/experiments/kilt/dataset/build_prefeatures.py

Requires:
    - BGE-M3 embedding service running (EMBEDDING_MODEL_URL env var, default http://localhost:1234/embed)
    - spaCy en_core_web_sm model installed
"""

import json
import os
import sys
import httpx
import numpy as np
from collections import defaultdict
from pathlib import Path
from dotenv import load_dotenv
from tqdm import tqdm

# Allow importing app modules
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from app.metrics.features import extract_all_query_features

load_dotenv()

# Resolve embedding URL: prefer EMBEDDING_MODEL_URL, else build from NODE_EMBEDDING
_node = os.getenv("NODE_EMBEDDING")
EMBEDDING_URL = os.getenv(
    "EMBEDDING_MODEL_URL",
    f"{_node.rstrip('/')}:1234/embed" if _node else "http://localhost:1234/embed",
)

BASE_DIR = Path(__file__).parent
QUERIES_FILE = BASE_DIR / "kilt" / "queries_kilt.json"
OUTPUT_FILE = BASE_DIR / "kilt" / "query_prefeatures.jsonl"
CENTROIDS_FILE = BASE_DIR / "kilt" / "centroids.json"


def get_dense_embedding(query: str) -> list:
    """Call BGE-M3 service for dense embedding."""
    resp = httpx.post(
        EMBEDDING_URL,
        json={
            "content": query,
            "return_dense": True,
            "return_sparse": False,
            "return_colbert_vecs": False,
        },
        timeout=120.0,
    )
    resp.raise_for_status()
    return resp.json()["dense_embeddings"]


def compute_centroids(queries: list, embeddings: dict) -> dict:
    """Compute mean embedding per query_type."""
    by_type = defaultdict(list)
    for q in queries:
        qid = q["query_id"]
        qtype = q["type"]
        if qid in embeddings:
            by_type[qtype].append(np.array(embeddings[qid]))

    centroids = {}
    for t, vecs in by_type.items():
        centroids[t] = np.mean(vecs, axis=0).tolist()
        print(f"  Centroid '{t}': {len(vecs)} queries, dim={len(centroids[t])}")

    return centroids


def main():
    # Load queries
    print(f"Loading queries from {QUERIES_FILE}...")
    queries = json.loads(QUERIES_FILE.read_text())
    print(f"Loaded {len(queries)} queries")
    print(f"Embedding URL: {EMBEDDING_URL}")

    # Phase 1: Get all embeddings
    print("\n--- Phase 1: Embedding all queries ---")
    embeddings = {}
    for q in tqdm(queries, desc="Embedding"):
        try:
            embeddings[q["query_id"]] = get_dense_embedding(q["question"])
        except Exception as e:
            print(f"  ERROR embedding {q['query_id']}: {e}")
            continue

    print(f"Embedded {len(embeddings)}/{len(queries)} queries")

    # Phase 2: Compute centroids per query_type
    print("\n--- Phase 2: Computing centroids ---")
    centroids = compute_centroids(queries, embeddings)
    CENTROIDS_FILE.write_text(json.dumps(centroids))
    print(f"Saved centroids to {CENTROIDS_FILE}")

    # Phase 3: Extract all features
    print("\n--- Phase 3: Extracting features ---")
    written = 0
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        for q in tqdm(queries, desc="Features"):
            qid = q["query_id"]
            if qid not in embeddings:
                continue

            feats = extract_all_query_features(
                query=q["question"],
                dense_embedding=embeddings[qid],
                centroids=centroids,
            )
            feats["query_id"] = qid
            feats["query_type"] = q["type"]

            f.write(json.dumps(feats, ensure_ascii=False) + "\n")
            written += 1

    print(f"\nWrote {written} rows to {OUTPUT_FILE}")
    print("Done.")


if __name__ == "__main__":
    main()
