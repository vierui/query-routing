#!/usr/bin/env python3
"""
Extract and save raw BGE-M3 dense embeddings (1024d) for all HotpotQA queries.

Reads:  hotpot/1-setup/queries_hotpot.json
Writes: hotpot/4-prefeatures/query_embeddings.npy      (N x 1024 float32)
        hotpot/4-prefeatures/query_ids_embeddings.json  (ordered query IDs)

Usage:
    cd src/lkc-llm
    uv run python scripts/experiments/hotpot/4-prefeatures/extract_embeddings.py
"""

import json
import os
import sys
from pathlib import Path

import httpx
import numpy as np
from dotenv import load_dotenv
from tqdm import tqdm

load_dotenv()

_node = os.getenv("NODE_EMBEDDING")
EMBEDDING_URL = os.getenv(
    "EMBEDDING_MODEL_URL",
    f"{_node.rstrip('/')}:1234/embed" if _node else "http://localhost:1234/embed",
)

SCRIPT_DIR = Path(__file__).parent.resolve()
QUERIES_FILE = SCRIPT_DIR.parent / "1-setup" / "queries_hotpot.json"
OUT_EMB = SCRIPT_DIR / "query_embeddings.npy"
OUT_IDS = SCRIPT_DIR / "query_ids_embeddings.json"


def get_dense_embedding(query: str) -> list[float]:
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


def main():
    queries = json.loads(QUERIES_FILE.read_text())
    print(f"Loaded {len(queries)} queries")
    print(f"Embedding URL: {EMBEDDING_URL}")

    ids, vecs = [], []
    for q in tqdm(queries, desc="Embedding"):
        try:
            emb = get_dense_embedding(q["question"])
            ids.append(q["query_id"])
            vecs.append(emb)
        except Exception as e:
            print(f"  ERROR {q['query_id']}: {e}")

    embeddings = np.array(vecs, dtype=np.float32)
    np.save(OUT_EMB, embeddings)
    Path(OUT_IDS).write_text(json.dumps(ids))

    print(f"Saved {embeddings.shape} to {OUT_EMB}")
    print(f"Saved {len(ids)} IDs to {OUT_IDS}")


if __name__ == "__main__":
    main()
