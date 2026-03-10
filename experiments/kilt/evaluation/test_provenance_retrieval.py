#!/usr/bin/env python3
"""Test retrieval of provenance documents for sample queries."""
import json
import os
from pathlib import Path
from pymilvus import connections, Collection

QUERIES_FILE = Path(__file__).parent / "queries_kilt.json"
MILVUS_HOST = os.getenv("NODE_MILVUS", "http://localhost").replace("http://", "")
MILVUS_PORT = "19530"


def main():
    print("Testing provenance retrieval for sample queries...")

    # Load queries
    with open(QUERIES_FILE, 'r') as f:
        queries = json.load(f)

    # Connect to Milvus
    connections.connect(alias="default", host=MILVUS_HOST, port=MILVUS_PORT)
    collection = Collection("documents")
    collection.load()

    # Test 5 sample queries
    sample_queries = queries[:5]

    print(f"\nTesting {len(sample_queries)} sample queries...")

    for i, query in enumerate(sample_queries):
        query_id = query["query_id"]
        question = query["question"]
        provenance = query["provenance"]

        print(f"\n{i+1}. Query: {question[:60]}...")
        print(f"   Expected provenance: {provenance}")

        # Check if provenance docs exist in Milvus
        for prov_id in provenance:
            results = collection.query(
                expr=f'document_id == "{prov_id}"',
                output_fields=["document_id", "document_name"],
                limit=1
            )

            if results:
                print(f"   ✓ Found: {prov_id} - {results[0]['document_name']}")
            else:
                print(f"   ✗ Missing: {prov_id}")

    connections.disconnect("default")

    print(f"\n{'='*60}")
    print("Provenance retrieval test complete")
    print(f"{'='*60}")

    return 0


if __name__ == "__main__":
    exit(main())
