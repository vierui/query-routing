#!/usr/bin/env python3
import json
import random
import re
from pathlib import Path
from typing import List, Dict, Any
from collections import defaultdict

INPUT_FILE = Path(__file__).parent.parent / "hotpot_dev_distractor_v1.json"
OUTPUT_FILE = Path(__file__).parent.parent / "queries_hotpot.json"
TITLE_TO_DOCID_FILE = Path(__file__).parent.parent / "title_to_docid.json"
RANDOM_SEED = 42
TOTAL_SAMPLES = 1200

def sanitize_document_id(title: str) -> str:
    doc_id = re.sub(r"[^\w\-]", "_", title)
    doc_id = re.sub(r"_+", "_", doc_id)
    doc_id = doc_id.strip("_")
    return doc_id

def load_hotpot_dataset(input_file: Path) -> List[Dict[str, Any]]:
    print(f"Loading dataset from {input_file}")
    with open(input_file, "r") as f:
        data = json.load(f)
    print(f"  Loaded {len(data)} questions")
    return data

def balanced_sample(questions: List[Dict[str, Any]], total_samples: int, seed: int) -> List[Dict[str, Any]]:
    random.seed(seed)
    strata = defaultdict(list)
    for q in questions:
        key = (q.get("type", "unknown"), q.get("level", "unknown"))
        strata[key].append(q)
    num_strata = len(strata)
    per_stratum = total_samples // num_strata
    print(f"\nBalanced sampling: {total_samples} total, {num_strata} strata, {per_stratum} each")
    print(f"\nAvailable per stratum:")
    for (qtype, level), qs in sorted(strata.items()):
        status = "OK" if len(qs) >= per_stratum else "SHORT"
        print(f"  {qtype}/{level}: {len(qs)} available ({status})")
    sampled = []
    for key in sorted(strata.keys()):
        available = strata[key]
        n = min(per_stratum, len(available))
        stratum_samples = random.sample(available, n)
        sampled.extend(stratum_samples)
        print(f"  Sampled {n} from {key[0]}/{key[1]}")
    random.shuffle(sampled)
    print(f"\nTotal sampled: {len(sampled)}")
    return sampled

def build_title_to_docid(questions: List[Dict[str, Any]]) -> Dict[str, str]:
    title_to_docid = {}
    for q in questions:
        context = q.get("context", [])
        for title, _ in context:
            if title not in title_to_docid:
                title_to_docid[title] = sanitize_document_id(title)
    return title_to_docid

def convert_to_batch_format(questions: List[Dict[str, Any]], title_to_docid: Dict[str, str]) -> List[Dict[str, Any]]:
    queries = []
    for q in questions:
        context = q.get("context", [])
        context_titles = [title for title, _ in context]
        context_doc_ids = [title_to_docid.get(title, sanitize_document_id(title)) for title in context_titles]
        supporting_facts = q.get("supporting_facts", [])
        gold_titles = list(set(title for title, _ in supporting_facts))
        gold_doc_ids = [title_to_docid.get(title, sanitize_document_id(title)) for title in gold_titles]
        query = {
            "query_id": f"hotpot_{q['_id']}",
            "type": q.get("type", "unknown"),
            "question": q["question"],
            "expected_answer": q.get("answer", ""),
            "supporting_facts": supporting_facts,
            "gold_titles": gold_titles,
            "provenance": gold_doc_ids,
            "context_doc_ids": context_doc_ids,
            "level": q.get("level", "unknown")
        }
        queries.append(query)
    return queries

def save_queries(queries: List[Dict[str, Any]], output_file: Path):
    print(f"\nSaving {len(queries)} queries to {output_file}")
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, "w") as f:
        json.dump(queries, f, indent=2, ensure_ascii=False)
    print(f"  Saved successfully")
    type_counts = defaultdict(int)
    level_counts = defaultdict(int)
    for q in queries:
        type_counts[q["type"]] += 1
        level_counts[q["level"]] += 1
    print("\nDataset Statistics:")
    print(f"  Total queries: {len(queries)}")
    print("\n  By type:")
    for t, count in sorted(type_counts.items()):
        print(f"    {t}: {count}")
    print("\n  By level:")
    for l, count in sorted(level_counts.items()):
        print(f"    {l}: {count}")
    if queries:
        sample = queries[0]
        print(f"\nSample query:")
        print(f"  ID: {sample['query_id']}")
        print(f"  Context docs: {len(sample['context_doc_ids'])} IDs")
        print(f"  Gold docs: {sample['provenance']}")

def main():
    print("=" * 60)
    print("HotpotQA Query Loader")
    print("=" * 60)
    if not INPUT_FILE.exists():
        print(f"\nInput file not found: {INPUT_FILE}")
        return 1
    questions = load_hotpot_dataset(INPUT_FILE)
    print("\nBuilding title to document_id mapping...")
    title_to_docid = build_title_to_docid(questions)
    print(f"  Mapped {len(title_to_docid)} unique titles")
    with open(TITLE_TO_DOCID_FILE, "w") as f:
        json.dump(title_to_docid, f, indent=2, ensure_ascii=False)
    print(f"  Saved mapping to {TITLE_TO_DOCID_FILE}")
    sampled = balanced_sample(questions, TOTAL_SAMPLES, RANDOM_SEED)
    queries = convert_to_batch_format(sampled, title_to_docid)
    save_queries(queries, OUTPUT_FILE)
    print("\n  HotpotQA query loading complete!")
    return 0

if __name__ == "__main__":
    exit(main())
