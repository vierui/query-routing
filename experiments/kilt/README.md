# KILT Benchmark Integration

## Overview

KILT (Knowledge Intensive Language Tasks) benchmark integration for academically rigorous RAG evaluation.

- **Dataset**: Wikipedia 2019-08-01 dump
- **Tasks**: Natural Questions (nq), HotpotQA, FEVER
- **Queries**: 750 samples (250 per task)
- **Documents**: ~1000-1500 Wikipedia articles (provenance-based sampling)

## Quick Start

### 1. Generate KILT Queries

```bash
cd /Users/rvieira/Documents/Master/thesis/src/lkc-llm
uv run scripts/experiments/kilt/input/setup/load_kilt_queries.py
```

Output: `input/queries_kilt.json` (750 queries)

### 2. Load Wikipedia Documents

```bash
uv run scripts/experiments/kilt/input/setup/load_kilt_docs.py
```

This streams through KILT Wikipedia and loads provenance-referenced documents into Milvus.

Time: 1-2 hours (depends on network and position of docs in dataset)
Output: `input/wikipedia_ids.json`, `input/setup/load_checkpoint.json`

### 3. Run Batch Evaluation

```bash
cd scripts/experiments/kilt
uv run python batch.py
```

Results saved to: `output/sessions.json`

## Directory Structure

```
kilt/
├── batch.py                    # Main batch experiment runner
├── input/                      # PRE: Input data
│   ├── queries_kilt.json       # 750 KILT queries
│   ├── provenance_mapping.json # Ground truth doc mappings
│   ├── wikipedia_ids.json      # Document IDs
│   └── setup/                  # One-time setup scripts
├── output/                     # RAW: Experiment outputs
│   ├── sessions.json
│   ├── text.json
│   ├── retrieval.json
│   ├── stages.jsonl
│   └── energy/                 # CPU/GPU energy CSVs
├── evaluation/                 # EVAL: Quality metrics
│   ├── evaluate_kilt.py
│   ├── evaluate_ragas.py
│   ├── metrics.py
│   └── results/
└── dataset/                    # POST: Aggregated datasets
    ├── create_dataset.py
    ├── create_labels.py
    ├── dataset.csv
    └── dataset_labeled.csv
```

## Evaluation Pipeline

### Phase 1: Data Collection (Automated)

When running `batch.py`, the system automatically collects:
- **`sessions.json`**: Session metadata with `expected_answer` and `provenance` ground truth
- **`text.json`**: Answer text
- **`retrieval.json`**: Retrieved document IDs at each stage (pre-rerank, post-rerank, context)

### Phase 2: KILT Evaluation

Evaluate answer quality, retrieval quality, and KILT joint scores:

```bash
cd scripts/experiments/kilt/evaluation
uv run python evaluate_kilt.py \
    --sessions ../output/sessions.json \
    --text ../output/text.json \
    --retrieval ../output/retrieval.json \
    --output results/kilt_evaluation.json
```

Computes per-session metrics:
- **Answer quality**: Exact Match, F1, ROUGE-L
- **Retrieval quality**: R-Precision, Recall@5, Recall@20
- **Attribution quality**: Context precision/recall
- **KILT scores**: Joint answer + retrieval metrics (awards score only if R-precision = 1.0)

### Phase 3: Dataset Creation

Aggregate metrics by (query_id, config_id) across multiple runs:

```bash
cd scripts/experiments/kilt/dataset
uv run python create_dataset.py \
    --evaluation ../evaluation/results/kilt_evaluation.json \
    --output dataset.csv
```

## Files

### Input Data
- `input/queries_kilt.json` - Generated KILT queries (750 samples)
- `input/provenance_mapping.json` - Wikipedia ID to title mapping
- `input/wikipedia_ids.json` - Document IDs loaded into Milvus

### Setup Scripts
- `input/setup/load_kilt_queries.py` - Extract queries from KILT tasks
- `input/setup/load_kilt_docs.py` - Load Wikipedia articles into Milvus
- `input/setup/clean_kilt_milvus.py` - Clean/reset the Milvus database

### Evaluation
- `evaluation/metrics.py` - String matching utilities (EM, F1, ROUGE-L)
- `evaluation/evaluate_kilt.py` - KILT evaluator class and CLI
- `evaluation/evaluate_ragas.py` - RAGAS evaluation metrics

### Dataset
- `dataset/create_dataset.py` - Dataset aggregation and CSV generation
- `dataset/create_labels.py` - Add best_config labels

## Dataset Statistics

- **Total queries**: 750
  - Natural Questions: 250
  - HotpotQA: 250
  - FEVER: 250
- **Wikipedia documents**: ~1000-1500 (provenance-referenced only)
- **Provenance per query**: avg 2-3 documents

## Resume Capability

If Wikipedia loading is interrupted, rerun the script. It will resume from the last checkpoint.

## References

- KILT Paper: https://aclanthology.org/2021.naacl-main.200.pdf
- Queries-dataset: https://huggingface.co/datasets/facebook/kilt_tasks
- Docs-dataset: https://huggingface.co/datasets/corag/kilt-corpus
