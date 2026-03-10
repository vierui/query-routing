# HotpotQA: A Dataset for Diverse, Explainable Multi-hop Question Answering

**Paper:** Yang et al., EMNLP 2018
**ArXiv:** https://arxiv.org/abs/1809.09600
**Dataset:** https://hotpotqa.github.io

## Core Contribution

HotpotQA is a 113k Wikipedia-based question-answer dataset designed for **multi-hop reasoning** with four key features:
1. Questions require reasoning over **multiple documents**
2. Questions are **diverse** (not constrained to KB schemas)
3. **Sentence-level supporting facts** are provided for explainability
4. Includes novel **comparison questions** requiring entity comparison

## Dataset Statistics

| Split | Description | Examples |
|-------|-------------|----------|
| train-easy | Single-hop | 18,089 |
| train-medium | Multi-hop | 56,814 |
| train-hard | Hard multi-hop | 15,661 |
| dev | Hard multi-hop | 7,405 |
| test-distractor | Hard multi-hop | 7,405 |
| test-fullwiki | Hard multi-hop | 7,405 |
| **Total** | | **112,779** |

## Question Types

### Multi-hop Reasoning Categories
1. **Type I (42%)**: Bridge entity reasoning - must identify a bridge entity to complete 2nd-hop question
2. **Comparison (27%)**: Compare two entities on shared properties (includes yes/no)
3. **Type II (15%)**: Locate answer by satisfying multiple properties simultaneously
4. **Type III (6%)**: Infer property through bridge entity relationship
5. **Other (2%)**: Requires >2 supporting facts

### Answer Types
- Person (30%), Group/Org (13%), Location (10%), Date (9%), Number (8%), Artwork (8%), Yes/No (6%), Adjective (4%), Other (12%)

## Benchmark Settings

### 1. Distractor Setting
- 2 gold paragraphs + 8 TF-IDF distractors
- Tests reasoning in noisy context

### 2. Full Wiki Setting
- Must retrieve from 5M+ Wikipedia paragraphs
- Tests both retrieval AND reasoning

## Key Results (Baseline Model)

| Setting | Answer EM | Answer F1 | Sup Fact F1 | Joint F1 |
|---------|-----------|-----------|-------------|----------|
| Distractor | 45.46 | 58.99 | 66.62 | 41.37 |
| Full Wiki | 25.23 | 34.40 | 40.69 | 17.85 |
| **Human** | 83.60 | 91.40 | 90.04 | 82.55 |

Key finding: **Supporting facts as supervision improves QA performance** (~2% F1 gain), though the upper bound (oracle supporting facts) shows ~10% F1 improvement is possible.

## Data Collection Pipeline

1. **Wikipedia Hyperlink Graph**: Extract hyperlinks from first paragraphs to build directed graph
2. **Bridge Entity Questions**: Sample (a, b) pairs where entity b serves as bridge
3. **Comparison Questions**: Sample two entities from curated lists of similar entities
4. **Supporting Facts**: Crowd workers provide sentence-level evidence

## Relevance to Thesis

### Direct Connection
The thesis uses **KILT benchmark** which includes **HotpotQA** as one of its three datasets (alongside NQ and FEVER). Understanding HotpotQA's multi-hop nature is critical because:

1. **Query Complexity Varies**: HotpotQA questions inherently require multi-hop reasoning, while NQ questions are typically single-hop. This suggests:
   - Different RAG configurations may be optimal for different query types
   - The router should potentially consider **query complexity** as a routing feature

2. **Supporting Facts = Interpretability**: HotpotQA provides ground-truth supporting facts, which could be used to:
   - Evaluate retrieval quality more granularly (did we retrieve the right paragraphs?)
   - Assess if reranking helps identify correct supporting facts

### Router Design Implications

| HotpotQA Characteristic | Router Consideration |
|------------------------|---------------------|
| Multi-hop questions | May benefit from HyDE (hypothetical document expansion) |
| Bridge entities | Hybrid search might help connect related documents |
| Comparison questions | May need reranking to surface both entities |
| Multiple supporting facts | Retrieval recall is critical |

### Potential Features for Router

Based on HotpotQA's multi-hop nature, consider these query features:
- **Entity count**: Questions with 2+ entities may need different configs
- **Comparison indicators**: "which", "who is older", "more than"
- **Bridge patterns**: "the X of Y" constructions
- **Question length**: Longer questions often involve multi-hop

### Retrieval Challenges

The full wiki results show retrieval is the bottleneck:
- MAP: 43.21% (only ~40% of gold paragraphs in top results)
- Bridge entity questions suffer most in full wiki (retrieval struggles to find both docs)
- Comparison questions are more robust (both entities usually named in question)

This suggests the router might want to be **more aggressive with retrieval enhancements** (HyDE, hybrid) for bridge-entity-style queries.

## Key Takeaways

1. **Multi-hop reasoning is fundamentally harder** - human-model gap is larger than single-hop QA
2. **Retrieval is the major bottleneck** in open-domain settings
3. **Supporting facts supervision helps** but current methods underutilize them
4. **Question type matters** - comparison vs bridge questions have different difficulty profiles
5. **Dataset diversity** is essential - KB-constrained datasets miss many reasoning patterns
