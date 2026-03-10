# RAG Evaluation in the Era of LLMs: A Comprehensive Survey

**Paper:** Gan et al. (2025). "Retrieval Augmented Generation Evaluation in the Era of Large Language Models: A Comprehensive Survey." arXiv:2504.14891
**Authors:** Aoran Gan, Hao Yu, Kai Zhang, Qi Liu, Wenyu Yan, Zhenya Huang, Shiwei Tong, Enhong Chen, Guoping Hu (USTC, McGill, Tencent)

---

## Paper Summary

This survey claims to be the most comprehensive RAG evaluation survey available, covering 582 peer-reviewed papers from top NLP/AI conferences (ACL, EMNLP, NAACL, NeurIPS, ICLR, ICML, AAAI, IJCAI) since 2022. It organizes RAG evaluation into **Internal Evaluation** (component-level) and **External Evaluation** (system-level safety + efficiency).

---

## Taxonomy of RAG Evaluation

### Internal Evaluation (Component-Level)

**Retrieval targets:**
| Target | Pair | What it measures |
|--------|------|------------------|
| Relevance | Docs <-> Query | Do retrieved docs match the query need? |
| Comprehensiveness | Docs <-> Docs | Diversity/coverage across retrieved docs |
| Correctness | Docs <-> Gold Docs | Accuracy of retrieval vs. candidate pool |

**Generation targets:**
| Target | Pair | What it measures |
|--------|------|------------------|
| Relevance | Response <-> Query | Does the response address the query? |
| Faithfulness | Response <-> Docs | Is the response grounded in retrieved context? |
| Correctness | Response <-> Gold Answer | Is the response factually accurate? |

### Conventional Metrics

**IR-related (retrieval):**
- Non-rank: Accuracy/Hit@K, Recall@K, Precision@K, F1
- Rank-based: MRR, NDCG@K, MAP

**NLG-related (generation):**
- EM (Exact Match), ROUGE, BLEU, METEOR, BERTScore
- Textual Similarity (cosine), Coverage, Perplexity

### LLM-Based Evaluation Methods

**Output-based:**
- Direct LLM judging (RAGAS, Databricks Eval): prompt LLM to score faithfulness, relevance, etc.
- FactScore / D-FactScore: atomic fact decomposition + verification against knowledge base
- Semantic Perplexity (SePer): clustering LLM responses to measure internal belief about correctness
- Key Point Recall (KPR): extent of key point incorporation from retrieved docs
- MRWR/MRLR: pairwise retriever comparison metrics (win/lose ratios between retrievers)
- Risk-aware metrics: Risk, Carefulness, Alignment, Coverage for answerable/unanswerable classification

**Representation-based:**
- GPTScore (inspired by BERTScore, uses GPT embeddings)
- ARES (classifier + LLM embeddings for semantic alignment)
- RAGAS cosine similarity on LLM embeddings for answer relevance
- Thrust: measures LLM knowledgeability via hidden state clustering
- Information Bottleneck: noise filtering quality for retriever
- External Context Score: measures how much external knowledge contributes to response

### External Evaluation (System-Level)

**Safety:**
- Robustness (Resilience Rate, Boost Rate, Misleading Rate)
- Factuality (Hallucination Rate, Citation Accuracy, Faithfulness)
- Adversarial attacks (ASR, Retrieval Failure Rate)
- Privacy (Extraction Success Rate, PII Leakage Rate)
- Fairness (Bias metrics, Stereotype Detection, Counterfactual Fairness)
- Transparency (Explanation Quality, Traceability, Citation P/R)

**Efficiency:**
- Latency: TTFT, complete response time, single query latency
- Cost: infrastructure, token-based, storage, operational, development
- Cost-Effectiveness Ratio, Retrieval Precision ROI
- User-controllable cost-accuracy tradeoffs (alpha parameter)

---

## Meta-Analysis Findings (from 582 papers)

1. **Research focus imbalance**: Retrieval and generation evaluation dominate; safety and efficiency are underexplored.
2. **Traditional metrics still dominate**: Despite LLM-as-judge rising, EM/F1/ROUGE/BLEU remain most-used in practice.
3. **LLM-based evaluation growing**: 2024 H2 and 2025 H1 show highest adoption of LLM judges.
4. **Reproducibility concern**: LLM-based methods require specifying LLM version, prompt design, temperature — hard to keep consistent across studies.

---

## Key Frameworks & Benchmarks Catalogued

| Framework | Year | Key Metrics |
|-----------|------|-------------|
| **RAGAS** | 2023.09 | Context Relevance, Answer Relevance, Faithfulness (LLM judge) |
| **ARES** | 2023.11 | Context R, Answer F, Answer R (LLM + classifier) |
| **RGB** | 2023.12 | Noise Robustness, Negative Rejection, Counterfactual, Info Integration |
| **RAGBench** | 2024.06 | TRACe (Utility, Relevance, Adherence, Completeness) |
| **CRAG** | 2024.12 | Multi-entity queries, dynamic facts, KG + web |
| **SCARF** | 2025.04 | Modular/black-box, integrates wide metrics with LLM judge |

**Datasets:** NQ, HotpotQA, FEVER used in ARES; FreshQA for temporal; MedRAG/MIRAGE for medical; LegalBench-RAG for legal domain.

---

## Relevance to Our Thesis (RAG Config Routing)

### 1. Evaluation Metric Validation
The survey confirms our metric choices:
- **EM/F1** are the most widely used generation correctness metrics (aligns with our `ans_f1`)
- **Faithfulness** (response vs. docs) is a distinct, well-established axis (aligns with our RAGAS faithfulness)
- **Factual correctness** (response vs. gold) is standard but the survey notes representation-based alternatives (ARES, GPTScore) that may be more robust than RAGAS's NLI-based decomposition — relevant given our known `factual_correctness(f1)` issues with short HotpotQA references

### 2. Cost-Aware Evaluation Aligns with Our Router
The survey identifies **cost-effectiveness ratio** and **user-controllable cost-accuracy tradeoffs** as emerging evaluation dimensions. Our router's "cheapest acceptable config" strategy directly implements this: `y(q) = argmin_cost { c : quality(q,c) >= tau }`. The survey's alpha-parameter approach (Su et al. 2025) is conceptually identical to our threshold tau. This validates our formulation as aligned with the field.

### 3. The MRWR/MRLR Metrics Are Directly Applicable
Li et al.'s Mean Relative Win/Lose Ratio compares retrievers pairwise. We can adapt this to compare **configurations** pairwise:
- `RWR(Ci, Cj)` = proportion of queries where Cj fails but Ci succeeds
- This could complement our oracle analysis (which configs uniquely rescue which queries)
- MRLR(Ci) = 0 would mean Ci dominates all others (no config achieves this in our data, which justifies routing)

### 4. Risk-Aware Metrics for Routing
Chen et al.'s Answerable/Unanswerable + Keep/Discard framework maps well to our routing problem:
- **Risk** = proportion of queries where the chosen config fails among routed queries
- **Carefulness** = proportion of hard queries correctly sent to expensive configs
- **Coverage** = proportion of queries the router actually handles (vs. defaulting)
These could be supplementary reporting metrics for our router evaluation.

### 5. Efficiency Metrics We Should Report
The survey emphasizes that efficiency evaluation is underexplored. For our thesis, we should report:
- **Energy per query** (already have this via config cost differences)
- **Latency per config** (TTFT and total, already measured)
- **Cost-effectiveness ratio**: performance improvement per unit of energy/latency cost
- This is a differentiator for our thesis — most RAG routing papers don't report energy.

### 6. The "Internal vs. External" Framing for Our Discussion
The survey's taxonomy helps frame our contribution:
- We operate at the **system-level**: routing across full RAG configurations (not tuning individual components)
- Our evaluation is hybrid: **internal** (factual_correctness, faithfulness = component-quality proxies) + **external** (energy, latency = efficiency)
- This makes our work bridge the gap the survey identifies: most papers focus on internal evaluation, few on efficiency

### 7. Meta-Evaluation Insight: Traditional Metrics Still Win
The finding that F1/EM dominate in practice (despite LLM judges rising) supports our post-hoc validation strategy: label with RAGAS (LLM-based), validate with ans_f1 (traditional). The survey suggests this is the emerging best practice.

### 8. Missing from Our Work (Potential Discussion Points)
- **Comprehensiveness/diversity** of retrieved docs: we don't evaluate this per-config, but it could explain why hybrid search (C3/C5/C6/C7) sometimes helps
- **Robustness metrics**: how does each config handle noisy/adversarial queries? Our cross-dataset (KILT → HotpotQA) stability analysis partially addresses this
- **Citation accuracy**: not applicable (we don't generate citations) but worth noting as a limitation

---

## Potential Citations for Thesis

- **Survey itself** (Gan et al. 2025): for the evaluation taxonomy and the meta-analysis showing efficiency is underexplored
- **RAGAS** (Es et al. 2023): already cited, our primary evaluation framework
- **ARES** (Saad-Falcon et al. 2023): alternative to RAGAS, uses classifier + LLM embeddings
- **MRWR/MRLR** (Li et al. 2024): for pairwise config comparison in our analysis
- **Cost-Effectiveness** (Zhang et al. 2025, Su et al. 2025): for framing our cost-aware routing
- **RGB** (Chen et al. 2023): noise robustness evaluation — our router implicitly handles this
