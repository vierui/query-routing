# RouteLLM: Learning to Route LLMs with Preference Data

**Paper:** Ong et al. (2024). RouteLLM: Learning to Route LLMs with Preference Data.
**Venue:** ICLR 2025
**ArXiv:** https://arxiv.org/abs/2406.18665
**Authors:** Isaac Ong, Amjad Almahairi, Vincent Wu, Wei-Lin Chiang, Tianhao Wu, Joseph E. Gonzalez, M Waleed Kadous, Ion Stoica (UC Berkeley, Anyscale, Canva)

---

## Core Idea

A framework for training lightweight router models that dynamically decide, per query, whether to send it to a **strong** (expensive) or **weak** (cheap) LLM. The router learns from **preference data** (human pairwise comparisons from Chatbot Arena) rather than ground-truth labels, and uses a cost threshold to control the quality-cost tradeoff.

## Problem Formulation

- **Binary routing:** Given a query `q`, predict whether a strong model M_s will outperform a weak model M_w.
- **Win prediction model:** Learn P(win_strong | q) from preference data.
- **Cost threshold alpha:** If P(win_strong | q) >= alpha, route to strong model; else route to weak model. Sweeping alpha traces a cost-performance curve.

This is fundamentally a **binary classification** on the query alone (no response needed), trained via maximum likelihood on preference labels.

## Four Router Architectures

| Router | Parameters | Training | Key Idea |
|--------|-----------|----------|----------|
| **Similarity-Weighted (SW) Ranking** | None (inference-time) | No training | Bradley-Terry model with query-similarity-weighted coefficients. Solves at inference time using cosine similarity to training queries. |
| **Matrix Factorization** | Low | ~10 epochs, 8GB GPU | Bilinear scoring function δ(M, q) = w2^T(v_m ⊙ (W1^T v_q + b)). Models as embeddings, queries as embeddings. |
| **BERT Classifier** | ~110M | ~2000 steps, 2×L4 GPU | Fine-tune BERT_BASE with classification head on CLS token. |
| **Causal LLM Classifier** | 8B (Llama 3 8B) | ~2000 steps, 8×A100 | Instruction-following paradigm, next-token prediction of win/lose/tie labels. |

**Key finding:** Smaller models (SW Ranking, Matrix Factorization) outperform larger ones (BERT, Causal LLM) in low-data regimes. Data augmentation closes this gap.

## Training Data

- **Primary:** 80K battles from Chatbot Arena (65K after filtering). Models clustered into 10 tiers. Top 2 tiers = strong class, tier 3 = weak class. Only query + winner label used (no responses).
- **Augmentation 1 (D_gold):** ~1500 MMLU validation questions with golden labels. Compare M_s and M_w responses to gold answer.
- **Augmentation 2 (D_judge):** ~120K samples using GPT-4 as judge to label query-response pairs from Nectar dataset. Cost: ~$700.

## Key Metrics

- **PGR (Performance Gap Recovered):** (router_perf - weak_perf) / (strong_perf - weak_perf). How much of the quality gap the router recovers.
- **CPT(x%) (Call-Performance Threshold):** Minimum % of calls to the strong model needed to achieve PGR = x%.
- **APGR (Average PGR):** Area under the PGR curve across all cost thresholds. Single number summarizing router quality.

## Key Results

| Benchmark | Best Router | CPT(50%) | Cost Saving vs Random |
|-----------|-------------|----------|-----------------------|
| MT Bench | MF (augmented) | 13.4% | 3.66x |
| MMLU | SW Ranking (augmented) | 35.4% | 1.41x |
| GSM8K | Causal LLM (augmented) | 33.6% | 1.49x |

- **Data augmentation is critical:** Without it, routers perform at or below random on out-of-distribution benchmarks (MMLU, GSM8K).
- **Generalization across model pairs:** Same routers (no retraining) work when swapping GPT-4/Mixtral for Claude 3 Opus/Sonnet or Llama 3.1 70B/8B.
- **Routing overhead is negligible:** Most expensive router (SW Ranking) adds <0.4% cost overhead vs GPT-4 generation.
- **Benchmark-dataset similarity score** quantifies how well training data distribution matches evaluation data. Higher similarity = better routing.

## Limitations

1. Only binary routing (strong vs weak), not N-way.
2. Real-world query distributions may differ from benchmarks.
3. No single best router architecture across all benchmarks.
4. Relies on preference data availability (Chatbot Arena).

---

## Relevance to Thesis (RAG Configuration Router)

### Similarities

| RouteLLM | Our Router |
|----------|-----------|
| Route between 2 LLMs (strong/weak) | Route between 8 RAG configs (C0-C7) |
| Optimize cost while maintaining quality | Optimize energy while maintaining quality |
| Binary classification on query | Multi-class classification on query |
| Sweep threshold alpha for cost-performance curve | Sweep quality threshold tau for energy-quality curve |
| Preference data as training signal | RAGAS quality scores as training signal |

### Key Differences

1. **Routing granularity:** RouteLLM does binary (2 models). We do 8-way (8 configs). Their framework would need extension — either:
   - Decompose into 3 binary decisions: HyDE on/off, reranking on/off, hybrid/dense (more aligned with our config structure).
   - Train a single multi-class classifier (our current approach).

2. **Training signal:** RouteLLM uses human preference data (pairwise comparisons). We use RAGAS automated evaluation scores. Their D_gold augmentation strategy is analogous to our setup — we have ground truth answers from KILT.

3. **Optimization target:** RouteLLM minimizes $ cost (proportional to strong model calls). We minimize energy consumption with quality constraints. Our "cheapest acceptable" labeling (L1) is philosophically identical to their approach — route to the cheapest option that meets quality.

4. **No response needed at routing time:** RouteLLM routes based on query alone before any LLM call. Our router also predicts based on query features before execution — same paradigm.

### Ideas to Borrow

1. **PGR / APGR / CPT metrics for our evaluation:**
   - Define PGR for our setting: PGR = (router_quality - C0_quality) / (C7_quality - C0_quality)
   - Plot call-performance curves by varying our quality threshold tau
   - Report CPT and APGR as standardized metrics in the thesis
   - This gives us a principled way to compare P0, P1, P2, P3 policies

2. **Benchmark-dataset similarity score:**
   - Compute similarity between training queries and test queries per dataset (NQ, HotpotQA, FEVER)
   - Use this to explain why router performs differently across datasets
   - Their formula: S(B, D) = (1/n) Σ max_j cos(b_i, d_j) — simple to implement

3. **Data augmentation approach:**
   - If our 750 queries produce noisy labels, augment with additional KILT queries
   - Their finding that even 1500 samples (2% of data) significantly improved OOD performance is encouraging for our small dataset

4. **Matrix Factorization router as a lightweight option:**
   - Their MF router is fast, low-parameter, and performs well
   - Could model configs as embeddings (like their model embeddings) and queries as embeddings
   - Score function: δ(config, query) = bilinear(v_config, v_query)
   - This is a lighter alternative to a full classifier

5. **Binary decomposition strategy:**
   - Instead of 8-class prediction, train 3 binary routers:
     - R_hyde: P(HyDE helps | query)
     - R_rerank: P(reranking helps | query)
     - R_search: P(hybrid > dense | query)
   - Combine independently: predicted_config = (R_hyde, R_rerank, R_search)
   - This mirrors RouteLLM's binary framing and may generalize better with limited data

6. **Cost threshold sweep for policy comparison:**
   - Their alpha parameter that sweeps the cost-performance curve is exactly what we need
   - For each policy, sweep tau and plot quality vs energy
   - This produces the Pareto frontiers mentioned in our plan

### What We Already Have That They Don't

- **Ground truth answers** (KILT provenance) — stronger signal than preference data
- **Energy measurements** per config per query — direct cost measurement, not proxy
- **Retrieval statistics** (pre/post rerank scores) — richer features than query text alone
- **Feature engineering** — we can use query complexity, domain, length, etc. as explicit features

### Recommended Actions

1. **Adopt PGR/APGR/CPT metrics** for our policy comparison framework — adds rigor and comparability to related work.
2. **Consider binary decomposition** (3 binary routers for HyDE/rerank/search_type) as an alternative to 8-class classification — test both.
3. **Implement benchmark-dataset similarity** to explain cross-dataset performance differences.
4. **Cite RouteLLM** in related work as a parallel approach to adaptive system configuration, noting our extension to multi-dimensional RAG pipeline routing (not just LLM selection).

### BibTeX
```bibtex
@inproceedings{ong2024routellm,
  title={RouteLLM: Learning to Route LLMs with Preference Data},
  author={Ong, Isaac and Almahairi, Amjad and Wu, Vincent and Chiang, Wei-Lin and Wu, Tianhao and Gonzalez, Joseph E and Kadous, M Waleed and Stoica, Ion},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2025}
}
```
