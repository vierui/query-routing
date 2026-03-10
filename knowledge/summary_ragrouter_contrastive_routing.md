# RAGRouter: Learning to Route Queries to Multiple Retrieval-Augmented Language Models

**Paper:** Zhang et al., NeurIPS 2025 (arXiv: 2505.23052)
**Code:** https://github.com/OwwO99/RAGRouter
**Authors:** Shanghai Jiao Tong University + Tencent WeChat

---

## Core Problem

Existing LLM routing methods assume **static parametric knowledge** — they match queries to models based on each model's inherent capabilities. In RAG settings, retrieved documents **dynamically shift** model performance: a model that fails without documents may succeed with them (positive gain ~30.86%), and vice versa (negative interference ~31.46%). This makes static routing suboptimal.

**Key insight:** The same query + same model can flip from correct→incorrect (or vice versa) depending on the retrieved documents. Therefore, routing must be **document-aware**.

---

## RAGRouter Architecture

### Conceptual Framework

In non-RAG routing: `sim(v_q, v_k)` — match query embedding to model knowledge embedding.
In RAG routing: `sim(v_q, v_k')` — where `v_k' = v_k + v_f` incorporates document-induced knowledge shift.

### Components

1. **Query Encoder** `φ_Q`: Encodes query → `v_q` (uses all-mpnet-base-v2)
2. **Document Encoder** `φ_D`: Encodes retrieved docs → `v_d` (shares params with query encoder)
3. **Cross Encoder** `φ_C`: Captures query-document interaction → `v_c` (uses ms-marco-MiniLM-L12-v2)
4. **LLM Knowledge Embedding Layer** `φ_K`: Learnable vector per LLM → `v_k` (parametric knowledge)
5. **RAG Capability Embedding Layer** `φ_R`: Learnable vector per LLM → `v_r` (ability to use retrieved content)

### Fusion & Routing

```
v_f = Attention(v_r, v_d, v_c)   # fused knowledge from docs + capability + interaction
v_k' = v_k + v_f                  # updated knowledge representation
R(q, d) = argmax_i sim(v_q, v_k'_i)  # route to most compatible LLM
```

Total model size: ~136M parameters. Inference: 0.011s per instance, 4147 MiB GPU.

---

## Training: Contrastive Learning

### Two Contrast Mechanisms

1. **Cross-Setting Contrast (CSC):** Compares LLM representations between non-RAG and RAG settings. Captures how documents change model behavior (e.g., Llama w/ RAG ✓ vs Llama w/o RAG ✗).

2. **Intra-Setting Contrast (ISC):** Compares LLM representations within the same setting. Captures which models are better/worse for a given query (e.g., Llama w/ RAG ✓ vs Qwen w/ RAG ✗).

### Loss Function

```
L(q) = L_CT(q) + λ * L_CLS(q)
```

- `L_CT`: Contrastive loss — pull query toward answerable LLM representations, push away from unanswerable ones
- `L_CLS`: Binary classification loss — predict whether each LLM can answer correctly
- Best λ = 2.0, temperature τ = 0.2

---

## Training Data & Setup

- **Datasets**: PopQA, MedMCQA (local + online retrieval), NQ, WebQ, TriviaQA
- **Scale**: 2000 train / 270 test queries per dataset-setting pair. Each query processed by all 15 LLMs → binary correctness labels via Cover Exact Match.
- **Retrieval**: Local (Wikipedia dump + BGE-large-en-v1.5) and Online (DuckDuckGo). NQ/WebQ/TQA use synthetic noise: golden, relevant, irrelevant, counterfactual (equal proportions).
- **Training**: AdamW, lr=5e-5, batch=64, 10 epochs. Last 2 transformer layers unfrozen; rest frozen. Single RTX 4090D.

---

## Latency-Aware Routing Extension

Pre-sort LLMs by efficiency (small → large). Given a query, instead of routing to the highest-score model `M_i`, traverse from cheapest model `M_1` upward and select the first model `M_j` where `score(M_i) - score(M_j) ≤ θ` (user-defined threshold). θ discretized over [0, 1] with step 1e-4.

This trades a small accuracy drop for large latency savings.

---

## Extension to Continuous Metrics (WikiASP Experiment)

**Important for our thesis**: For tasks with continuous quality scores (e.g., ROUGE-L), RAGRouter extends contrastive learning via **score-based probabilistic sampling**:
- Given each LLM's normalized score `s ∈ [0,1]`, label as positive (can answer) with probability `s`, negative with probability `1-s`.
- This converts continuous metrics into stochastic binary labels for contrastive training.
- Result: RAGRouter achieves ROUGE-L 0.1981 vs 0.1881 (KNN) and 0.1865 (MF) on WikiASP.

**Relevance to us:** We use continuous RAGAS metrics (faithfulness, factual_correctness ∈ [0,1]). If we ever explore contrastive/embedding-based routing, this probabilistic sampling trick provides a blueprint for handling our continuous quality signals.

---

## Key Results

### Main Routing (15 open-source LLMs, 0.5B–72B)

| Method | Avg Accuracy |
|--------|-------------|
| Best Single LLM (Llama-3.3-70B) | 60.85% |
| Oracle Single Best | 61.22% |
| GraphRouter (non-RAG-aware) | 61.17% |
| KNN Router | 60.44% |
| MF | 60.25% |
| **RAGRouter** | **64.46%** |
| Oracle (upper bound) | 76.77% |

- RAGRouter outperforms best single LLM by +3.61% and best baseline by +3.29%
- Works with closed-source models: beats GPT-4o by +1.67% while calling it only 44.79% of the time

### Ablation Findings

- Removing Cross Encoder: -0.98%
- Removing RAG Capability Embedding: -0.76%
- Removing both ISC and CSC (no contrastive learning): -2.18%
- Best embedding dimension: 768
- Mixing heterogeneous model sizes (Small+Large) gives best routing performance

### Failure Taxonomy (Quantitative)

| Failure Type | RAGRouter | KNN Router | MF |
|---|---|---|---|
| F1: RAG-induced degradation | 3.85% | 5.00% | 5.51% |
| F2: Inherent task difficulty (>80% LLMs fail) | 7.05% | 8.33% | 8.21% |
| F3: Overconfident selection of strong LLM | 1.41% | 1.28% | 1.41% |
| F4: Outliers/ambiguous | 0.64% | 1.54% | 1.79% |
| **Total failure rate** | **12.95%** | **16.15%** | **16.92%** |

RAGRouter's biggest improvement is in F1 (perceiving RAG-induced performance shifts) — the exact failure mode it was designed to address.

### Cross-Domain Generalization

RAGRouter outperforms baselines by +1.0% to +5.56% when trained on one domain and tested on another (e.g., MedMCQA → HotpotQA).

### Robustness to Retrieval Noise

On TriviaQA with different noise types (golden, relevant, irrelevant, counterfactual): RAGRouter achieves 90.83% vs 87.92% (Oracle Single Best) and 86.25% (KNN Router).

---

## Connection to Our Thesis

### Similarities with Our Router

Both RAGRouter and our thesis router share the same high-level goal: **route queries to the best configuration for a RAG system**. However, the problem framing differs significantly:

| Dimension | RAGRouter | Our Router |
|-----------|-----------|------------|
| **Routes between** | Different LLMs (15 models, 0.5B–72B) | Different RAG pipeline configs (8 configs C0–C7) |
| **What varies** | The LLM generating the answer | Pipeline features (HyDE, reranking, search type) |
| **Fixed** | Retrieval pipeline (same docs for all) | LLM (same model for all configs) |
| **Optimization** | Maximize accuracy | Minimize energy while maintaining quality |
| **Quality signal** | Binary correctness (exact match) | Continuous metrics (RAGAS: faithfulness, factual_correctness) |
| **Router input** | Query + retrieved documents | Query features + retrieval stats + energy data |
| **Training** | Contrastive learning on embeddings | Classification/regression on tabular features |

### Key Takeaways for Our Work

1. **Document-awareness matters.** RAGRouter's core insight — that retrieved documents dynamically shift system performance — directly applies to our configs. Different configs produce different retrieval results (hybrid vs dense, with/without HyDE), so the documents themselves are part of what changes. We should consider retrieval quality features (top1_score, score_gap) as first-class routing inputs.

2. **Contrastive learning for routing.** RAGRouter's contrastive approach (CSC + ISC) is elegant but may be overkill for our 8-config setting. We have a simpler classification problem (8 classes vs 15 models). However, the idea of using **pairwise comparisons** between configs (similar to ISC) could improve our router — this connects to the L3 preference-pairs labeling strategy in our plan.

3. **Latency-aware threshold routing.** RAGRouter's score-threshold mechanism (route to cheapest model within θ of the best) is directly analogous to our "cheapest acceptable" labeling (L1). We could implement a similar threshold-based fallback: predict scores for all configs, then pick the cheapest one above a quality threshold.

4. **RAG Capability Embeddings.** The idea of learning a per-model "RAG capability" vector is interesting. In our case, this translates to learning per-config embeddings that capture how well each config utilizes the knowledge base. Since our configs are structured (boolean features), we might encode them as feature vectors rather than learnable embeddings.

5. **Cross-domain generalization.** RAGRouter shows decent transfer between domains. Our router trained on NQ/HotpotQA/FEVER should similarly generalize, but we should test this explicitly.

6. **Noise robustness.** RAGRouter's strong performance under different noise types validates that a learned router can handle variable retrieval quality — relevant since our configs produce different retrieval quality levels.

### What We Can Borrow

- **Evaluation methodology:** Their latency-aware metrics (Area under accuracy-latency curve, Peak Accuracy within time budget, Latency Gap-to-Match) are excellent for our energy-aware evaluation. We could adapt these as: Area under quality-energy curve, Peak quality within energy budget, Energy Gap-to-Match.
- **Failure taxonomy:** Their F1–F4 failure classification (RAG-induced degradation, task difficulty, overconfidence, outliers) could help us analyze our router's errors.
- **Policy comparison:** Their baselines (Oracle Single Best, Random, Weighted) map directly to our P0/P1 policies. We should add their "Weighted" policy (route according to empirical config performance distribution).

### What Doesn't Transfer

- Their router is a neural network (~136M params) processing embeddings. Our router should be lighter — we're routing between 8 configs, not 15 LLMs. A gradient-boosted classifier or simple neural net on tabular features is more appropriate.
- Their contrastive learning requires non-RAG vs RAG pairs. We don't have a "non-RAG" baseline since all our configs use RAG; the variation is in pipeline features.
- Their per-LLM embeddings assume fundamentally different models. Our configs share the same LLM but differ in preprocessing — the variation is more structured and lower-dimensional.

---

## Paper as Related Work

This paper should be cited in the thesis as closely related work on **RAG-aware routing**. While RAGRouter routes between different LLMs, our work routes between different RAG pipeline configurations — a complementary problem. RAGRouter validates that document-aware routing outperforms static approaches, which supports our hypothesis that query-dependent config selection outperforms fixed configs.

**Suggested citation context:** "Zhang et al. [RAGRouter] demonstrate that document-aware routing between LLMs outperforms static routing by 3.29%, validating the importance of retrieval-induced performance shifts. While their work routes queries to different LLMs, our approach routes queries to different pipeline configurations within a single RAG system, optimizing for energy efficiency under quality constraints."
