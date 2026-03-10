# RAGO: Systematic Performance Optimization for RAG Serving

**Paper:** arXiv:2503.14649v2
**Authors:** Wenqi Jiang (ETH Zurich), Suvinay Subramanian (Google), Cat Graves (Google DeepMind), Gustavo Alonso (ETH Zurich), Amir Yazdanbakhsh (Google DeepMind), Vidushi Dadu (Google)
**Venue:** Preprint, March 2025

---

## Core Contributions

### 1. RAGSchema: A Structured Workload Abstraction
RAGSchema captures the diversity of RAG workloads through a set of performance-relevant attributes:

| Attribute | Description | Example Values |
|-----------|-------------|----------------|
| Document Encoder | Model size for encoding documents/queries into vectors | 120M |
| Vector Dimensionality | Embedding dimensions | 768-dim |
| Database Vector Number | Corpus size | 1K to 64B vectors |
| Retrieval Frequency | Iterative retrievals during decoding | 1 to 8 per sequence |
| Queries Per Retrieval | Number of query vectors per retrieval | 1 to 8 |
| Query Rewriter | Model to rephrase user queries | 8B |
| Query Reranker | Cross-encoder to rerank retrieved results | 120M |
| Generative LLM | Main answer-generation model | 1B to 405B |

### 2. Performance Characterization Across 4 RAG Paradigms

**Paradigm I: Hyperscale Retrieval** (64B vectors, small LLMs)
- Retrieval dominates: >80% of total time for small models (1B, 8B)
- Bottleneck shifts from retrieval to inference as LLM size grows
- Multi-query retrieval doubles retrieval time linearly
- Better accelerators push bottleneck further toward retrieval

**Paradigm II: Long-Context Processing** (100K-10M tokens as a private DB)
- Retrieval is negligible (<1% of latency) due to small DB
- Database encoder (120M params, 100x smaller than LLM) becomes bottleneck because it processes orders of magnitude more tokens
- RAG with encoder achieves 2853x TTFT speedup over feeding full context to LLM

**Paradigm III: Iterative Retrieval** (2-8 retrievals during decoding)
- Each retrieval stalls decoding pipeline
- Optimal retrieval batch size depends on decode batch size
- Batch size mismatch causes up to 2.77x normalized latency increase from idle time

**Paradigm IV: Query Rewriter + Reranker**
- Reranker has negligible impact on QPS and TTFT (very fast)
- Query rewriter increases TTFT by 2.4x due to autoregressive generation
- Neither significantly impacts QPS/Chip at steady state

### 3. RAGO Optimizer Framework
RAGO explores three scheduling dimensions to find Pareto-optimal serving configurations:

1. **Task Placement** — collocated vs. disaggregated vs. hybrid component placement on accelerators
2. **Resource Allocation** — number of XPUs per component (encoder, prefix, decode, rewriter, reranker)
3. **Batching Policy** — independent batch sizes per pipeline stage, including micro-batching

RAGO uses exhaustive search over the Cartesian product of all scheduling dimensions, powered by calibrated analytical cost models (roofline models for both inference and retrieval).

**Results vs. baseline (LLM-only system extended for RAG):**
- Up to **2x improvement in QPS/Chip**
- Up to **55% reduction in TTFT**
- Key insight: there is **no one-size-fits-all schedule** — optimal placement, allocation, and batching vary dramatically with the RAG paradigm and performance objective (latency vs. throughput)

---

## Key Quantitative Findings

| Finding | Detail |
|---------|--------|
| Retrieval % of total time | 30-86% depending on sequence length, model size, scan ratio |
| Model size does not linearly reduce retrieval fraction | RAG 1B and 8B achieve similar QPS due to retrieval bottleneck |
| Resource allocation sensitivity | Up to 64x QPS/Chip difference from poor vs. optimal allocation |
| Micro-batching TTFT reduction | 22-55% depending on paradigm |
| Rewriter TTFT penalty | 2.4x increase in TTFT latency |
| Reranker overhead | Negligible on both QPS and TTFT |

---

## Connection to Thesis

### Direct Relevance: RAGSchema Maps to Our CONFIGS

The paper's RAGSchema abstraction is conceptually identical to our configuration space (C0-C7). Our thesis toggles three binary/ternary features:

| Our Config | RAGSchema Mapping |
|------------|-------------------|
| HyDE (on/off) | ~ Query Rewriter (present/absent) |
| Reranking (on/off) | ~ Query Reranker (present/absent) |
| Search type (dense/hybrid) | ~ Retrieval configuration |

The key difference: RAGO studies **system-level scheduling** (how to deploy a given RAG config efficiently), while our router studies **algorithm-level selection** (which RAG config to use per query). These are complementary — our router selects the config, a system like RAGO could optimize its serving.

### Insights for Our Energy/Latency Model

1. **Reranker is cheap, rewriter is expensive** — The paper confirms that reranking has negligible latency impact while query rewriting (analogous to HyDE in our system) adds significant TTFT overhead. This aligns with what we should observe in our energy measurements: HyDE-enabled configs (C1, C4, C5, C7) should cost substantially more than non-HyDE configs.

2. **Bottleneck shifts with config** — Different configs shift the bottleneck between retrieval and inference. For our router, this means energy savings from disabling optional features are not constant; they depend on where the current bottleneck lies.

3. **No one-size-fits-all** — The paper's central finding reinforces the motivation for our query-adaptive router. Just as there is no single optimal serving schedule, there is no single optimal RAG configuration for all queries.

### Insights for Policy Evaluation

The paper uses **Pareto frontier analysis** to compare scheduling strategies — identical to our planned P0-P3 policy evaluation approach. Their methodology of:
- Computing per-config Pareto frontiers
- Composing a global Pareto from multiple strategies
- Analyzing which strategy dominates in different operating regions

...is directly applicable to our quality-energy Pareto analysis across C0-C7.

### Potential Ideas to Borrow

1. **RAGSchema as a formal abstraction for thesis** — We could formalize our 8 configurations using a similar structured schema, making the config space more rigorous and extensible.

2. **Analytical cost model** — Rather than only relying on measured energy/latency from forced runs, we could build a simple analytical model of our pipeline's cost (similar to RAGO's roofline approach) to predict energy for unseen configurations or parameter changes.

3. **Performance characterization section** — The paper's systematic approach to characterizing performance variability across paradigms could inspire a similar analysis section in our thesis: characterize quality/energy variability across our 8 configs and 3 datasets before presenting the router.

### Limitations (Where the Paper Diverges from Our Needs)

- **No quality modeling** — RAGO explicitly states RAGSchema "is not an abstraction for quality." Our thesis requires quality-aware routing, which RAGO does not address.
- **Datacenter scale** — RAGO assumes 16-32 servers with 64-128 XPUs. Our deployment is single-node with one GPU, making system-level scheduling less relevant.
- **No query-adaptive behavior** — RAGO optimizes a fixed schedule per RAGSchema; it does not dynamically change the RAG pipeline per query (which is exactly what our router does).

---

## Useful References from the Paper

- **PipeRAG** [Jiang et al., 2024]: Prefetching for iterative retrieval to reduce decode stalls
- **RAGCache** [Jin et al., 2024]: KV-cache caching for retrieved documents
- **CacheBlend** [Yao et al., 2024]: KV-cache of database documents
- **ScaNN** [Guo et al., 2020]: State-of-the-art ANN search library (product quantization)
- **SplitWise** [Patel et al., 2023]: Prefix-decode disaggregation for LLM serving
- **DistServe** [Zhong et al., 2024]: Disaggregated LLM serving
