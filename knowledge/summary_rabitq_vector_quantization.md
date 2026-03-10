# RaBitQ: Quantizing High-Dimensional Vectors with a Theoretical Error Bound for ANN Search

**Paper:** Jianyang Gao, Cheng Long (Nanyang Technological University)
**Venue:** SIGMOD 2024
**arXiv:** [2405.12497](https://arxiv.org/abs/2405.12497)
**Code:** https://github.com/gaoj0017/RaBitQ

---

## Core Problem

Product Quantization (PQ) and its variants are the dominant methods for approximate nearest neighbor (ANN) search in high-dimensional spaces. Despite empirical success, they provide **no theoretical error bound** on estimated distances. This causes unpredictable failures on certain datasets (e.g., PQ on MSong: >50% average relative error, <60% recall even with re-ranking).

## RaBitQ Method

### Codebook Construction
1. **Normalize** data vectors to unit vectors (subtract centroid, divide by norm).
2. Construct a deterministic codebook of **bi-valued vectors** in {-1/sqrt(D), +1/sqrt(D)}^D (vertices of a hypercube on the unit sphere).
3. Apply a **random orthogonal transformation** P (Johnson-Lindenstrauss type) to the codebook, yielding C_rand = {Px | x in C}.
4. For each data vector, find its nearest codebook vector by inverse-transforming the data vector and taking the sign of each coordinate. This produces a **D-bit string** as the quantization code.

### Distance Estimator
- Instead of naively treating the quantized vector as the data vector (as PQ does, which is **biased**), RaBitQ constructs an **unbiased** estimator:
  - Estimator: `<bar_o, q> / <bar_o, o>` for the inner product `<o, q>`
  - The geometric relationship between o, q, and bar_o is explicitly analyzed.
- **Error bound**: |estimator - true_value| = O(1/sqrt(D)) with high probability.
  - This is **asymptotically optimal** (matches the information-theoretic lower bound for D-bit codes).
  - The error bound enables **parameter-free re-ranking** in ANN search (no tuning needed).

### Efficient Computation
- **Single vector**: Decompose the query into B_q=4 bit planes, compute inner product via bitwise AND + popcount. ~3x faster than PQ's LUT-based approach.
- **Batch**: Seamlessly adopts the same fast SIMD-based implementation (PQx4fs) as PQ. Similar throughput but better accuracy since RaBitQ uses D-bit codes vs PQ's 2D-bit codes.
- Query vector is quantized to 4-bit unsigned integers (B_q=4 suffices; theoretically B_q = Theta(log log D)).

## Key Results

| Aspect | RaBitQ | PQ/OPQ |
|--------|--------|--------|
| Estimator | Unbiased, sharp error bound | Biased, no bound |
| Code length (default) | D bits | 2D bits |
| Accuracy | Better on all tested datasets | Fails on MSong, Word2Vec |
| Re-ranking | Automatic (error-bound-based) | Manual tuning required |
| Parameters | Fixed: epsilon_0=1.9, B_q=4 | Empirical tuning needed |

- On 6 real-world datasets (128-960 dims, 1M-2.3M vectors): consistently better QPS-recall tradeoff than OPQ+IVF and HNSW.
- RaBitQ's maximum relative error ≤40% on all datasets; PQ can reach ~100%.
- Indexing time comparable to PQ (~117s vs 105s on GIST with 32 threads).

## Theoretical Highlights

1. **Unbiasedness** proven via analysis of the joint distribution of projections of the quantized vector onto the data and query directions.
2. The key random variable <bar_o, o> concentrates around ~0.8 for D in [10^2, 10^6].
3. The error term <bar_o, e_1>/<bar_o, o> has zero expectation and sub-Gaussian concentration.
4. Achieves the information-theoretic lower bound from [Andoni et al., FOCS 2017] for D-bit quantization codes.

---

## Relevance to Thesis

### Direct Connection: Milvus Vector Database

The thesis uses **Milvus** as the vector database with:
- **HNSW** index for dense search (COSINE metric, 1024-dim BGE-M3 embeddings)
- **SPARSE_INVERTED_INDEX** for sparse vectors (IP metric)
- Hybrid search with RRF fusion

RaBitQ is currently integrated with **IVF** indexes. The paper explicitly notes that combining RaBitQ with **graph-based indexes (like HNSW)** is left as future work. Since our system uses HNSW, RaBitQ would not be a drop-in replacement but could inform future Milvus index choices. Milvus supports IVF_FLAT, IVF_SQ8, IVF_PQ indexes -- if we switched to IVF+PQ, RaBitQ would be directly relevant as a superior alternative.

### Connection to Router/Energy Optimization

The thesis builds an **energy-aware query router** that selects among 8 RAG configurations (C0-C7) varying HyDE, reranking, and search type (dense vs hybrid). RaBitQ relates in several ways:

1. **Search type dimension (dense vs hybrid)**: RaBitQ improves dense search quality with shorter codes and lower computation. If the dense search component is faster/cheaper with RaBitQ-style quantization, the energy cost of "dense" configurations (C0, C1, C2, C4) could decrease, potentially shifting the router's cost-benefit calculations.

2. **Retrieval quality vs energy tradeoff**: RaBitQ's unbiased distance estimation could improve retrieval precision at the same energy cost. Better retrieval quality means fewer cases where reranking or HyDE are needed to compensate for poor initial retrieval -- potentially making cheaper configurations acceptable more often.

3. **Error bounds for routing decisions**: RaBitQ's theoretical error bounds on distance estimates could be used as a **confidence signal** for the router. If the vector search returns results with tight error bounds, the router could skip expensive reranking. This connects to the "cheapest acceptable" labeling strategy.

### Background/Writing Connection

RaBitQ is a good reference for the **Background chapter** when discussing:
- Vector search fundamentals (ANN, quantization, IVF, HNSW)
- The quality-efficiency tradeoff in retrieval (directly relevant to our dense vs hybrid search type decision)
- Why PQ-based indexes can fail unpredictably (motivates why search type matters as a router feature)

### What We Could Try

1. **Benchmark IVF+RaBitQ vs HNSW** in Milvus for our 1024-dim BGE-M3 embeddings. If Milvus adds RaBitQ support (or via Faiss integration), this could be a lower-energy alternative to HNSW.
2. **Use distance estimation confidence** as a router feature: queries where vector search distances are tightly clustered (hard to distinguish) might benefit more from reranking (C2, C4, C6, C7).
3. **Quantization-aware energy modeling**: the energy cost of vector search depends on the quantization method. RaBitQ's bitwise operations are cheaper than PQ's LUT lookups -- this could factor into stage-level energy attribution.

### Limitations for Our Context

- RaBitQ is designed for **in-memory ANN** with IVF. Our Milvus deployment uses HNSW, and the paper leaves HNSW integration as future work.
- Our vectors are 1024-dimensional (BGE-M3 dense). At this dimensionality, RaBitQ would use 1024-bit codes (~128 bytes per vector), which is quite compact.
- The paper focuses on distance estimation accuracy, not on retrieval quality metrics like NDCG or recall@k that we measure in our experiments.