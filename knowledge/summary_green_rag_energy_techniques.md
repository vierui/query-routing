# On the Effectiveness of Proposed Techniques to Reduce Energy Consumption in RAG Systems

**Authors:** Zhinuan (Otto) Guo, Chushu Gao, Justus Bogner (VU Amsterdam / Software Improvement Group)
**Venue:** ICSE-SEIS 2026, Rio de Janeiro
**ArXiv:** [2601.02522](https://arxiv.org/abs/2601.02522)
**DOI:** 10.1145/3786581.3786932

---

## TL;DR

Controlled experiment evaluating 5 energy-reduction techniques (9 configurations) on a production-like RAG system ("ChatRAG" from SIG). Measures energy (Joules), latency (seconds), and accuracy (%) across 10 trials each. Key finding: **only 2 of 9 configurations reduce energy without harming accuracy** — similarity threshold tuning (T1-0.78) and smaller embeddings (T3-384). Combined, they achieve 46.7% energy reduction with no accuracy loss.

---

## System & Setup

| Component | Tech |
|-----------|------|
| Backend | Spring |
| Embedding | E5-large-v2 (1024 dims) |
| LLM | Llama 3.1 8B Instruct (frozen, on GPU) |
| Vector DB | PostgreSQL 17 + pgvector |
| Energy monitor | Kepler (RAPL for CPU/DRAM, NVML for GPU) |
| Inference server | vLLM on Kubernetes |
| Hardware | RTX 4090 (24GB), i9-14900KF (24 cores), 128GB RAM |

**Dataset:** CRAG benchmark (2,706 questions). Chunked with TokenTextSplitter (window=320 tokens) → 501,916 chunks. 100 warm-up queries per trial.
**Accuracy evaluation:** LLM-as-Judge (DeepSeek-V2). Baseline accuracy = 23.75% (matches CRAG benchmark for Llama 3.1 8B).
**Statistics:** Shapiro-Wilk → t-test with Holm-Bonferroni correction, Cohen's d for effect size.

---

## Techniques & Results

| Technique | Config | Energy Δ | Latency Δ | Accuracy Δ | Verdict |
|-----------|--------|----------|-----------|------------|---------|
| **T1** Similarity threshold | 0.68 | n.s. | n.s. | n.s. | No effect |
| | **0.78** | **−20.7%** | **−24.8%** | **+1.7%** | **Win-win-win** |
| | 0.88 | −51.0% | −42.0% | **−71.3%** | Destroys accuracy |
| **T2** BM25S reranker | on | −32.6% | −20.3% | −11.0% | Accuracy tradeoff |
| **T3** Embedding size | 768 | −20.0% | −28.6% | n.s. | Good |
| | **384** | **−38.1%** | **−50.7%** | **+1.7%** | **Win-win-win** |
| **T4** Indexing | IVFFlat | −59.8% | −77.0% | −32.0% | Accuracy devastated |
| | HNSW | −58.6% | −76.3% | −22.0% | Accuracy devastated |
| **T5** Prefix caching | on | n.s. | n.s. | n.s. | No effect |
| **T1+T3 combo** | 0.78 + 384 | **−46.7%** | improved | n.s. | Best practical combo |

### Key Findings

1. **7/9 configs reduce energy**, but only 2 do so without accuracy loss
2. **T1-0.78 + T3-384 combined** = 46.7% energy reduction, no accuracy harm
3. **T4 indexing** = biggest energy drop (~60%) but unacceptable accuracy loss (22-32%)
4. **T2 BM25S reranker** saves energy (32.6%) but costs 11% accuracy
5. **T5 prefix caching** = useless when queries are dissimilar (avg cosine sim = 0.029)
6. **GPU is the main energy consumer**: techniques that reduce LLM input size (fewer docs passed to generation) have the largest energy impact
7. **Energy ≠ latency**: the relationship is not perfectly linear — latency is not a reliable proxy for energy

### Threshold Insight

The paper identifies that the **optimal similarity threshold shifts when embedding dimensions change**. With T1-0.78 + T3-384, the individual accuracy gains (+1.7% each) disappeared. This means threshold recalibration is needed whenever the embedding model changes.

---

## Connections to Thesis Router Project

### Direct Relevance

This paper is **highly relevant** — it studies the exact energy-quality-latency tradeoff space that our router navigates. Key connections:

#### 1. Energy Cost Ordering Validation

The paper confirms that **techniques reducing LLM input size are the primary energy lever**. In our system (CITI KMS), the analogous mechanisms are:
- **HyDE** (C1,C4,C5,C7): Adds an LLM call → increases energy
- **Reranking** (C2,C4,C6,C7): Filters docs before LLM → reduces LLM input → should reduce energy (like T1/T2 in the paper)
- **Hybrid search** (C3,C5,C6,C7): Changes retrieval set → changes doc count/relevance

The paper's finding that **controlling content size flowing into the LLM is the #1 energy lever** supports our reranking-based configs (C2,C4,C6,C7) as potentially energy-efficient when they successfully filter irrelevant docs.

#### 2. Quality-Energy Tradeoff is Non-Trivial

The paper shows that most energy-saving techniques harm accuracy. This directly validates our router approach: **a static "always use cheapest" policy fails because cheapest isn't always accurate enough**. The router's value proposition is selecting the cheapest *acceptable* config per query — exactly what this paper argues is needed.

#### 3. Threshold Sensitivity

The dramatic accuracy cliff between T1-0.78 (no harm) and T1-0.88 (−71% accuracy) is a cautionary tale. For our quality thresholds (τ_c, τ_f), we should:
- Run sensitivity analysis (already planned)
- Avoid aggressive thresholds that might work on average but fail catastrophically for subsets

#### 4. BM25S Reranker Results

T2 (BM25S reranker) reduced energy 32.6% but cost 11% accuracy. Our system uses cross-encoder reranking (BGE reranker), which is heavier but more accurate. This paper suggests that **lightweight rerankers trade accuracy for speed/energy**, while our cross-encoder reranker may preserve accuracy better but at higher energy cost. Our configs C2/C4/C6/C7 with reranking should be compared on this axis.

#### 5. Combination Effects

T1+T3 combined achieved 46.7% energy reduction (less than sum of individual effects). This **sub-additive combination** warns us that our 8 configs (C0-C7) may not have linearly additive energy costs. The router needs to predict **actual** energy for each combo, not sum individual feature costs.

#### 6. Prefix Caching Irrelevance

T5 failed because queries were too dissimilar. Our KILT queries (NQ, HotpotQA, FEVER) are also diverse, so prefix caching is unlikely to help in our setting either.

### What We Can Cite

- **For motivation:** The paper provides ICSE-level evidence that energy-quality tradeoffs in RAG are real and that naive techniques often fail → justifies our adaptive router approach
- **For related work:** First controlled experiment on green RAG techniques, with statistical rigor (t-tests, effect sizes, multiple comparison correction)
- **For methodology:** Their use of Kepler for energy measurement, warm-up periods, and multiple trials is a good reference for our experimental design
- **For discussion:** Their "golden threshold" concept directly relates to our quality threshold calibration (τ_c, τ_f)

### What They Don't Cover (Our Contribution)

- **Adaptive routing**: They evaluate techniques statically. We route per-query → novel
- **Feature-based prediction**: They don't use query features to decide which technique to apply
- **Multi-dataset evaluation**: Our KILT benchmark (NQ, HotpotQA, FEVER) provides task diversity they lack (single CRAG dataset)
- **Pipeline combinations**: We test all 8 combinations of HyDE × reranking × search_type; they test techniques mostly in isolation
- **RAGAS-based quality**: They use LLM-as-Judge binary (correct/incorrect); we use continuous RAGAS scores (faithfulness, factual_correctness)

---

## Methodological Notes Worth Adopting

1. **10 trials per config** with warm-up + cool-down → reduces measurement noise
2. **Statistical rigor**: Shapiro-Wilk → parametric test, Holm-Bonferroni correction for multiple comparisons, Cohen's d for effect sizes
3. **Energy breakdown by component**: They decompose energy into GPU/CPU/DB → helps identify bottlenecks
4. **Combination experiments**: Testing best techniques together reveals sub-additive effects

---

## BibTeX

```bibtex
@inproceedings{guo2026green_rag_energy,
  author    = {Guo, Zhinuan and Gao, Chushu and Bogner, Justus},
  title     = {On the Effectiveness of Proposed Techniques to Reduce Energy Consumption in {RAG} Systems: A Controlled Experiment},
  booktitle = {ICSE-SEIS '26: Proc. 48th Int. Conf. on Software Engineering},
  year      = {2026},
  address   = {Rio de Janeiro, Brazil},
  doi       = {10.1145/3786581.3786932},
}
```
