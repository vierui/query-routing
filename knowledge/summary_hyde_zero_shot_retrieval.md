# HyDE: Precise Zero-Shot Dense Retrieval without Relevance Labels

**Paper:** Gao, Ma, Lin, Callan (ACL 2023)
**ArXiv:** https://arxiv.org/abs/2212.10496
**Code:** https://github.com/texttron/hyde

---

## Core Idea

HyDE decomposes dense retrieval into two steps:
1. **Generation:** An instruction-following LLM (InstructGPT) generates a *hypothetical document* that answers the query. This document is not real and may contain hallucinations, but captures relevance patterns.
2. **Encoding + Retrieval:** An unsupervised contrastive encoder (Contriever) encodes this hypothetical document into a dense vector. The encoder's bottleneck acts as a lossy compressor, filtering out hallucinated details. This vector retrieves real documents from the corpus via inner-product similarity.

Key insight: query-document similarity is never explicitly computed. Instead, retrieval operates in a **document-document embedding space**. The LLM handles relevance modeling (NLG task); the encoder handles grounding to real corpus (NLU task).

## Method Details

### Formalization

Standard dense retrieval: `sim(q, d) = <enc_q(q), enc_d(d)>` requires learning two encoders into the same space where inner product captures relevance. Without relevance labels, this is intractable.

HyDE solution:
- Set `enc_d = f` (unsupervised contrastive encoder, e.g., Contriever)
- Set `g(q, inst)` = InstructLM that generates hypothetical documents given query + instruction
- Query vector = average of N encoded hypothetical documents:
  ```
  v_q = (1/N) * sum(f(d_k))  where d_k ~ g(q, inst)
  ```

### Original Query as Additional Hypothesis

The paper presents a variant (Equation 7) where the **original query is included as an additional hypothesis**:
```
v_q = (1/(N+1)) * [sum(f(d_k)) + f(q)]
```

**However, the paper does not provide explicit ablation results comparing with/without the original query.** The main formulation (Equations 5-6) uses only hypothetical documents. The query-inclusive variant is mentioned as an alternative "also considered."

### Instructions Are Task-Specific

Different prompts for different tasks (all share a similar structure):
- Web search: "Please write a passage to answer the question"
- SciFact: "Please write a scientific paper passage to support/refute the claim"
- FiQA: "Please write a financial article passage to answer the question"
- Mr.TyDi: "Please write a passage in [language] to answer the question in detail"

The authors note that under-specification of instructions can hurt performance (e.g., on FiQA, DBPedia).

## Key Results

### Zero-Shot Performance (no relevance labels)

| Setting | HyDE vs Contriever | HyDE vs BM25 | HyDE vs Supervised |
|---------|-------------------|---------------|-------------------|
| Web Search (DL19) | +16.8 nDCG@10 | +10.7 nDCG@10 | Comparable to Contriever-FT |
| Web Search (DL20) | +15.8 nDCG@10 | +9.9 nDCG@10 | ~10% below Contriever-FT |
| BEIR (6 datasets) | Wins all 6 | Wins 5/6 | Competitive with ANCE, DPR |
| Multilingual (Mr.TyDi) | Wins 3/4 | Wins 3/4 | Below mContriever-FT |

### Effect of LLM Size

| LLM | DL19 nDCG@10 | DL20 nDCG@10 |
|-----|-------------|-------------|
| Contriever (no HyDE) | 44.5 | 42.1 |
| HyDE + Flan-T5 (11B) | 48.9 | 52.9 |
| HyDE + Cohere (52B) | 53.8 | 53.8 |
| HyDE + GPT-3 (175B) | 61.3 | 57.9 |

Larger generative models yield larger improvements. Even the smallest (11B) still helps.

### HyDE with Fine-Tuned Encoder

Less powerful instruction LMs can slightly degrade fine-tuned encoder performance. But InstructGPT further boosts fine-tuned Contriever-FT: 62.1 → 67.4 on DL19. This suggests the LLM captures relevance factors not captured by the fine-tuned encoder.

## On Sending Raw Query Along with Hypothetical Document

**This is the key question for our implementation.**

The paper's stance:
1. **Main formulation** (Eq 5-6): Only hypothetical documents are used for the query vector. The original query is NOT included.
2. **Alternative formulation** (Eq 7): Original query is included as one additional hypothesis in the average. No ablation provided.
3. The paper's implicit recommendation is the **hypothetical-only** approach, as that is the main formulation and all reported results appear to use it.

**Rationale for NOT including the raw query:**
- The whole point of HyDE is to operate in **document-document** embedding space. A raw query is stylistically different from a document and lives in a different region of the embedding space.
- The contrastive encoder was trained on document-document pairs, not query-document pairs. Including a short query in the average could pull the vector away from the relevant document neighborhood.
- The hypothetical document already encodes the query's intent in document form, making the raw query redundant for dense retrieval.

**When including the raw query might help:**
- Very short or ambiguous hypothetical documents where the query provides grounding.
- The paper's Eq 7 suggests the authors considered it viable but not primary.

---

## Connection to Thesis Implementation

### Current Implementation in CITI KMS

From `src/lkc-llm/app/modules/llm/service.py`:

| Config | Dense Vector Source | Sparse Vector Source |
|--------|-------------------|---------------------|
| HyDE + Dense | Hypothetical answer only | N/A |
| HyDE + Hybrid | Hypothetical answer only | Original query |
| No HyDE + Dense | Original query | N/A |
| No HyDE + Hybrid | Original query | Original query |

**Assessment:** The implementation correctly follows the paper's main formulation:
- Dense search with HyDE uses **only the hypothetical document** for the dense vector (not the original query). This matches Eq 5-6.
- In hybrid mode, the sparse (BM25) component still uses the original query's keywords, which is sensible since BM25 operates on lexical matching where the original query terms are more useful than a verbose hypothetical answer.

### Implications for Router

HyDE adds significant cost:
- Extra LLM call for hypothetical document generation (tracked as `query_tokens` + `augm_tokens`)
- This is the main energy/latency tradeoff the router must decide

The paper's conclusion section explicitly mentions routing as a use case:
> "As the dense retriever grows stronger, more queries will be routed to it, with only less common and emerging ones going to HyDE backend."

This validates our router's approach of selectively enabling HyDE per-query.

### Config Space Mapping

Our 8 configs map to HyDE paper concepts:
- C0 (baseline dense): Like Contriever alone
- C1 (HyDE + dense): The paper's main HyDE formulation
- C5 (HyDE + hybrid): HyDE dense vector + BM25 sparse vector (not studied in the paper, which only used dense retrieval)
- C4, C7 (HyDE + reranking): Two-stage pipeline not studied in this paper

The paper only evaluates single-stage dense retrieval. Our hybrid and reranking variants are extensions beyond the paper's scope.
