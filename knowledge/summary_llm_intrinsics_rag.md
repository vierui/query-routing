# A Library of LLM Intrinsics for Retrieval-Augmented Generation

**Paper:** Danilevsky et al. (IBM Research), April 2025
**ArXiv:** 2504.11704
**Venue:** ICLR 2025 format (IBM internal publication)

---

## Core Idea

The paper introduces **LLM Intrinsics** — modular, well-defined API capabilities for RAG pipelines, implemented as LoRA adapters on IBM Granite 3.3 8b Instruct. The key insight is treating each RAG pipeline component (query rewriting, reranking, hallucination detection, etc.) as a standardized, composable building block with stable input/output interfaces, analogous to compiler intrinsics.

## The 8 Intrinsics

### Pre-Retrieval
| Intrinsic | Input | Output | Implementation |
|-----------|-------|--------|----------------|
| **Query Rewrite (QR)** | Multi-turn conversation | Standalone version of last query | LoRA adapter |
| **Query Expansion (QE)** | Multi-turn conversation | Array of query variants | Software-based (5 strategies combined) |

### Pre-Generation
| Intrinsic | Input | Output | Implementation |
|-----------|-------|--------|----------------|
| **Context Relevance (CR)** | Conversation + 1 passage | relevant / partially relevant / irrelevant | LoRA adapter |
| **Answerability Determination (AD)** | Conversation + passages | answerable / unanswerable | LoRA adapter |
| **Passage Reranking (PRR)** | Conversation + passages | Reranked passage list | Software-based (tournament pairwise) |
| **Uncertainty Quantification (UQ)** | Conversation (± passages) | Certainty % (5%-95%, 10% steps) | LoRA adapter |

### Post-Generation
| Intrinsic | Input | Output | Implementation |
|-----------|-------|--------|----------------|
| **Hallucination Detection (HD)** | Conversation + response + passages | Per-sentence hallucination risk | LoRA adapter |
| **Citation Generation (CG)** | Conversation + response + passages | Per-sentence citations from passages | LoRA adapter |

## Key Results

### Query Rewrite
- **+9 pp Recall@20** overall vs. no-rewrite baseline on MT-RAG
- **+22 pp Recall@20** on non-standalone queries
- LoRA rewrites match or exceed human gold rewrites
- Downstream: +8 pp RAGAS Faithfulness, +4 pp RAD-Bench

### Query Expansion
- Combines 5 strategies: original query, QR LoRA, answer sampling, backward generation, synonymic rewrite
- **Recall@50 = 87%** vs. 84% for best single-query method (QR LoRA)
- Particularly effective for vague/underspecified queries

### Context Relevance
- LoRA beats Llama-3.3-70B, Granite Guardian, and base Granite across all benchmarks
- Precision on relevant labels: 0.92-1.00 on most benchmarks
- Recall on irrelevant labels: 0.35-1.00 (significant improvement over baselines)

### Answerability Determination
- Weighted F1 = 90 on MT-RAG (multi-turn), 75 on SQUAD (single-turn)
- **Joint Answerability-Faithfulness Score (JAFS):** LoRA achieves 66 vs. 49 for base Granite — 17 pp lift
- Key trade-off: better at refusing unanswerable queries, slightly lower answerable recall

### Passage Reranking
- Tournament-style pairwise comparison using LLM prompts
- <10 passages: all-pairs comparison ranked by win count
- ≥10 passages: bracket tournament (advancing winners)
- Improves NDCG@10 on most BEIR tasks (nq: 0.516 → 0.586, hotpotqa: 0.629 → 0.652)

### Uncertainty Quantification
- Average ECE = 0.064 (vs. 0.20 for base model) across MMLU tasks
- Post-answer MAE ~0.37, Pre-answer MAE ~0.85 (on 0-9 integer scale)
- Suggested downstream use: model routing if certainty below threshold

### Hallucination Detection
- F1 = 68.6 on RAGTruth QA (comparable to fine-tuned Llama-2-13B at 68.2)
- Far better precision (68.1) than prompted GPT-4-turbo (33.2)

### Citation Generation
- Matches Llama-3.1-70B and Mixtral-8x22B on passage-level citation (ALCE: F1 ~60)
- **Massively outperforms** Llama-70B on span-level citation (LongBench-Cite: avg F1 68.6 vs. 42.0)

## Composite Intrinsics: QR + AD

The paper demonstrates composing QR and AD intrinsics with careful evaluation:

| Flow | F1_Unanswerable | F1_Answerable | RAGAS-F | JAFS |
|------|-----------------|---------------|---------|------|
| None | 17 | 77 | 74 | 49 |
| QR only | 10 | 83 | 76 | 56 |
| AD only | 69 | 81 | 66 | 66 |
| QR+AD | 51 | 82 | 68 | 66 |

**Key finding:** RAGAS-F alone is misleading — AD appears to "hurt" faithfulness (74→66), but JAFS shows it helps overall (49→66) by correctly refusing unanswerable queries. This highlights the need for composite metrics.

---

## Relevance to Thesis (CITI KMS Router)

### Direct Parallels

The thesis RAG pipeline configs (C0-C7) map directly to this paper's composable intrinsics concept:

| Thesis Config | Paper Equivalent |
|---------------|------------------|
| HyDE (C1, C4, C5, C7) | Query Expansion / Query Rewrite concept |
| Reranking (C2, C4, C6, C7) | Passage Reranking (PRR) intrinsic |
| Hybrid search (C3, C5, C6, C7) | Not directly covered (BM25+dense is infrastructure-level) |

### Ideas Worth Exploring

1. **Uncertainty Quantification as a router signal.** The UQ intrinsic produces calibrated certainty scores *before* generating an answer (Scenario 2). This is exactly the kind of "quality proxy" the thesis router needs. Instead of or in addition to retrieval score, a pre-answer certainty score could inform the escalation policy P3.

2. **Answerability as a gating signal.** The AD intrinsic could serve as a binary gate: if a query is deemed unanswerable with the current config's retrieved passages, escalate to a more expensive config. This aligns with the thesis's escalation policy design.

3. **JAFS metric for router evaluation.** The Joint Answerability-Faithfulness Score from the paper is relevant to the thesis's quality definition (Q4). It combines "correctness when answering" with "correctly refusing when unanswerable" — a more complete picture than faithfulness alone. Consider adapting JAFS for the thesis's policy evaluation.

4. **Composite interaction effects.** The paper shows that QR+AD is not simply additive — QR improves retrieval which changes what AD sees, leading to unexpected F1_Unanswerable drops (69→51 when adding QR). The thesis should similarly analyze whether HyDE + Reranking interactions are additive or exhibit interference. This is empirically testable from the existing 6000-session data.

5. **Context Relevance as cheap quality filter.** The CR intrinsic classifies passages as relevant/irrelevant before generation. A lightweight version of this could serve as a quality proxy in the router — if most retrieved passages are irrelevant, escalate to a config with reranking.

6. **LoRA-based intrinsics are cheap.** All LoRA adapters are on an 8B model, suggesting that adding quality estimation (UQ, AD, CR) to the pipeline costs relatively little compared to a full generation. This supports the thesis's energy-aware routing — the cost of "checking" quality before committing to an expensive config may be worthwhile.

### What This Paper Validates in the Thesis Approach

- **Modular pipeline components are composable but not trivially so.** The paper's careful composite evaluation confirms that you cannot assume additive benefits — exactly the lesson the thesis needs for its 8-config space.
- **RAGAS Faithfulness alone is insufficient.** The paper explicitly shows RAGAS-F is misleading without answerability context. The thesis's Q4 definition (factual_correctness AND faithfulness) is better but could further benefit from answerability consideration.
- **Pre-generation signals predict quality.** Both UQ (certainty) and AD (answerability) produce useful predictions before generating the answer. This supports the thesis's P3 escalation policy using retrieval scores as pre-generation quality proxies.

### Citable Claims

- Query rewriting improves Recall@20 by 9-22 pp depending on query standalone status (Tables 1-3)
- Passage reranking using pairwise LLM comparison improves NDCG@10 on most BEIR tasks (Table in Section 6)
- Composite RAG flows require joint evaluation metrics (JAFS), not individual metrics in isolation (Section 9)
- Uncertainty quantification achieves ECE = 0.064 vs. 0.20 for base model (Section 7)
