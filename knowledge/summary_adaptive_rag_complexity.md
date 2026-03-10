# Adaptive-RAG: Learning to Adapt Retrieval-Augmented Large Language Models through Question Complexity

**Paper:** Jeong et al. (NAACL 2024)
**ArXiv:** https://arxiv.org/abs/2403.14403
**Code:** https://github.com/starsuzi/Adaptive-RAG

---

## Core Idea

Adaptive-RAG routes incoming queries to one of three RAG strategies based on predicted query complexity:

| Label | Strategy | When to use |
|-------|----------|-------------|
| A (No retrieval) | `LLM(q)` | Query answerable from parametric knowledge |
| B (Single-step) | `LLM(q, d)` — one retrieval | Moderate complexity, single-hop |
| C (Multi-step) | `LLM(q, d, c)` — iterative retrieval + CoT | Complex multi-hop queries |

A small classifier (T5-Large, 770M params) predicts {A, B, C} for each query. The LLM and retriever remain unchanged — only the orchestration strategy adapts.

---

## Classifier Training (Key Contribution)

No human-labeled query-complexity dataset exists, so they auto-construct labels:

### Strategy 1: Silver labels from model outcomes
- Run all three strategies on each query
- If No-Retrieval answers correctly → label A
- If Single-step correct but No-Retrieval fails → label B
- If only Multi-step correct → label C
- Priority: simpler strategy wins ties

### Strategy 2: Dataset inductive bias (for unlabeled remainders)
- Queries from single-hop datasets (SQuAD, NQ, TriviaQA) → label B
- Queries from multi-hop datasets (HotpotQA, MuSiQue, 2WikiMultiHopQA) → label C

Both strategies combined outperform either alone (Table 6 in paper).

**Training data:** 400 samples/dataset × 6 datasets + silver labels from predicted outcomes.

---

## Key Results

### Averaged across 6 QA datasets (Table 1)

| Method | F1 | Steps | Relative Time |
|--------|-----|-------|---------------|
| No Retrieval | 21.12 | 0.00 | 0.11x |
| Single-step | 44.31 | 1.00 | 1.00x |
| Adaptive Retrieval (Mallen et al.) | 32.24 | 0.50 | 0.56x |
| **Adaptive-RAG (theirs)** | **46.94** | **2.17** | **3.60x** |
| Multi-step (IRCoT) | 48.85 | 4.69 | 8.81x |
| Adaptive-RAG w/ Oracle | 56.28 | 1.28 | 2.11x |

*(FLAN-T5-XL results shown; GPT-3.5 shows similar patterns)*

**Key takeaway:** Adaptive-RAG achieves 96% of Multi-step quality at 41% of the computational cost.

### Classifier efficiency (Table 4)

| Label | Time/Query | % of queries |
|-------|-----------|--------------|
| No (A) | 0.35s | 8.6% |
| One (B) | 3.08s | 53.3% |
| Multi (C) | 27.18s | 38.1% |

### Classifier size sensitivity (Table 7)
- T5-Small (60M), T5-Base (223M), T5-Large (770M) all produce similar QA F1 (45.8–46.9)
- Even tiny classifiers are sufficient

### Classifier accuracy
- Overall: ~54.5%
- Misclassification patterns: C→B (31%), B→C (23%), A→B (47%)
- Despite imperfect classification, routing still improves quality-efficiency tradeoff

---

## Limitations

1. **Classifier accuracy is only ~55%** — significant room for improvement (Oracle achieves 56.28 F1 vs 46.94)
2. **Binary labeling gap:** Silver labels don't cover queries all strategies fail on
3. **Only 3 complexity levels** — no finer-grained routing
4. **BM25 retriever only** — not tested with dense/hybrid retrieval
5. **No energy/cost measurement** — only step count and relative time

---

## Connection to Our Thesis

### Direct Parallels

| Adaptive-RAG | Our Router |
|---|---|
| Routes to {No retrieval, Single-step, Multi-step} | Routes to configs {C0–C7} (8 options) |
| Complexity = query feature | Input = query features + energy + latency |
| Goal: accuracy with fewer steps | Goal: quality with less energy |
| Classifier predicts complexity class | Our model predicts best config |
| T5-Large classifier | TBD classifier |

### What We Can Borrow

1. **Auto-labeling strategy.** Their approach of labeling queries based on "which strategy answered correctly" maps directly to our L1 labeling ("cheapest acceptable config"). We label based on quality outcomes per config, they label based on correctness outcomes per strategy. Same principle.

2. **Classifier size insight.** Even 60M-parameter classifiers work. This supports using a lightweight model for our router, which aligns with the energy-minimization goal — a heavy router would defeat the purpose.

3. **Oracle upper bound analysis.** Their Oracle experiment (perfect classifier) shows the theoretical ceiling. We should report a similar "Oracle Router" that always picks the cheapest acceptable config — this quantifies how much room our learned router has.

4. **Confusion matrix analysis.** Their analysis of misclassification patterns (C→B confusion at 31%) informs debugging. We should analyze: when our router predicts C0 but C7 was needed (quality failure) vs predicts C7 but C0 sufficed (energy waste).

### Key Differences / Where We Go Beyond

1. **Richer routing space.** They have 3 choices; we have 8 configurations (3 binary toggles). Our routing problem is harder but more granular.

2. **Energy as explicit objective.** They measure "relative time" as a proxy for cost. We directly measure energy (Joules) and optimize for it. This is more principled.

3. **Quality definition.** They use EM/F1/Accuracy against ground truth. We use RAGAS (faithfulness + factual_correctness) with thresholds — more realistic for deployment where ground truth is unavailable.

4. **Feature richness.** They only use the query text as classifier input. We can use query features (length, complexity, domain) PLUS retrieval statistics (pre-rerank scores, score gaps) as router input. Our P3 escalation policy uses retrieval scores as quality proxies — this is absent in their work.

5. **Multi-objective optimization.** They implicitly trade accuracy for speed. We explicitly define quality thresholds and minimize energy subject to them — a constrained optimization framing.

### Implications for Thesis Writing

- **Related work positioning:** Adaptive-RAG is the closest prior work to our router. Frame ours as extending Adaptive-RAG from "complexity-based strategy selection" to "quality-energy-aware configuration selection" with richer features and explicit energy measurement.

- **Cite for:** (1) the adaptive RAG paradigm, (2) auto-labeling from model outcomes, (3) lightweight classifier sufficiency, (4) oracle upper bound methodology.

- **Differentiation:** Our work addresses a harder routing problem (8 configs vs 3 strategies), uses energy as a first-class citizen, and leverages retrieval statistics as routing features — none of which Adaptive-RAG considers.
