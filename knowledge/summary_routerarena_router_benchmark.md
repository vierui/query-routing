# RouterArena: An Open Platform for Comprehensive Comparison of LLM Routers

**Paper:** Lu et al. (Rice University), arXiv 2510.00202 (2025)
**Link:** https://arxiv.org/abs/2510.00202

## Core Contribution

RouterArena is the first open benchmarking platform for systematically comparing LLM routers (both academic and commercial). It provides: (1) a principled evaluation dataset of ~8,400 queries across 9 domains and 44 categories, (2) five evaluation dimensions beyond accuracy/cost, and (3) an automated framework with a live leaderboard.

## Key Components

### Dataset Construction
- **Domain coverage:** Uses Dewey Decimal Classification (DDC) to ensure broad knowledge domain coverage (9 top-level domains, 44 categories).
- **Cognitive skill levels:** Bloom's taxonomy classifies query complexity (Remember → Create), assigned via LLM-as-Judge (DeepSeek-V3.1).
- **Empirical difficulty:** Difficulty defined by how many of 42 models answer correctly: hard (≤4/42), medium (5-19/42), easy (≥20/42). This is a pragmatic, model-anchored definition rather than theoretical.
- **Deduplication:** Cosine-similarity dedup with all-MiniLM-L6-v2.

### Five Evaluation Metrics
1. **Query-answer Accuracy** — proportion of correctly answered queries.
2. **Query-answer Cost** — actual inference cost using real API pricing.
3. **Routing Optimality** — three sub-metrics:
   - Optimal Selection Ratio: how often the cheapest correct model is picked.
   - Optimal Accuracy Ratio: achieved accuracy / best-possible accuracy.
   - Optimal Cost Ratio: actual cost / optimal (cheapest-correct) cost.
4. **Routing Robustness** — consistency under input perturbations (paraphrase, typos, synonyms, grammar changes).
5. **Routing Latency** — overhead introduced by the routing decision itself.

### Arena Score
Combines accuracy and cost via **weighted harmonic mean**:
```
C_i = (log2(c_max) - log2(c_i)) / (log2(c_max) - log2(c_min))   # normalized cost
S_i = (1 + β) * A_i * C_i / (β * A_i + C_i)                      # arena score
```
Default β=0.1 (emphasizes accuracy 10:1 over cost). Adjustable per user needs.

## Routers Evaluated (12 total)

### Commercial
- **GPT-5** (internal routing within OpenAI family)
- **Not Diamond** (60+ models)
- **Azure Model Router** (OpenAI models only)

### Academic/Open-Source
- **RouteLLM** — binary (strong vs. weak), preference-trained
- **CARROT** — cost-accuracy tradeoff optimization
- **RouterDC** — dual contrastive learning
- **GraphRouter** — GNN-based routing
- **IRT-Router (MIRT-BERT, NIRT-BERT)** — item response theory
- **Universal Router** — K-means clustering
- **vLLM Semantic Router** — ModernBERT category classification
- **KNN / MLP baselines** — trained on RouterBench

## Key Findings

1. **No router dominates all metrics.** Commercial routers achieve higher accuracy but at much higher cost. GPT-5 ranks only #7 overall due to restricted model pool.
2. **All routers fall short of oracle.** None simultaneously achieves low cost and high accuracy; they over-rely on expensive models.
3. **Current routers are inefficient at recognizing when cheap models suffice.** The "cheapest correct model" is rarely selected — the biggest gap is in the optimal selection ratio.
4. **Robustness is uniformly low.** BERT-based routers are sensitive to surface perturbations; commercial routers also show low robustness.
5. **Latency varies widely.** Embedding API-dependent routers (vLLM-SR, RouteLLM) have significantly higher latency. Others maintain <100ms.
6. **Difficulty-aware routing is an open opportunity.** Most routers do not allocate budget proportionally to query difficulty. Some (GPT-5, Azure) do; most show flat cost across difficulty levels.
7. **CARROT and vLLM-SR achieve ~35% cost savings with <2% accuracy loss** — the best efficiency-accuracy tradeoff among evaluated routers.

## Relevance to Our Thesis

### Direct Connections

1. **Evaluation framework for our router.** RouterArena provides a concrete template for how to evaluate our RAG config router. Their five-dimensional evaluation (accuracy, cost, optimality, robustness, latency) maps directly to our needs:
   - **Accuracy** → our factual_correctness / ans_f1
   - **Cost** → our energy consumption (Joules) instead of USD
   - **Optimality** → "cheapest acceptable config" is exactly our labeling strategy
   - **Robustness** → we haven't tested this yet, but perturbation testing would strengthen our evaluation
   - **Latency** → router inference overhead vs. pipeline savings

2. **Arena Score formula is adaptable.** Their weighted harmonic mean (accuracy vs. cost) could be adapted for our energy-quality tradeoff:
   ```
   S = (1 + β) * Quality * EnergySavings / (β * Quality + EnergySavings)
   ```
   This gives us a single scalar to rank router variants, which is cleaner than our current multi-metric comparison.

3. **Optimality metrics are directly applicable.** Their "Optimal Selection Ratio" (picking the cheapest correct config) aligns perfectly with our oracle analysis (61% energy savings). Their "Optimal Cost Ratio" (actual/optimal cost) is a good way to express how close our router gets to the oracle.

4. **Empirical difficulty definition.** Their approach (difficulty = how many models get it right) could be used for our configs: difficulty = how many configs produce an acceptable answer. This is related to our existing analysis of "53.4% of queries benefit from routing."

5. **Key finding validates our approach.** The paper confirms that "current routers are inefficient at recognizing when cheaper models suffice" — our entire thesis motivation. We route between RAG configurations rather than LLMs, but the economic argument is identical.

### Differences from Our Work

| Aspect | RouterArena | Our Thesis |
|--------|-------------|------------|
| Routes between | Different LLMs | Different RAG configs (same LLM) |
| Cost metric | USD (API pricing) | Energy (Joules, measured) |
| Model pool | 42 diverse LLMs | 8 RAG configurations |
| Dataset | 8,400 general queries | HotpotQA + KILT (domain-specific) |
| Accuracy metric | Exact match (binary) | factual_correctness + faithfulness |
| Scope | Benchmarking platform | End-to-end system with router |

### Ideas to Borrow

1. **Deferral curves** — Plot accuracy vs. energy as we increase budget (allowing more expensive configs). This is analogous to their Figure 3.
2. **Normalized comparison** — Normalize our router's quality and energy to C7 (all-enabled), showing how much we save relative to "always use the best."
3. **Robustness testing** — Test our router with paraphrased queries to measure consistency. Simple and adds credibility.
4. **Difficulty-stratified results** — Report router performance separately for easy/medium/hard queries (where difficulty = number of configs that produce acceptable answers).

### Papers Referenced Worth Checking
- **Router-R1** (RL-trained router with cost reward) — already in our bibliography
- **CARROT** (cost-accuracy tradeoff) — relevant routing strategy
- **IRT-Router** (item response theory) — novel approach modeling query-model interaction
- **vLLM Semantic Router** (ModernBERT classification) — lightweight, practical