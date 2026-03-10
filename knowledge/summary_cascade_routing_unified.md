# A Unified Approach to Routing and Cascading for LLMs

**Paper:** Dekoninck, Baader, Vechev (ETH Zurich) — ICML 2025
**ArXiv:** [2410.10347](https://arxiv.org/abs/2410.10347)
**Code:** https://github.com/eth-sri/cascade-routing

---

## Summary

This paper formalizes LLM model selection (routing and cascading) as linear optimization problems and proves optimality guarantees. It then introduces **cascade routing**, a unified framework that generalizes both paradigms and consistently outperforms them (up to +14% on SWE-Bench, +8% on RouterBench).

### Core Concepts

**Routing:** A function `s: query → probability distribution over models` that selects the best model per query. The optimal router maximizes the cost-quality tradeoff:

```
τ_i(x, λ) = q̂_i(x) - λ * ĉ_i(x)
```

where `λ` controls the quality-cost balance. For each query, select the model with the highest tradeoff score. The optimal strategy is a convex combination of two deterministic strategies (cheapest-best and most-expensive-best), controlled by a parameter `γ ∈ [0,1]`.

**Cascading:** Reinterpreted as sequential routing over "supermodels" (sequences of models). At each step j, decide whether to stop or run the next model by routing between supermodels `M_{1:j-1}, ..., M_{1:k}`. Key insight: the quality of a supermodel equals the *expected max* over its constituent models (accounting for uncertainty), not just the best model's quality.

**Cascade Routing:** Generalizes both — at each step, route between *all possible* supermodels (not just the prefix chain). This allows skipping models, running them out of order, and re-routing after seeing outputs. Provably optimal. Exponential supermodel space is managed via "negative marginal gain" pruning.

### Key Findings

1. **Quality estimation is the critical factor:**
   - **Ex-ante quality estimation** (predicting quality *before* running a model) → essential for routing
   - **Post-hoc quality estimation** (evaluating quality *after* running a model) → essential for cascading
   - Without good quality estimates, model selection strategies provide minimal benefit

2. **Cascading is NOT about model size variety:** The paper disproves the common belief that cascading requires models of varying sizes. What matters is accurate post-hoc quality estimation.

3. **Threshold cascading is suboptimal:** Prior work (FrugalGPT etc.) uses threshold-based cascading which is optimal only under restrictive conditions: constant costs, fixed ex-ante quality for future models, and supermodel quality equals last model quality.

4. **Results on RouterBench (simulated noise):**
   | Setting | Cascade Routing vs Routing | vs Baseline Cascade |
   |---------|---------------------------|---------------------|
   | Low noise, 11 models | +4% | +2.8% |
   | Med noise, 5 models | +1.9% | +3.3% |
   | High noise, 3 models | +1.4% | +0.7% |

5. **Results on real-world benchmarks:**
   - SWE-Bench (good post-hoc estimation): +14% over baseline cascade
   - Math+Code (good ex-ante estimation): +1% over routing
   - Classification/Open-form (poor estimation): marginal gains (~1%)

### Quality Estimation Details

- Quality estimators are logistic regression models trained on features like: query length, dataset source, model log-probabilities, token counts, agreement between models
- Cost estimators use: query token count, average response length, API pricing
- Separate estimators are trained for each combination of (target model, previously computed models)

### Hyperparameter Optimization

- `λ` (tradeoff parameter): found via binary search on validation set
- `γ` (convex combination weight): derived from cost budget constraint
- For cascading: `λ_1, ..., λ_k` (one per step) optimized via hyperparameter search
- Validation set: ~5% of data (2000 samples on RouterBench)

---

## Relevance to Thesis (RAG Configuration Router)

### Direct Parallels

| Paper Concept | Thesis Equivalent |
|---------------|-------------------|
| Models `m_1, ..., m_k` | RAG configs `C0, ..., C7` |
| Quality `q_i(x)` | RAGAS scores (factual_correctness, faithfulness) |
| Cost `c_i(x)` | Energy consumption per config |
| Routing strategy `s(x)` | Router predicting best config |
| Ex-ante quality estimation | Predicting config quality from query features |
| Post-hoc quality estimation | Evaluating answer quality after RAG execution |
| Budget `B` | Energy budget constraint |
| Tradeoff `τ_i(x, λ) = q̂_i(x) - λ * ĉ_i(x)` | Quality-energy tradeoff in labeling (L4 regret minimization) |

### Key Takeaways for the Thesis

1. **The routing formulation matches our L4 (regret-minimization) labeling approach.** The paper's `τ_i(x, λ) = q̂_i(x) - λ * ĉ_i(x)` is essentially what L4 does: `J(q,c) = quality(q,c) - λ * energy(q,c)`. This gives theoretical grounding to that labeling choice.

2. **Our L1 (cheapest acceptable) is a special case.** L1 is equivalent to setting a hard quality threshold and then minimizing cost — this corresponds to the threshold cascading approach the paper shows is suboptimal. The paper's framework suggests using a soft tradeoff (λ-based) instead.

3. **Policy P3 (escalation) IS cascading.** Our planned escalation policy (start C0, escalate based on retrieval scores) is exactly the cascading paradigm. The paper proves our escalation approach is suboptimal compared to cascade routing (which can skip configs and route freely).

4. **Quality estimation quality determines whether routing helps.** Since our RAGAS evaluations are LLM-based and noisy, our scenario is closer to the "high noise" regime where gains are marginal (~1%). This paper reinforces the importance of:
   - Running RAGAS on all 6000 sessions (more data → better quality estimates)
   - Using retrieval scores as additional quality estimation features
   - Cross-validating threshold stability

5. **The paper validates our two-stage approach (O4).** Their cascading uses post-hoc quality estimation (did this answer pass?) followed by cost optimization — exactly our "filter acceptable, then minimize energy" design.

### What We Could Adopt

1. **λ-based tradeoff instead of hard thresholds:** Instead of fixed `τ_c, τ_f`, use a continuous tradeoff `score = quality - λ * energy` and tune λ via binary search on validation data. This is more principled than our current threshold approach.

2. **Quality estimation as features:** Train a logistic regression model per config that predicts quality from query features (length, dataset, complexity). Use this as the ex-ante quality estimator `q̂_i(x)`.

3. **Post-hoc quality proxies:** If we ever build a live system, we could use retrieval scores, answer confidence, and answer length as post-hoc quality proxies to decide whether to re-run with a different config (cascade routing).

4. **AUC evaluation metric:** Instead of single-point accuracy, evaluate our router across different energy budgets and report AUC over the quality-energy curve. This gives a more complete picture.

5. **Probabilistic routing:** The paper shows deterministic routing is suboptimal. For borderline queries, our router could output a probability distribution over configs rather than a single prediction.

### What Does NOT Apply

- **Model ordering for cascading:** Our configs are not naturally ordered by cost (C3 hybrid may be cheaper than C1 HyDE). Cascade routing handles this since it routes to any supermodel.
- **Supermodel quality = max over constituents:** We run one config per query, not multiple configs sequentially. Our "supermodel" concept doesn't directly apply unless we consider re-running with different configs.
- **Exponential supermodel space:** With 8 configs this would be 256 supermodels — manageable but not our scenario since we predict a single config.

### Implications for Thesis Writing

This paper is a strong **related work** reference for:
- Section on model/config selection strategies (routing vs cascading)
- Theoretical justification of quality-cost tradeoff optimization
- The importance of quality estimation accuracy

**Cite as:** Dekoninck et al. "A Unified Approach to Routing and Cascading for LLMs" (ICML 2025) — for the theoretical framework connecting routing, cascading, and the centrality of quality estimation.

---

## Connections to Other Summaries

- **[FrugalGPT](summary_frugalgpt_llm_cascade.md):** This paper directly improves upon FrugalGPT's cascading strategy, proving it suboptimal under general conditions.
- **[RouteLLM](summary_routellm_preference_routing.md):** RouteLLM is a routing-only approach; this paper shows cascade routing strictly dominates routing.
- **[Uncertainty Routing](summary_uncertainty_routing_semantic_entropy.md):** Semantic entropy is a post-hoc quality estimator — the paper confirms such estimators are critical for cascading.
