# FrugalGPT: How to Use Large Language Models While Reducing Cost and Improving Performance

**Paper:** Chen, Zaharia, Zou (Stanford, 2023)
**ArXiv:** [2305.05176](https://arxiv.org/abs/2305.05176)
**Core idea:** Instead of always querying the most expensive LLM, use adaptive strategies (prompt adaptation, LLM approximation, LLM cascade) to reduce inference cost while matching or exceeding single-model performance.

---

## Summary

### Problem

LLM API costs vary by up to 100x (e.g., GPT-J at $0.2/10M tokens vs GPT-4 at $30/10M tokens). Using a single expensive model for all queries wastes money because many queries are "easy" and can be answered correctly by cheaper models.

### Three Cost-Reduction Strategies

1. **Prompt adaptation** -- Reduce prompt size to lower per-query cost.
   - *Prompt selection:* Keep only a small subset of in-context examples.
   - *Query concatenation:* Batch multiple queries into one prompt, sharing the prompt cost.

2. **LLM approximation** -- Replace expensive models with cheaper substitutes.
   - *Completion cache:* Store responses locally; for similar future queries, return cached result instead of re-querying.
   - *Model fine-tuning:* Distill expensive LLM outputs into a smaller, cheaper model.

3. **LLM cascade** -- Route queries through a chain of models from cheap to expensive. Stop when a "scoring function" deems the current answer reliable enough.
   - This is the strategy FrugalGPT implements and evaluates.

### LLM Cascade Architecture

The cascade has two core components:

| Component | Role |
|-----------|------|
| **Generation scoring function** g(q, a) | Trained regression model (DistilBERT) that predicts whether a generated answer is correct, given query + answer |
| **LLM router** | Selects which m LLMs to chain and what confidence thresholds τ_i to use at each stage |

**Cascade flow:** For a query q, call LLM_1 (cheapest). If g(q, LLM_1(q)) >= τ_1, return answer. Otherwise call LLM_2, and so on. This is formulated as a constrained optimization:

```
max_{L, τ}  E[reward(a, f_{L_z}(q))]
s.t.        E[cumulative_cost] <= budget
```

Where z is the stopping index (first LLM whose score exceeds its threshold).

**Key insight -- LLM diversity (MPI):** Even cheap LLMs sometimes answer correctly when GPT-4 fails. On HEADLINES, GPT-J/J1-L correctly answered ~6% of queries where GPT-4 was wrong. This diversity is what makes cascading viable.

### Results

| Dataset | Best Individual LLM | Cost Savings by FrugalGPT |
|---------|---------------------|---------------------------|
| HEADLINES | GPT-4 | 98.3% |
| OVERRULING | GPT-4 | 73.3% |
| COQA | GPT-3 | 59.2% |

FrugalGPT can also **improve** accuracy by 1-4% at the same cost, because it aggregates correct answers from diverse LLMs.

### Limitations

- Requires labeled examples for training the scoring function and router.
- Training and test data should come from the same distribution.
- Learning the cascade itself has computational cost (one-time upfront).
- Only evaluated cascade of length 3; longer cascades increase search space.

---

## Connection to the Thesis RAG Router

FrugalGPT's LLM cascade is **architecturally analogous** to the thesis router, but operates at a different level:

| Dimension | FrugalGPT | Thesis Router |
|-----------|-----------|---------------|
| **What varies** | Which LLM API to call | Which RAG pipeline config (C0-C7) to use |
| **Cost metric** | Dollar cost (token pricing) | Energy consumption (Joules) |
| **Quality metric** | Task accuracy (exact match) | Factual correctness + faithfulness (RAGAS) |
| **Routing unit** | Per-query: cascade through LLMs | Per-query: predict single best config |
| **Architecture** | Sequential cascade with early stopping | Direct prediction (classifier) |

### Key Takeaways for the Thesis

1. **The "cheapest acceptable" labeling (L1) aligns with FrugalGPT's philosophy.** FrugalGPT stops at the first LLM whose answer passes a confidence threshold -- this is essentially "cheapest acceptable" applied sequentially. The thesis uses the same principle but predicts the cheapest config directly rather than cascading.

2. **The scoring function concept is transferable.** FrugalGPT trains a DistilBERT to score (query, answer) pairs for reliability. The thesis could similarly train a lightweight classifier on query features to predict quality acceptability -- this maps to the two-stage labeling approach (O4: binary acceptability classifier first, then energy minimization).

3. **LLM diversity = Config diversity.** FrugalGPT's MPI metric (probability that a cheap model is right when the expensive one is wrong) directly applies to RAG configs. Computing MPI between C0-C7 would quantify how much diversity exists across configs and whether routing is theoretically beneficial. If C7 always dominates, routing adds cost without benefit. If C0 sometimes beats C7, routing has room to improve.

4. **The cascade approach (P3) could be tested.** Instead of predicting one config directly, the thesis escalation policy P3 mirrors FrugalGPT's cascade: start with C0, check retrieval confidence, escalate to C2, C4, or C7. FrugalGPT validates that this sequential approach can outperform always-expensive baselines.

5. **Budget-constrained optimization framing.** FrugalGPT frames the problem as maximizing quality subject to a budget constraint. The thesis could adopt this framing: maximize factual_correctness + faithfulness subject to mean energy <= budget. This produces a Pareto frontier of policies, which is exactly the policy evaluation planned (P0, P1, P2, P3).

6. **Prompt cost analogy to HyDE.** FrugalGPT's prompt adaptation (shorter prompts = lower cost) parallels the thesis HyDE toggle: HyDE adds an extra LLM call (cost) that may or may not improve retrieval. The decision of "when is HyDE worth the cost" is a mini-routing problem within the larger config selection.

### Potential Experimental Addition

**Compute MPI (Maximum Performance Improvement) across configs.** For each pair (Ci, Cj), compute the fraction of queries where Ci is acceptable but Cj is not. This produces an 8x8 matrix analogous to FrugalGPT's Figure 3, showing:
- Whether cheap configs (C0, C3) complement expensive ones (C7)
- The theoretical upper bound on routing benefit
- Which config pairs are most complementary

This analysis would strengthen the thesis motivation: "Config diversity exists, therefore routing is beneficial."

---

## Citation

```bibtex
@article{chen2023frugalgpt,
  title={FrugalGPT: How to Use Large Language Models While Reducing Cost and Improving Performance},
  author={Chen, Lingjiao and Zaharia, Matei and Zou, James},
  journal={arXiv preprint arXiv:2305.05176},
  year={2023}
}
```
