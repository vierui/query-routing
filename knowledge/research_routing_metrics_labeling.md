# Router Metrics & Labeling Strategies (Literature Research)

## 1. Quality Metrics for Router Labeling

**Consensus: deterministic F1/recall/EM for labeling, LLM-judge for post-deployment validation.**

| Paper | Metric for Labeling | Reasoning |
|-------|---------------------|-----------|
| Adaptive-RAG (Jeong, NAACL 2024) | Exact Match (binary) | Simplest: did cheapest strategy get correct answer? |
| METIS (Ray, SOSP 2025) | F1 score | Continuous, deterministic, free. Best for factoid QA. |
| RouteLLM (Ong, ICLR 2025) | Human preferences + EM | Preference data for ranking, EM for augmentation |
| Homogeneous Tools (Mu, EMNLP 2024) | Text-Matching (~F1) | Continuous regression target per tool-query pair |
| Hybrid LLM (Ding, ICLR 2024) | Quality gap (strong - weak) | Predicts delta; threshold tunable at inference |
| ZOOTER (Lu, NAACL 2024) | Reward model scores | Nuanced quality, needs reward model |

### Our Metric Recommendations (REVISED after model 27 diagnostic)

**Previous recommendation (pre-diagnostic):** use ans_f1 + sup_f1 (deterministic, free).

**Revised recommendation (post-diagnostic):** use `factual_correctness` + `faithfulness` (RAGAS LLM-judge).

**Rationale for revision:** HotPotQA deterministic F1 is a *dataset evaluation metric*, not a router supervision signal. The literature optimizes correctness (did system A beat system B?). Our router optimizes conditional compute under multi-hop uncertainty (which config should query q use?). These are different objectives.

**Empirical evidence (model 27):**
- `ans_f1` ICC = 0.825 → query difficulty dominates, configs barely differ. Useless for routing.
- `sup_f1` ICC = 0.695 → structurally correlated with reranking (r = +0.106). Collapses routing to binary.
- `factual_correctness` ICC = 0.583 → moderate config sensitivity, no structural dependency.
- `faithfulness` ICC = 0.432 → best routing potential among quality metrics.

**Primary quality gate:** `factual_correctness` (fc >= 0.6)
**Secondary quality gate:** `faithfulness` (faith >= 0.7)
**Drop:** `ans_f1`, `sup_f1`, `joint_f1` (high ICC, wrong objective), `llm_context_precision` (0.878 ICC, 36.8% floor), `context_recall` (71.8% saturated at 1.0)

See: `knowledge/findings_hotpot_quality_metric_diagnostic.md` for full analysis.

## 2. Labeling Strategies

### A. "Cheapest Acceptable" (our approach)
```
y(q) = argmin_cost { c : quality(q,c) >= tau }, fallback C7
```
Used by: Adaptive-RAG, Homogeneous Tools (ILP variant)
Pros: Direct cost optimization. Cons: Sensitive to threshold, binary pass/fail.

### B. Per-Config Quality Prediction (regression)
```
Train quality_hat(q, c) = f(query_features) per config
At inference: pick argmin_cost { c : quality_hat(q,c) >= tau }
```
Used by: Homogeneous Tools, METIS
**Key advantage:** Threshold tau tunable at inference without relabeling.

### C. Outcome-Based Silver Labels
```
Label = simplest strategy that gets correct answer
If all fail: dataset heuristic (multi-hop -> C7)
```
Used by: Adaptive-RAG

### D. Preference-Based (Pairwise)
```
Compare config_i vs config_j per query. Train Bradley-Terry.
```
Used by: RouteLLM. O(n^2) pairs = expensive for 8 configs.

### E. Quality Gap Prediction
```
Predict gap(q) = quality(C7,q) - quality(Ci,q). Route to Ci if gap < epsilon.
```
Used by: Hybrid LLM. Continuous target, decoupled threshold.

## 3. Config Discrimination (Our HotPotQA Data)

- **Reranking is the clearest signal**: C2/C4/C6/C7 consistently outperform non-reranking configs
- **HyDE alone sometimes hurts** (C1, C5 <= C0 baseline)
- Per-query variance >> between-config variance -> router must capture query-level interactions
- **Binary decomposition** (needs_reranking? needs_hyde? needs_hybrid?) likely better than 8-class multiclass

## 4. Key Papers to Cite

| Paper | Contribution |
|-------|-------------|
| **METIS** (Ray, SOSP 2025) | Per-query RAG config adaptation using F1. Closest analog to our work. |
| **Adaptive-RAG** (Jeong, NAACL 2024) | Outcome-based silver labeling for RAG routing |
| **Homogeneous Tools** (Mu, EMNLP 2024) | ILP cost-aware routing with per-tool quality prediction |
| **RouteLLM** (Ong, ICLR 2025) | Preference-based router training, threshold mechanism |
| **Hybrid LLM** (Ding, ICLR 2024) | Quality gap prediction for cost-quality tradeoff |
| **SkewRoute** (EMNLP 2025) | Retrieval score skewness as routing feature (training-free) |
| **ARAGOG** (2024) | Ablation: HyDE + reranking most impactful RAG components |
| **Router-R1** (NeurIPS 2025) | RL-trained router with cost reward component |
| **Self-Routing RAG** (2025) | LLM self-decides whether to retrieve |

## 5. Architecture Recommendations

1. Binary decomposition > 8-class multiclass (matches ARAGOG findings)
2. Per-config quality regression (Strategy B) > direct classification (Strategy A) for flexibility
3. Query features only (no retrieval features = no leakage)
4. Label with factual_correctness + faithfulness (not F1 — see revised metric recommendations above)

## 6. Evaluation vs Supervision: A Critical Distinction

The literature conflates two objectives:
- **System evaluation:** "Which RAG pipeline is better overall?" → aggregate F1, EM, accuracy
- **Query-level routing:** "Which config should this specific query use?" → per-query config sensitivity (ICC)

A metric suitable for evaluation (ans_f1: deterministic, standard, comparable) can be unsuitable for routing supervision if configs produce similar scores per query (high ICC). Our diagnostic (model 27) demonstrates this empirically: ans_f1 ICC = 0.825 means 82.5% of variance is between-query, not between-config. The router cannot learn from a signal that barely changes with the treatment.