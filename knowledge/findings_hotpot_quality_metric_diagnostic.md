# Findings: HotPotQA Quality Metric Diagnostic (Model 27)

**Context:** Script 27 in `src/lkc-llm/scripts/router/models/` extends the KILT diagnostic (model 25) to the full HotPotQA dataset with 11 candidate metrics. 1,200 queries (600 bridge, 600 comparison) x 8 configs = 9,600 sessions.

**Core distinction:** HotPotQA deterministic F1 (ans_f1, sup_f1, joint_f1) is a *dataset evaluation metric*, not a router supervision signal. The literature optimizes correctness; our router optimizes conditional compute under multi-hop uncertainty.

---

## Finding 1: All metrics have near-zero R² from query features

| Metric | R² | MAE |
|--------|-----|-----|
| llm_context_precision_with_reference | +0.119 | 0.348 |
| retrieval_post_score_gap_1_2 | +0.110 | 0.142 |
| retrieval_pre_top1_score | -0.013 | 0.026 |
| ans_f1 | -0.038 | 0.072 |
| factual_correctness | -0.095 | 0.371 |
| faithfulness | -0.115 | 0.204 |
| retrieval_post_top1_score | -0.205 | 0.032 |

**Confirms KILT finding:** query features alone cannot predict quality. The best R² (+0.119 for context_precision) explains <12% of variance. factual_correctness R² = -0.095, consistent with KILT's -0.153.

---

## Finding 2: ICC reveals metric routing potential

| Metric | ICC | Routing interpretation |
|--------|-----|----------------------|
| retrieval_pre_top1_score | 0.008 | Config-driven (structurally tied) |
| retrieval_pre_topk_mean_score | 0.014 | Config-driven (structurally tied) |
| retrieval_pre_score_gap_1_2 | 0.192 | Config-driven (structurally tied) |
| faithfulness | 0.432 | **Best routing potential among quality metrics** |
| factual_correctness | 0.583 | Moderate routing potential |
| context_recall | 0.670 | Limited routing potential |
| sup_f1 | 0.695 | Limited routing potential |
| ans_f1 | 0.825 | Query-dominated |
| joint_f1 | 0.822 | Query-dominated |
| llm_context_precision | 0.878 | Query-dominated |
| retrieval_post_top1_score | 1.000 | Entirely query-driven |
| retrieval_post_score_gap_1_2 | 1.000 | Entirely query-driven |

**Key insight:** ICC quantifies whether config choice matters per-query. Low ICC = configs differ per query = routing has value. But the three lowest-ICC metrics (retrieval_pre_*) are disqualified by structural dependency (Finding 4).

**Per-type breakdown:**
| Metric | Bridge ICC | Comparison ICC |
|--------|-----------|----------------|
| factual_correctness | 0.549 | 0.604 |
| faithfulness | 0.429 | 0.424 |
| context_recall | 0.623 | 0.719 |

Bridge queries show slightly more routing potential (lower ICC) than comparison queries across all metrics.

---

## Finding 3: HotPotQA deterministic metrics are unsuitable for routing

**ans_f1** (ICC = 0.825): Query difficulty dominates. For a given query, ans_f1 barely changes across configs. This makes it a poor supervision signal: the router cannot learn which config to pick because the answer quality is nearly constant.

**sup_f1** (ICC = 0.695): Moderate, but structurally correlated with reranking (r = +0.106). Reranking configs systematically produce higher supporting-fact F1, collapsing 8-class routing to a binary "use reranking or not" decision.

**joint_f1** (ICC = 0.822): Dominated by ans_f1 (cross-correlation r = 0.971). Redundant.

**Why this matters:** The literature uses these metrics to evaluate HotPotQA systems, but evaluation !== supervision. A metric for *ranking systems* (did system A beat system B overall?) is not necessarily a metric for *routing queries* (which config should query q use?). Routing requires per-query config sensitivity, which ans_f1/joint_f1 lack (high ICC).

---

## Finding 4: Structural dependency disqualifies retrieval_pre metrics

| Metric | has_hyde | has_reranking | is_hybrid | Max |r| |
|--------|----------|--------------|-----------|---------|
| retrieval_pre_top1_score | +0.035 | +0.000 | **-0.987** | TIED |
| retrieval_pre_topk_mean_score | +0.051 | -0.000 | **-0.980** | TIED |
| retrieval_pre_score_gap_1_2 | -0.018 | +0.005 | **-0.646** | TIED |
| factual_correctness | -0.009 | +0.034 | -0.006 | 0.034 |
| faithfulness | -0.010 | +0.084 | +0.015 | 0.084 |
| context_recall | -0.013 | +0.068 | -0.012 | 0.068 |

Retrieval_pre scores are nearly deterministic functions of `is_hybrid`. Dense search produces high scores, hybrid produces low scores. The binary prediction accuracy of 100% (Finding 5) is trivially explained: the model learns config type, not query difficulty. Using these as routing targets would collapse routing to "always use dense" or "always use hybrid."

All quality metrics (fc, faithfulness, context_recall, ans_f1, sup_f1) have |r| < 0.11 to any config feature. They genuinely vary by query-config interaction.

---

## Finding 5: Binary prediction confirms structural dependencies

| Metric | Accuracy | Majority baseline | Lift |
|--------|----------|-------------------|------|
| retrieval_pre_top1_score | 1.000 | 0.500 | +0.499 |
| retrieval_pre_topk_mean_score | 0.999 | 0.501 | +0.498 |
| ans_f1 | 0.603 | 0.506 | +0.097 |
| joint_f1 | 0.591 | 0.508 | +0.083 |
| llm_context_precision | 0.614 | 0.555 | +0.059 |
| factual_correctness | 0.542 | 0.547 | **-0.005** |
| faithfulness | 0.627 | 0.667 | **-0.040** |

**factual_correctness binary lift = -0.005:** The model cannot predict pass/fail from query features better than always predicting the majority class. Same story for faithfulness (-0.040). This confirms R² findings: quality is not predictable from pre-execution features.

---

## Finding 6: Cross-metric correlations are low

All pairwise correlations between quality metrics are weak (|r| < 0.26), except:
- `ans_f1 <-> joint_f1`: r = 0.971 (redundant)
- `retrieval_pre_top1 <-> topk_mean`: r = 0.986 (redundant)
- `context_recall <-> llm_context_precision`: r = 0.262 (weak positive)
- `context_recall <-> faithfulness`: r = 0.258 (weak positive)
- `context_recall <-> factual_correctness`: r = 0.245 (weak positive)

**factual_correctness <-> faithfulness:** r = 0.107 (essentially independent). Consistent with KILT finding (r = 0.057). Using both as joint gates creates a strict filter where passing one gives minimal information about passing the other.

---

## Finding 7: Config complementarity and energy ceiling

- **53.4% of queries** have config diversity (some configs pass, some fail at fc >= 0.6)
- 27.1% all-pass, 19.5% all-fail
- **Oracle saves 61.0% energy** vs always-C7

| Baseline | Mean Energy (J) |
|----------|----------------|
| Always C0 | 317.9 |
| Oracle | 696.6 |
| Always C7 | 1786.0 |

Label distribution (cheapest acceptable, fc >= 0.6, faith >= 0.7):
| Config | Count | % |
|--------|-------|---|
| C0 | 354 | 29.5% |
| C3 | 282 | 23.5% |
| C6 | 135 | 11.3% |
| C2 | 133 | 11.1% |
| C1 | 98 | 8.2% |
| C4 | 66 | 5.5% |
| C5 | 65 | 5.4% |
| C7 | 66 | 5.5% |

C0 (baseline) and C3 (hybrid-only) dominate: 53% of queries need no HyDE or reranking.

---

## Finding 8: RAGAS context metrics available but problematic

Unlike KILT (~79% NaN for context metrics), HotPotQA has <0.3% NaN. However:

- **context_recall:** 71.8% saturated at 1.0 (ceiling effect). Most queries get perfect recall regardless of config.
- **llm_context_precision:** 36.8% at floor (0.0). High ICC (0.878) means query difficulty dominates, not config choice.

Neither metric offers useful routing signal despite being available.

---

## Metric Selection Decision

**Primary quality gate: `factual_correctness`**
- ICC = 0.583 (moderate config sensitivity, routing has value)
- No structural dependency (|r| < 0.034 to any config feature)
- Weak but meaningful correlation with context_recall (r = 0.245)
- Standard LLM-as-judge metric, no dataset-specific assumptions

**Secondary quality gate: `faithfulness`**
- ICC = 0.432 (best routing potential among quality metrics)
- Measures hallucination grounding (orthogonal to fc)
- But r = 0.107 with fc: joint gate is strict

**Rejected:**
- `ans_f1`: ICC too high (0.825), configs barely matter
- `sup_f1`: structurally tied to reranking (r = +0.106)
- `joint_f1`: redundant with ans_f1 (r = 0.971)
- `retrieval_pre_*`: structurally tied to is_hybrid
- `retrieval_post_*`: ICC = 1.0, query-only variance
- `llm_context_precision`: ICC = 0.878, query-dominated
- `context_recall`: 71.8% saturated at 1.0

**Threshold defaults:** fc >= 0.6, faithfulness >= 0.7 (threshold sensitivity sweep in `threshold_labels.parquet`, 35 combinations).

---

## Comparison: KILT vs HotPotQA Diagnostics

| Dimension | KILT (model 25) | HotPotQA (model 27) |
|-----------|----------------|---------------------|
| Queries | 750 (3 datasets) | 1,200 (1 dataset) |
| fc ICC | 0.532 | 0.583 |
| fc R² | -0.153 | -0.095 |
| faith ICC | 0.417 | 0.432 |
| Context metrics | ~79% NaN | <0.3% NaN (but saturated) |
| Deterministic metrics | N/A | Available (but high ICC) |
| Routing potential | 61.3% | 53.4% |
| Oracle savings | 60.6% | 61.0% |
| Structural deps | retrieval_pre tied to is_hybrid | Same pattern confirmed |

**Consistent across datasets:** The fundamental finding holds — quality metrics have moderate ICC (~0.4-0.6), R² near zero, and no structural ties. The routing opportunity exists but cannot be accessed from pre-execution features alone.
