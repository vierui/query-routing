# Findings: Quality Metric Diagnostic & Router Prediction Limits

**Context:** Scripts 21–25 in `src/lkc-llm/scripts/router/models/` attempted to build a router that predicts the cheapest acceptable RAG config from pre-execution query features. This document captures what we learned.

**Setup:** 750 queries (NQ/FEVER/HotpotQA, 250 each) × 8 configs (C0–C7, toggling HyDE, reranking, hybrid search) = 6000 sessions. Quality evaluated via RAGAS (factual_correctness, faithfulness) with Qwen2.5-14B-Instruct as judge. 23 query features (linguistic + semantic). Oracle label = cheapest config passing τ_c=0.7, τ_f=0.7.

---

## Finding 1: Pre-execution quality prediction fails (R² ≈ 0)

**What we tried:**
- Script 21: Multiclass classification (8 classes) → ~15% config accuracy
- Script 22: Binary decomposition (predict hyde/reranking/hybrid separately) → similar
- Script 23: MI-based feature filtering → identified informative features, marginal improvement
- Script 24: Per-config quality regression (predict factual_correctness per config) → R² ≈ −0.15

**What it means:** XGBoost, RandomForest, and Ridge regressors cannot predict factual_correctness from query features better than predicting the mean. The signal connecting query properties to answer quality is either absent or too weak relative to noise.

**Why this matters for the router:** A router that selects configs based on predicted quality needs quality to be predictable. Since it isn't, ML-based quality prediction from pre-execution features alone is not a viable routing strategy.

---

## Finding 2: The broken causal chain — retrieval ≠ answer quality

**Setup:** Script 25 computed cross-metric correlations across all 6000 sessions (3000 with reranking metrics).

**Results (Pearson r):**
| | factual_correctness | faithfulness |
|---|---|---|
| retrieval_pre_top1_score | −0.002 | 0.018 |
| retrieval_pre_topk_mean_score | −0.009 | 0.005 |
| retrieval_post_top1_score | 0.142 | 0.057 |
| faithfulness | 0.057 | — |

**What it means:** Retrieval scores do not predict answer quality. The assumed chain `query → retrieval → context → answer quality` is broken: even perfect retrieval prediction wouldn't help predict factual_correctness. The strongest link (post_top1 → fc, r=0.142) explains only 2% of variance.

**Why this matters for the router:** Escalation strategies based on retrieval confidence (P3 policy) may select different configs but have no guarantee of improving answer quality. The quality signal lives downstream of retrieval, in the generation + evaluation steps, where RAGAS noise dominates.

---

## Finding 3: RAGAS metrics are noisy and independent

**Observation:** factual_correctness and faithfulness correlate at r=0.057 — essentially independent. This is surprising since both evaluate answer quality.

**Explanation:**
- Faithfulness measures grounding (answer consistent with retrieved context)
- Factual correctness measures accuracy (answer matches ground truth reference)
- A faithful answer can be factually wrong (correct grounding, wrong documents), and vice versa

**Implication:** Using both as joint quality gates (fc ≥ τ_c AND faith ≥ τ_f) creates a strict filter that may reject good answers. The independence means passing one gives no information about passing the other. This compounds noise: two independent noisy signals produce even noisier labels.

---

## Finding 4: Variance decomposition reveals where routing could work

**Setup:** ICC (Intra-Class Correlation) = between-query variance / total variance. High ICC → queries dominate (configs don't matter). Low ICC → configs differ per query (routing has value).

**Results:**
| Metric | ICC | Interpretation |
|---|---|---|
| factual_correctness | 0.532 | Mixed — about half the variance is between queries, half within |
| faithfulness | 0.417 | Mixed — moderate config influence |
| retrieval_pre_top1_score | 0.009 | Config-driven (dense vs hybrid determines score) |
| retrieval_pre_topk_mean_score | 0.009 | Config-driven |
| retrieval_post_top1_score | 0.875 | Query-driven (reranker normalizes config differences) |
| retrieval_post_score_gap_1_2 | 0.894 | Query-driven |

**What it means:**
- **fc ICC = 0.53:** Configs DO produce different quality for different queries. There IS a routing signal — we just can't access it from pre-execution features.
- **retrieval_pre ICC = 0.009:** Pre-retrieval scores are entirely config-driven (dense vs hybrid). Queries barely influence them. Predicting these is trivial but useless.
- **retrieval_post ICC = 0.88:** After reranking, query difficulty dominates. The reranker collapses config differences.

**Why this matters for the router:** The routing opportunity exists (ICC=0.53 for fc) but requires either runtime observations or fundamentally different predictors than query-surface features.

---

## Finding 5: Routing ceiling is meaningful but bimodal

**Setup:** MPI (Model Performance Indicator) matrix + config diversity analysis across 750 queries.

**Results:**
- **61.3% of queries have config diversity** (at least one config passes, at least one fails at τ_c=0.7)
- 24.5% of queries: all 8 configs pass → routing can save energy but any choice works
- 14.1% of queries: all 8 configs fail → routing can't help
- MPI values uniform at ~0.10–0.15 across all config pairs (moderate, no dominant pair)

**Energy ceiling:**
- Always C0: 397.8 J (cheapest, but many quality failures)
- Oracle: 945.7 J (cheapest acceptable per query)
- Always C7: 2400.9 J (most expensive, highest quality pass rate)
- **Oracle saves 60.6% vs always-C7**

**Distribution of passing configs per query:**
| # configs pass | % queries |
|---|---|
| 0 | 14.1% |
| 1–3 | 19.6% |
| 4–6 | 24.9% |
| 7–8 | 41.3% |

**What it means:** The distribution is bimodal — queries tend to either fail everything or pass most configs. The 19.6% where only 1–3 configs pass are the hardest to route correctly and most impactful. The 24.9% where 4–6 pass offer moderate routing value.

**Why this matters for the router:** A perfect router could save 60.6% energy vs C7. But 41.3% of queries don't need a router (all configs work — just pick cheapest), and 14.1% can't be helped. The router's real value is concentrated on the ~45% of queries with partial config diversity.

---

## Finding 6: Per-dataset patterns are uniform

**Setup:** Repeated ICC and routing potential analysis per dataset (NQ, FEVER, HotpotQA, 250 queries each).

**Results:**
| Dataset | fc ICC | Routing potential | All pass | All fail |
|---|---|---|---|---|
| NQ | 0.550 | 58.4% | 30.0% | 11.6% |
| FEVER | 0.538 | 60.4% | 22.8% | 16.8% |
| HotpotQA | 0.502 | 65.2% | 20.8% | 14.0% |

**What it means:** All three datasets show remarkably similar patterns. HotpotQA has slightly more routing potential (65.2%) and lower all-pass rate (20.8%), consistent with multi-hop queries being harder. But the differences are minor — no dataset is dramatically more or less predictable.

**Why this matters for the router:** Dataset-specific routers are unlikely to help. A unified router is justified. The thesis can present results across all three datasets without needing separate treatment.

---

## Finding 7: The only weakly predictable metric is retrieval_pre_topk_mean_score

**Setup:** Per-config XGBoost regression across all metrics.

**Results (R², higher is better):**
| Metric | R² |
|---|---|
| retrieval_pre_topk_mean_score | +0.118 |
| retrieval_pre_top1_score | −0.021 |
| retrieval_post_score_gap_1_2 | −0.038 |
| retrieval_post_top1_score | −0.099 |
| faithfulness | −0.127 |
| retrieval_pre_score_gap_1_2 | −0.144 |
| factual_correctness | −0.153 |

**Binary classification (predict pass/fail at threshold):**
| Metric | Accuracy | Majority baseline | Lift |
|---|---|---|---|
| retrieval_pre_top1_score | 1.000 | 0.500 | +0.500 |
| retrieval_pre_topk_mean_score | 1.000 | 0.500 | +0.500 |
| retrieval_pre_score_gap_1_2 | 0.767 | 0.730 | +0.037 |
| faithfulness | 0.543 | 0.515 | +0.027 |
| factual_correctness | 0.568 | 0.597 | −0.029 |

**Caveat on perfect binary retrieval prediction:** The 100% accuracy for retrieval_pre scores is trivially explained — it's learning that dense configs produce high scores and hybrid configs produce low scores, not meaningful query-level prediction.

**What it means:** retrieval_pre_topk_mean_score is the only metric with positive R² (+0.118) from query features. But since retrieval scores don't correlate with answer quality (Finding 2), this doesn't help quality-based routing.

---

## Open Questions

1. **Would deterministic metrics (EM, F1) behave differently?** KILT EM and F1 are string-based, no LLM noise. If they correlate with retrieval more than RAGAS metrics do, it would confirm RAGAS noise as the bottleneck. Not yet tested.

2. **Can per-cluster lookup tables bypass the prediction problem?** Instead of predicting quality, compute average quality per (semantic_cluster × config) pair from training data and use lookup. No ML needed. Validated by UniRoute.

3. **Does escalation (P3 policy) work despite Finding 2?** Even though retrieval scores don't correlate with fc, escalation adds more pipeline features (reranking, HyDE) which may improve quality through mechanisms not captured by the retrieval score itself.

---

## Thesis Writing Implications

These findings inform multiple thesis chapters:

**Ch. 5 (Baseline Analysis):** The energy ceiling data (oracle saves 60.6%) and config diversity statistics (61.3% routing potential) establish that adaptive configuration IS worthwhile in principle.

**Ch. 6 (Conditional RAG Controller):** The broken causal chain (Finding 2) and ICC analysis (Finding 4) are the key results. They explain why the controller design cannot rely on pre-execution quality prediction. Present the ICC decomposition as the central diagnostic that motivates runtime observation strategies (escalation, cluster lookup) over pure prediction.

**Ch. 7 (ML Models & Evaluation):** Scripts 21–24 form the negative result progression. Present as: multiclass → binary decomposition → feature selection → per-config regression, each failing to beat baselines. Script 25 provides the diagnostic explanation. This is not a failure narrative — it's a systematic elimination that reveals the problem structure.

**Ch. 8 (Discussion & Limitations):** The RAGAS noise issue (Finding 3: fc and faithfulness are independent at r=0.057) and the metric choice problem are honest limitations. The broken causal chain is a finding that extends beyond this thesis — it suggests RAG quality prediction is fundamentally harder than model routing (where output quality correlates more directly with input complexity).

## findings 8 : HotpotQA does not impose a fixed “max 10 documents” retrieval limit
“HotpotQA does not prescribe a fixed retrieval budget. Following common practice in prior work, we evaluate models using the top-10 retrieved paragraphs unless otherwise stated.”