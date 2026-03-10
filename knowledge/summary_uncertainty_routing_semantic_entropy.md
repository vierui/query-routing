# Leveraging Uncertainty Estimation for Efficient LLM Routing

**Paper:** arXiv:2502.11021
**Authors:** Tuo Zhang, Asal Mehradfar, Dimitrios Dimitriadis, Salman Avestimehr (USC, Amazon AI)
**Published:** February 2025

---

## Core Contribution

This paper proposes a **Confidence-Driven LLM Router** that uses **Semantic Entropy (SE)** as the routing signal instead of human preference data or accuracy labels. The key insight: model confidence (measured via SE) is a better indicator of when to route to stronger/weaker models than binary accuracy or subjective human preferences.

---

## Problem Statement

LLM routing in edge-cloud environments faces a tradeoff:
- **Weak model (edge):** Lower cost, lower quality
- **Strong model (cloud):** Higher cost, higher quality

Existing approaches have limitations:
1. **Human preference data (RouteLLM):** Subjective, inconsistent, expensive to collect, doesn't scale well
2. **Accuracy-based routing (TO-Router):** Binary (correct/wrong), ignores confidence

**Key finding:** More human preference data doesn't improve routing (Figure 1 shows performance *degrades* with more data on GSM8K).

---

## Technical Approach

### Semantic Entropy (SE)

SE measures uncertainty at the meaning level, not token level:
1. Generate multiple responses from LLM
2. Cluster responses by semantic equivalence (using bidirectional entailment with DeBERTa-large)
3. Compute entropy over cluster probabilities

```
SE(x) = -1/|C| * Σ log p(C_i | x)
```

**Low SE = High confidence** (responses converge semantically)
**High SE = Low confidence** (responses diverge)

### Training Process

**Phase 1: Data Preparation**
- Use factual QA datasets (Natural QA, Trivia QA, PopQA, MAWPS)
- ~12,247 samples total
- Compute SE for both strong (GPT-4) and weak (Mixtral-8x7B) models

**Phase 2: Preference Construction**
- Compare SE scores between models
- Use normalized difference with threshold τ:

```
δ_SE(x) = |SE_strong(x) - SE_weak(x)| / SE_strong(x)

Winner = argmin SE  if δ_SE > τ
       = Tie        otherwise
```

**Phase 3: Router Training**
- Format: {prompt, model_a, model_b, response_a, response_b, winner}
- Train classifier on query embeddings
- Architectures tested: kNN, MLP, Matrix Factorization, Similarity-Weighted Ranking

---

## Evaluation Metrics

### Cost Metric: CPT (Call-Performance Threshold)
- **CPT(x%)** = minimum % of queries routed to strong model to achieve x% of quality improvement over weak model
- **Lower is better** (achieve same quality with fewer expensive calls)

### Quality Metric: LLM-as-a-Judge
- Use GPT-o1 to rate responses on correctness and reasoning precision
- Score = (wins / total) × 100

---

## Results Summary

### System Cost (Table 1)

| Dataset | Metric | Random | TO-Router | RouteLLM | **Confidence Router** |
|---------|--------|--------|-----------|----------|----------------------|
| MT-Bench | CPT(50%) | 51.3 | 49-60 | 55-56 | **27.3** |
| MT-Bench | CPT(80%) | 78.6 | 87-90 | 78-84 | **55.6** |
| GSM8K | CPT(50%) | 48.8 | 48-51 | 46-49 | **41.9** |
| MMLU | CPT(50%) | 50.0 | 44-44 | 47-59 | **37.9** |

**Key result:** Confidence Router achieves 50% performance with only 27-42% strong model calls vs 45-60% for baselines.

### Response Quality (Table 2 - GSM8K)

| Metric | TO-Router | RouteLLM | **Confidence Router** |
|--------|-----------|----------|----------------------|
| CPT(50%) | 78.88 | 79.72 | **79.95** |
| CPT(80%) | 85.97 | 88.88 | **89.21** |

**Key result:** Better response quality (LLM-judge scores) at same accuracy thresholds.

### Actual Cost (USD on MT-Bench, CPT 80%)
- Random: $4.06
- TO-Router: $3.88
- RouteLLM: $4.04
- **Confidence Router: $3.74**

---

## Why It Works

1. **Confidence captures reliability beyond accuracy:** Two models may both answer correctly, but one with higher confidence is more reliable
2. **SE is objective:** No human annotation noise
3. **SE is task-agnostic:** Works across QA, math, reasoning without task-specific tuning
4. **SE-based ties are meaningful:** When both models are equally confident, prefer cheaper one

---

## Limitations (from paper)

1. **Text-only:** No multi-modal extension yet
2. **Router overhead not analyzed:** Doesn't measure computational cost of routing architectures themselves
3. **SE computation cost:** Requires multiple generations + entailment checks (not addressed)

---

## Connection to CITI KMS Thesis

### Relevance: HIGH

The thesis router problem is structurally similar but with key differences:

| Aspect | This Paper | CITI KMS Thesis |
|--------|------------|-----------------|
| **Decision** | Which LLM (weak vs strong) | Which RAG config (C0-C7) |
| **Models** | 2 choices | 8 configurations |
| **Signal** | Semantic entropy | RAGAS metrics (faithfulness, factual_correctness) |
| **Training data** | 12K QA samples | 750 queries × 8 configs |
| **Cost metric** | API cost | Energy (Joules) |

### Applicable Ideas

#### 1. Uncertainty as Routing Signal

**Current thesis approach:** Label configs as "acceptable" using RAGAS thresholds (τ_c, τ_f), then pick cheapest acceptable.

**Insight from paper:** Instead of binary acceptable/not, measure *confidence* in retrieval or generation:
- Use retrieval score confidence (already available: `retrieval_stats_pre.top1_score`, `score_gap_1_2`)
- Low confidence → escalate to more expensive config
- High confidence → use cheap config

This aligns with the P3 escalation policy in `cosmic-doodling-lake.md` but provides theoretical grounding.

#### 2. Tie Tolerance

The paper's normalized SE difference with threshold τ:
```
δ_SE(x) = |SE_strong(x) - SE_weak(x)| / SE_strong(x)
```

Maps directly to thesis O3 optimization:
```python
if abs(quality(q,c1) - quality(q,c2)) < ε:
    prefer cheaper config
```

The paper validates this approach empirically.

#### 3. Router Architecture Comparison

The paper tests 4 architectures (kNN, MLP, MF, SW). Currently thesis uses:
- LogisticRegression
- RandomForest
- XGBoost

**Consider adding:** kNN router (simple, interpretable, good baseline in paper).

#### 4. Evaluation Metric: LLM-as-Judge

The paper uses GPT-o1 to evaluate response quality beyond accuracy. This could supplement RAGAS:
- RAGAS metrics are LLM-based but formulaic
- LLM-as-Judge provides holistic quality assessment
- Could use for threshold calibration or as additional quality signal

### Concrete Implementation Ideas

#### Idea A: Retrieval Confidence Router

Adapt SE concept to retrieval:
```python
def compute_retrieval_entropy(retrieval_stats):
    """
    High entropy = retrieved docs are semantically diverse (low confidence)
    Low entropy = retrieved docs cluster tightly (high confidence)
    """
    scores = [d.score for d in retrieval_stats.docs]
    # Normalize to probabilities
    probs = softmax(scores)
    entropy = -sum(p * log(p) for p in probs if p > 0)
    return entropy
```

Route based on this:
- Low entropy → C0 (baseline)
- High entropy → escalate (add reranking, HyDE)

#### Idea B: Config Confidence Difference

Analogous to their `δ_SE`, compute for RAGAS:
```python
def normalized_quality_diff(q, c1, c2):
    q1 = quality(q, c1)
    q2 = quality(q, c2)
    if q1 == 0: return float('inf')
    return abs(q1 - q2) / q1

# If diff < τ, prefer cheaper config
```

#### Idea C: Generate Multiple Answers Per Config

Currently: 1 answer per (query, config) pair.

Paper approach: Generate N answers, cluster by semantic similarity, compute entropy.

**For thesis:** Generate 3-5 answers per config, measure answer consistency. Configs with lower answer entropy are more reliable.

This is expensive but could be done on a subset for analysis.

### What NOT to Apply

1. **Bradley-Terry model:** Designed for pairwise model comparison, less relevant for 8-config routing
2. **Matrix factorization:** Assumes large user-item style matrix, not applicable to 750 queries
3. **Training dataset size:** Paper uses 12K samples; thesis has 750 queries. The 8-class problem remains data-limited regardless of method

---

## Key Takeaways for Thesis

1. **Confidence > Binary Labels:** The paper validates that uncertainty-based routing outperforms accuracy-based routing. This supports using retrieval confidence (already captured) as a routing signal.

2. **Tie Handling Matters:** The threshold τ for tie tolerance is crucial. Paper uses τ for SE difference; thesis should calibrate ε for RAGAS tolerance.

3. **Preference-Based Training Can Fail:** More data doesn't help if the signal is noisy (Figure 1). This explains why thesis 8-class accuracy is near-random with 750 samples.

4. **Simple Routers Work:** kNN achieves competitive results. Don't over-engineer the router architecture—focus on the labeling/signal.

5. **Cost-Performance Tradeoff Curves:** The CPT metric is a good way to evaluate routers. Thesis equivalent: "% configs routed to expensive pipelines to achieve X% quality pass rate."

---

## References

- Semantic Entropy: Kuhn et al. (2023) - ICLR
- RouteLLM: Ong et al. (2024) - arXiv:2406.18665
- TO-Router: Stripelis et al. (2024) - EMNLP
- FrugalGPT: Chen et al. (2023) - arXiv:2305.05176
- Dataset available: https://huggingface.co/datasets/AsalMehradfar/uncertainty_0.1
