# UniRoute: Universal Model Routing for Efficient LLM Inference

**Paper:** Jitkrittum et al. (Google), 2025
**ArXiv:** https://arxiv.org/abs/2502.08773

## Core Contribution

UniRoute addresses **dynamic model routing** - routing queries to LLMs when the pool of available models can change at test time (new models added, old models deprecated). Unlike static routing approaches that require retraining when the model pool changes, UniRoute enables **zero-shot generalization to unseen LLMs**.

## Key Insight: LLM as Feature Vector

The central idea is to represent each LLM as a **feature vector derived from its prediction errors** on a small validation set:

```
φ_LLM(h) = F([𝟙(y_j ≠ h(x_j))]_{j ∈ [N_val]}) ∈ ℝ^K
```

Where:
- Each LLM is characterized by its **correctness pattern** on representative prompts
- Two LLMs are "similar" if they make similar mistakes on similar prompts
- This enables routing to new LLMs without retraining

## The Routing Framework

### Optimal Routing Rule (Theorem)
For budget-constrained routing, the optimal rule is:

```
r*(x, H) = argmin_{m} [𝔼[ℓ(x,y,h^(m))] + λ · c(h^(m))]
```

Route to the model with lowest **cost-adjusted expected loss**.

### UniRoute Instantiation
The error probability is estimated via:

```
γ_uni(x, h) = φ(x)^⊤ φ_LLM(h)
```

Where `φ(x)` is the query embedding and `φ_LLM(h)` is the LLM error vector.

## Two Practical Implementations

### 1. Cluster-Based Router (K-Means)
1. Cluster training prompts into K groups using embeddings
2. Assign validation prompts to clusters
3. Compute **per-cluster error rate** for each LLM
4. Route query to LLM with lowest error on its cluster

```
γ_cluster(x, h) = φ_cluster(x)^⊤ e_h
```

Where:
- `φ_cluster(x) ∈ {0,1}^K` = one-hot cluster membership
- `e_h ∈ [0,1]^K` = per-cluster error rates for LLM h

### 2. Learned Cluster Map
Instead of hard cluster assignment, learn a **soft assignment** via:

```
φ_k(x; θ) ∝ exp(θ_k^⊤ embed(x))
```

Parameters θ are fitted using labels from training LLMs.

## Key Results

| Dataset | Method | Area (50%) ↑ | QNC ↓ |
|---------|--------|--------------|-------|
| EmbedLLM (>30 unseen LLMs) | K-NN | .298 | 46.1% |
| | **UniRoute K-Means** | **.307** | **33.9%** |
| | **UniRoute Learned** | **.308** | **33.2%** |
| RouterBench | K-NN | .328 | 99.7% |
| | **UniRoute K-Means** | **.332** | **99.4%** |

**Key findings:**
- UniRoute outperforms K-NN baseline, especially with small validation sets
- Performance is robust to choice of K (number of clusters)
- Works across datasets: EmbedLLM (112 LLMs), RouterBench (11 LLMs), SPROUT

## Theoretical Guarantees

**Excess Risk Bound (Prop 2):** The quality gap between cluster-based routing and optimal routing is bounded by the maximum discrepancy between per-prompt and per-cluster errors.

## Why This Matters for Dynamic Pools

| Approach | New LLM Arrives | Overhead |
|----------|-----------------|----------|
| MLP Router | Retrain full model | High (gradient updates + deployment) |
| K-NN | Works | Moderate (need all validation predictions) |
| **UniRoute** | Works | **Low (compute K error rates)** |

## Relevance to Thesis

### Architectural Differences

The thesis router routes between **RAG configurations** (C0-C7), not between different LLMs. However, the conceptual framework transfers:

| UniRoute | Thesis Router |
|----------|---------------|
| Pool of LLMs | Pool of RAG configs (C0-C7) |
| LLM error vector | Config quality metrics (factual_correctness, faithfulness) |
| Model cost | Config energy/latency |
| Dynamic LLMs | Static configs (but approach still applies) |

### Applicable Ideas

1. **Cluster-based routing**: The thesis already uses query features (q_sem_cluster_id). UniRoute validates that clustering queries and computing per-cluster performance is theoretically grounded.

2. **Config as feature vector**: Represent each config C_i by its **quality pattern** across query clusters:
   ```python
   config_embed[C_i] = [avg_quality(C_i, cluster_k) for k in range(K)]
   ```

3. **Cost-adjusted routing**: The optimal rule `argmin[error + λ·cost]` directly applies:
   ```python
   # Current thesis approach
   label = argmin(energy) where quality >= threshold

   # UniRoute-inspired alternative
   label = argmin(error_estimate + λ * energy)
   ```
   This provides a smoother trade-off than hard thresholds.

4. **Validation set for config embedding**: Use a held-out validation set to compute per-cluster performance for each config. This is exactly what the thesis already does with cross-validation.

### Potential Improvements for Thesis Router

1. **Replace hard quality thresholds with soft cost-quality trade-off:**
   Instead of `acceptable = (factual_correctness >= τ_c) AND (faithfulness >= τ_f)`, use:
   ```python
   score = predicted_quality + λ * normalized_energy
   route_to = argmin(score)
   ```
   Tune λ to trace quality-cost Pareto frontier.

2. **Per-cluster config performance matrix:**
   ```python
   # Build matrix: configs × clusters
   perf_matrix[config_i, cluster_k] = avg_quality(config_i, queries_in_cluster_k)

   # Route query
   cluster = assign_cluster(query)
   scores = perf_matrix[:, cluster] + λ * energy_costs
   route_to = argmin(scores)
   ```

3. **Learned cluster assignment:**
   Instead of K-means on embeddings, learn the cluster assignment to maximize routing quality on training LLMs (though with fixed configs this may not add much).

### Key Takeaway

UniRoute's theoretical framework validates the thesis's approach of:
- Clustering queries by semantic similarity
- Computing per-cluster performance metrics
- Using cost-adjusted selection

The paper provides **theoretical justification** (Bayes-optimal routing, excess risk bounds) for what the thesis implements empirically.

## Limitations

1. Requires evaluation on validation set for each new model/config
2. K-means clustering may not capture fine-grained query difficulty
3. Learned cluster map needs labeled training data from multiple models
4. Assumes 0-1 loss (exact match); may need adaptation for continuous quality metrics
