# Results Summary
Experiment	Best Policy	Config Acc	Energy vs C0
E7: Cascade V2	RF_S1+RF_S2_V2 λ=1.50	39.7%	+0.14%
E2: GBT Full	RF λ=1.50	39.5%	-0.02%
E7: Cascade V1	RF_S1+LogReg_S2_V1 λ=1.50	39.4%	+0.28%
E3: GBT Probe	RF λ=1.50	38.4%	-0.12%
E1: GBT Minimal	LogReg λ=1.25	38.3%	-0.13%
E6: NN Rich	NN_a0.05_hc λ=1.50	38.3%	-0.16%
Static C0	—	38.2%	0%
E4: GBT Rich Labels	RF λ=1.00	38.0%	-0.36%
E5: NN Energy	NN_a0.20_hc λ=1.50	37.7%	+0.30%
Ref: M140	Utility RF λ=0.75	37.4%	+0.46%
Key Observations
E2 (GBT Full, 23 features) wins at 39.5% — this is the first time we beat Static C0 (38.2%) meaningfully. Full handcrafted features with two separate models + utility scoring outperforms Model 140's per-config approach (37.4%).

E7 (Cascade) provides negligible improvement over E2 (+0.17pp) — the two-stage cascade (Stage 1: query features for search type, Stage 2: retrieval metrics for reranking) does not meaningfully improve routing. Stage 2 reranking classifier with retrieval-only features achieves AUC~0.53 (barely above random). Retrieval quality metrics (top1_score, score_gap, std, diversity) do not predict whether reranking will help.

E7 V1 vs V2: V1 (retrieval only, 5 features) achieves 39.4%, V2 (retrieval + query, 28 features) achieves 39.7%. Query features in Stage 2 recover the same signal as E2's joint classifier. The cascade architecture adds complexity without benefit.

E7 vs E3 (probe): E7 (39.4-39.7%) beats E3 (38.4%) because E7 uses search-type-conditional retrieval features and isolates the reranking decision. But the gain over E2 is negligible, confirming that retrieval metrics are weak predictors for reranking need.

Probe features (E3) don't help — adding C0 retrieval stats actually slightly degrades performance (38.4% vs 39.5%). The signal is already captured by the handcrafted features.

Minimal features (E1) are surprisingly competitive — 38.3% with only 10 features, suggesting the signal is concentrated in a few key features.

Richer labels (E4) don't improve — adding sup_f1 threshold changes the oracle but doesn't make routing easier (38.0% vs 39.5%).

NN underperforms GBT consistently — best NN is 38.3% (E6) vs 39.5% (E2 GBT). With 1,199 samples, tree models win.

Energy penalty (α) in NN loss has small effect — the rerank head accuracy increases with α (0.585 → 0.654) as it learns to predict "no reranking" more often, but this doesn't translate to better config accuracy.

High λ values dominate — best results are at λ=1.25-1.50, meaning strong energy penalty at inference is important. The router prefers cheap configs unless quality difference is large.

All experiment scripts are in 8-routing/ and results CSVs are saved alongside them.

---
# E7: Two-Stage Cascade Router — Plan & Results

## Motivation
Query features are weak predictors (R² near zero, |r| < 0.10). The expensive decision is reranking (+33% energy). Hypothesis: observing actual retrieval quality before deciding on reranking provides stronger signal than query features alone.

## Architecture
```
Query → [Stage 1: query features] → decide dense/hybrid
                    ↓
         Run retrieval with chosen search type
                    ↓
         Observe retrieval_pre_* metrics
                    ↓
      [Stage 2: retrieval metrics] → decide reranking
                    ↓
         Final config: {C0, C2, C3, C6}
```

Stage 2 features are conditioned on Stage 1's OOF predictions:
- If Stage 1 predicts dense → use C0's retrieval_pre_*
- If Stage 1 predicts hybrid → use C3's retrieval_pre_*

## Key Difference vs E3 (Probe)
E3 adds C0 retrieval stats to a simultaneous classifier predicting both decisions. E7 isolates reranking as a conditional Stage 2 and uses retrieval from the predicted search type.

## Variants
- V1: Stage 2 uses retrieval features only (5 features)
- V2: Stage 2 uses retrieval + query features (28 features)

## Results
Best E7 policies:
- RF_S1+RF_S2_V2 λ=1.50 → 39.70% config_acc (V2)
- RF_S1+LogReg_S2_V1 λ=1.50 → 39.45% config_acc (V1)
- RF_S1+RF_S2_V1 λ=1.50 → 39.20% config_acc (V1)

Stage 2 binary classifier metrics (5-fold OOF):
- V1 retrieval-only: rerank acc=0.59, AUC=0.53 (LogReg), 0.55 (RF)
- V2 retrieval+query: rerank acc=0.64, AUC=0.58 (RF)

## Conclusion
**Negative result.** E7 V2 beats E2 by only +0.17pp (39.70% vs 39.53%). The cascade architecture adds complexity without meaningful improvement. Retrieval quality metrics (top1_score, score_gap, std, source_diversity) have AUC~0.53 for predicting reranking need — barely above random. The reranking benefit depends on query-document semantic match quality, which retrieval scores alone cannot capture.

---
# Analysis: NN Router (Model 145) — Methodology Gaps & Improvement Path Context
(reasons)
The NN router (Model 145) achieves 30.7% config accuracy — underperforming the Utility RF (Model 140) at 37.4% and even the Static C0 baseline at 38.2%. This analysis answers: what's wrong, and what should we build next?

1. Current NN: What It Does and What's Fundamentally Missing
Architecture
2-layer MLP (64→32), shared backbone, two heads: needs_hybrid + needs_reranking
Loss: BCEWithLogitsLoss per head (summed), pos_weight class balancing
Input: PCA(embeddings, 64D) + 8 numeric + 9 boolean + 2 categorical OHE ≈ ~100 dims
5-fold StratifiedKFold, AdamW, early stopping (patience=20)
Three Fundamental Problems
Problem 1: Zero energy awareness in loss.
We are building a router to reduce energy. The loss function treats misrouting to C6 (435J) identically to misrouting to C0 (318J). Backpropagation has no signal that energy matters. This is a design contradiction — the router's purpose is absent from its objective.

Problem 2: Shared backbone forces coupled learning.
The two heads (hybrid, reranking) share a backbone but predict conceptually different decisions. q_has_logical_operator (r=+0.061 for hybrid, r=-0.073 for reranking) pushes the backbone in opposite directions. With 1,199 samples, the shared representation cannot encode this anti-correlation. Two separate models would avoid this interference entirely.

Problem 3: Wrong feature set for the sample size.
~100 input features for 1,199 samples is a 1:12 ratio. The NN has no built-in feature selection — it must learn to ignore irrelevant features via gradient, which is data-hungry. Feature selection first, model second.

2. Unused Features in HotPot — Full Inventory
Available at Decision Time (Before Any Config Runs)
Group	Features	Count	Currently Used?
Text structure	q_len_tokens, q_len_chars, num_sentences, q_np_count, q_content_word_ratio	5	Yes
NER/linguistic	q_ner_count, q_ner_type_diversity, q_has_date_entity, q_has_number_entity, q_has_logical_operator, q_multi_entity	6	Yes
Complexity	constraint_count, reasoning_marker, has_math, has_code, q_is_definition, q_is_list_request	6	Yes
Embedding-derived	q_emb_norm, q_emb_top1_sim_to_centroid, q_emb_top2_sim_to_centroid, q_emb_sim_gap_top1_top2	4	Yes (semantic)
Categorical	q_qword, q_sem_cluster_id	2	Yes
Raw embeddings	BGE-M3 1024D → PCA	64	Yes (PCA)
Available After C0 Retrieval (Free Probe — C0 Is Cheapest)
Feature	Description	Used?
retrieval_pre_top1_score	Best document similarity	No
retrieval_pre_topk_mean_score	Mean top-k similarity	No
retrieval_pre_topk_std_score	Score variance	No
retrieval_pre_score_gap_1_2	Gap between 1st and 2nd doc	No
retrieval_pre_num_unique_sources	Source diversity	No
context_num_docs_in_context	Context window fill	No
context_truncation_ratio	Truncation ratio	No
Note: Probe features add +0.8pp to XGB in Model 141. Marginal but free.

Available Post-Execution (For Label Construction / Auxiliary Targets Only)
Group	Features	Count	Currently Used?
Quality (RAGAS)	factual_correctness, faithfulness, context_precision, context_recall	4	fc + faith for labeling only
Quality (HotpotQA)	ans_f1, ans_p, ans_r, sup_f1, sup_p, sup_r, joint_f1, joint_p, joint_r	9	ans_f1 post-hoc only
Energy	energy_total_j, 5× stage energy, 3× node energy	9	energy_total for labeling
Latency	ttft_ms, total_time_ms	2	No
Tokens	5× token counts	5	No
Key unused quality signals:

sup_f1 — measures whether the system found correct supporting facts. Directly measures retrieval quality, which is exactly what routing changes (dense vs hybrid, with/without reranking).
context_recall — measures how much of the reference answer's evidence was retrieved. Complementary to sup_f1.
joint_f1 — combines answer + supporting fact quality. Most holistic measure.
3. What Backpropagation Learned (Query-Only)
NN_full (embeddings + handcrafted): 30.7% acc
NN_handcrafted (no embeddings): comparable (~30% acc)
Embeddings add almost nothing because PCA(1024→64) discards discriminative dimensions. The backbone learns a 32D mapping from surface query features that two linear heads try to separate. But these heads need opposite feature weightings (logical operators help hybrid, hurt reranking) — the shared 32D bottleneck can't encode both.

With two separate models, each model's backpropagation would find its own optimal feature weighting without interference.

4. Three Improvement Axes
Axis 1: Feature Selection First (Optimal Input Size)
Before any model choice, reduce feature dimensionality to match the 1,199-sample budget:

Approach: Ablation study on feature groups

Minimal set (~10 features): Top-10 by Model 134 importance: q_has_logical_operator, q_emb_sim_gap_top1_top2, q_content_word_ratio, q_multi_entity, q_has_number_entity, q_len_chars, q_ner_count, q_is_definition, q_emb_top2_sim_to_centroid, constraint_count
Full handcrafted (~23 features): All pre-query features
Handcrafted + probe (~30 features): Add C0 retrieval stats
Handcrafted + PCA embeddings (~87 features): Current approach
Minimal + probe (~15 features): Minimal + retrieval stats
Test each with RF/XGB and NN. Expect: smaller feature sets outperform large ones for NN, tree models are more robust to dimensionality.

Axis 2: Two Separate Models (Decouple Decisions)
Instead of shared backbone with two heads, train:

Model A — Search Type Router (dense vs hybrid):

Target: needs_hybrid (binary)
Input: features selected from Axis 1
Key predictive features: q_has_logical_operator (+0.061), q_emb_top2_sim_to_centroid (+0.058), has_code (+0.053)
Model B — Reranking Router (rerank yes/no):

Target: needs_reranking (binary)
Input: features selected from Axis 1 (may differ from Model A)
Key predictive features: q_len_tokens (+0.091), q_has_date_entity (+0.070), q_len_chars (+0.069)
Each model can be NN or GBT — test both. Combine predictions: (hybrid_pred, rerank_pred) → config.

Axis 3: Energy-Aware Training + Richer Quality Labels
3a. Energy in the loss (for NN variant):


loss = BCE(pred, target) + α · energy_regret_penalty
Where energy_regret = energy(predicted_config) - energy(oracle_config), normalized to [0,1]. This makes the NN care about energy during backpropagation.

3b. Energy in the utility (for GBT variant — adopt Model 140's approach):
Per-config pass probability → utility scoring: score(c) = P(pass|q,c) − λ · energy_norm(c)

3c. Richer labeling with sup_f1:
Current: pass if fc ≥ 0.7 AND faith ≥ 0.7
Proposed variants:

Variant A: pass if fc ≥ 0.7 AND faith ≥ 0.7 AND sup_f1 ≥ 0.3
Variant B: pass if fc ≥ 0.7 AND faith ≥ 0.7 AND context_recall ≥ 0.5
Variant C: Composite score: 0.4·fc + 0.3·faith + 0.3·sup_f1 ≥ 0.6
These may produce different oracle labels that better capture retrieval-sensitive routing.

5. Experimental Matrix (What to Build)
Output directory: src/lkc-llm/scripts/experiments/hotpot/8-routing/

Exp	Model Type	Features	Energy Aware	Labels	Purpose
E1	GBT (RF + XGB)	Minimal (10)	Utility (λ sweep)	fc+faith	Feature selection baseline
E2	GBT (RF + XGB)	Full handcrafted (23)	Utility (λ sweep)	fc+faith	Compare to E1
E3	GBT (RF + XGB)	Handcrafted + probe (30)	Utility (λ sweep)	fc+faith	Probe value
E4	GBT (RF + XGB)	Best from E1-E3	Utility (λ sweep)	fc+faith+sup_f1	Richer labels
E5	Two separate NNs	Best from E1-E3	Energy-aware loss	fc+faith	Decoupled NN
E6	Two separate NNs	Best from E1-E3	Energy-aware loss	fc+faith+sup_f1	Best-of-all
E7	Two-stage cascade	S1: query (23), S2: retrieval (5) or retrieval+query (28)	Utility (λ sweep)	fc+faith	Cascade reranking decision
Two separate models in each experiment: one for search_type, one for reranking.

6. Summary
What	Current State	Proposed Fix
Energy in training	Absent	Loss penalty (NN) or utility λ (GBT)
Architecture	Shared backbone, coupled heads	Two separate models
Feature count	~100 (too many for N=1,199)	Feature selection first (10-30 optimal)
Quality labels	fc + faith only	Add sup_f1, context_recall
Retrieval features	Not used	Add C0 probe stats (free)
Model choice	NN only	GBT baseline + NN comparison
The path forward: feature selection → two separate models → energy-aware training → richer labels. GBT first (fast iteration), NN as comparison/improvement.