# When to Reason: Semantic Router for vLLM

**Paper:** Wang et al. (2025). "When to Reason: Semantic Router for vLLM." NeurIPS 2025 Workshop (MLForSys). [arXiv:2510.08731](https://arxiv.org/abs/2510.08731)

**Authors:** Chen Wang (IBM Research), Xunzhuo Liu (Tencent), Yuhan Liu (U. Chicago), Yue Zhu (IBM Research), Xiangxi Mo (UC Berkeley), Junchen Jiang (U. Chicago), Huamin Chen (Red Hat)

**Code:** [github.com/vllm-project/semantic-router](https://github.com/vllm-project/semantic-router)

---

## Problem

Reasoning techniques (CoT, inference-time scaling) improve LLM accuracy but add cost indiscriminately. CoT can increase energy costs by up to 150x while offering little benefit for knowledge-based tasks (Wilhelm et al., 2025). LLMs frequently "overthink" simple queries and "underthink" complex ones (Aggarwal et al., 2025). CoT primarily benefits math and logic tasks, with limited gains elsewhere (Sprague et al., 2024; Wei et al., 2022).

Existing frameworks (LangChain, DSPy) require manual routing configuration. vLLM -- the de facto open-source inference engine -- lacks native semantic routing.

## Approach

**Intent-aware semantic router** that classifies queries and selectively applies reasoning:

1. **Encode** user prompt into semantic embeddings (ModernBERT)
2. **Classify** intent: simple factual query vs. reasoning-intensive task
3. **Route** to appropriate inference pathway:
   - Simple queries -> fast non-reasoning inference
   - Complex queries -> chain-of-thought reasoning
4. **Unify** response output

### Key Design Choice: Feature-Level Routing, Not Model-Level

Unlike FrugalGPT/RouteLLM which select between different models, this router selects between **reasoning modes** of the same model. The routing decision is: "should we enable CoT for this query?"

### Implementation

- **Classifier:** Fine-tuned ModernBERT on MMLU-Pro (~12K samples, 14 domains), Presidio PII (~50K examples), jailbreak datasets
- **Engine:** Rust + Hugging Face Candle (zero-copy tensors, SIMD, high concurrency)
- **Integration:** CGO bindings to Envoy ext_proc filter (cloud-native, Kubernetes-ready)
- **Classification latency:** ~870ms mean on CPU (AMD EPYC), 2.2s p95

## Results (MMLU-Pro, Qwen3-30B-A3B on NVIDIA L4)

| Metric | Semantic Router | Direct vLLM | Delta |
|--------|----------------|-------------|-------|
| Avg. Accuracy | 58.57% | 48.33% | **+10.24pp** |
| Avg. Latency | 13.09s | 24.76s | **-47.1%** |
| Avg. Tokens | 887.5 | 1,722.1 | **-48.5%** |

- Improves accuracy in 11/14 domains (p < 0.01)
- Knowledge-intensive domains (business, economics): **20+ pp accuracy gain**
- Mixed results in reasoning-heavy domains (math, biology)
- Engineering and computer science remain challenging

## Key References from This Paper

- **Wilhelm et al. (2025)** "Beyond Test-Time Compute" -- CoT energy costs up to 150x
- **Aggarwal et al. (2025)** "OptimalThinkingBench" -- overthinking/underthinking analysis
- **Sprague et al. (2024)** "To CoT or Not to CoT?" -- CoT helps mainly on math/symbolic
- **FrugalGPT (Chen et al., 2023)** -- up to 98% cost reduction via model cascade
- **RouteLLM (Ong et al., 2025)** -- preference-data-trained model router
- **ModernBERT (Warner et al., 2024)** -- fast bidirectional encoder with RoPE/FlashAttention

---

## Relevance to Thesis

### Structural Parallel

Our thesis router and vLLM Semantic Router share the same fundamental insight: **not every query needs the full pipeline**. Both systems:

1. Classify queries pre-execution based on semantic features
2. Route to lighter or heavier processing based on predicted need
3. Aim to reduce cost (energy/latency/tokens) while preserving quality

### Key Differences

| Dimension | vLLM Semantic Router | Our Thesis Router |
|-----------|---------------------|-------------------|
| **Routing target** | Reasoning mode (CoT on/off) | RAG features (HyDE, reranking, hybrid search) |
| **Number of configs** | 2 (reason vs. no-reason) | 8 (C0-C7, binary feature combinations) |
| **Classifier** | Fine-tuned ModernBERT | LogReg, RF, rules on 23 hand-crafted features |
| **Quality gap** | 10+ pp between modes | 2-4% between configs (much smaller) |
| **Cost gap** | ~2x (tokens/latency) | ~6.5x (energy: C7 vs C0) |
| **Evaluation** | MMLU-Pro (14 domains) | HotpotQA + KILT (multi-hop QA) |
| **Metric** | Accuracy, latency, tokens | Energy (J/request), factual_correctness, faithfulness |

### What We Can Learn

1. **Binary routing works.** Their simplest formulation (reason vs. no-reason) already achieves strong results. Our binary decomposition approach (Strategy A) aligns with this -- simpler routing decisions outperform complex multi-class ones.

2. **Domain-dependent effectiveness.** Their router excels in knowledge domains but struggles in reasoning-heavy ones. Our findings mirror this: config sensitivity varies by query type, and some queries are structurally indifferent to config choice (ICC analysis).

3. **Quality gap determines ceiling.** Their 10+ pp quality gap between modes gives the router meaningful signal to exploit. Our 2-4% gap between configs is the structural reason our router ceiling is lower (~52% accuracy). This is not a model failure -- it's a signal-to-noise problem.

4. **ModernBERT as classifier.** They use fine-tuned ModernBERT for intent classification. We use hand-crafted features + classical ML. A fine-tuned encoder approach could be a viable variant for our router, though the small quality gap might not justify the complexity.

5. **Framing for thesis discussion.** This paper provides excellent framing for our Discussion chapter:
   - We can position our work as "feature-level routing" vs. their "reasoning-level routing"
   - Both address the same inefficiency (always-on expensive features) at different system layers
   - Their larger quality gap explains why model-level and reasoning-level routing papers report higher router accuracy than our feature-level routing

6. **Energy angle absent.** Their paper measures latency and tokens but not energy (J). Our thesis fills this gap -- energy measurement at the component level adds a dimension they don't cover.

### Citable Claims for Thesis

- "CoT can increase energy costs by up to 150x while offering little benefit for knowledge-based tasks" (Wilhelm et al. via this paper) -- supports our motivation for conditional feature activation
- "LLMs frequently overthink simple queries and underthink complex ones" (Aggarwal et al.) -- analogous to our finding that always-C7 wastes energy on simple queries
- Their +10.24pp / -47.1% latency / -48.5% tokens result as a reference point for what routing can achieve when quality gaps are large

### Complementary Papers in the Ecosystem

- **"Category-Aware Semantic Caching"** ([2510.26835](https://arxiv.org/abs/2510.26835)) -- extends routing with caching, potentially relevant for our session-aware features
- **RouteLLM** (already summarized in `summary_routellm_preference_routing.md`)
- **FrugalGPT** (already summarized in `summary_frugalgpt_llm_cascade.md`)