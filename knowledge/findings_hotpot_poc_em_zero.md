# Finding: HotpotQA PoC EM Metrics Are Zero

**Date:** 2025-02-17
**Source:** poc_quality.py --validate-only (117 sessions, 7 queries x 8 configs)

## Observation

All three exact-match metrics are 0.000 across 117 sessions:
- answer_em = 0.000
- sp_em = 0.000
- joint_em = 0.000

## Root Causes

### answer_em = 0: Answer format mismatch

Our LLM generates full explanatory sentences:
> "According to the document 'Athletics at the 2002 Asian Games', a total of 179 women took part..."

HotpotQA expects short extractive spans:
> "179 women"

`compute_exact_match` compares normalized strings for identity. A 40-word answer never equals a 2-word span.

**How other systems handle this:**
- Extractive QA models (BERT/RoBERTa) select start/end span positions directly
- Generative models use constrained prompts ("answer in 1-5 words")
- SOTA systems: StepChain GraphRAG 66.7 EM, Multi-Agent Reflexion 47 EM, DuetRAG 36.3 EM

**Potential fix:** Add concise-answer prompt instruction during evaluation.

### sp_em = 0: Retrieval cardinality mismatch

System retrieves fixed top-k=5 documents. HotpotQA gold has exactly 2 supporting documents.
SP_EM uses strict set equality: `{5 docs} != {2 docs}` even when gold is a subset of predicted.

Example (C2, reranked):
- Rank 1: Lee Young-sun (score=0.9999) -- gold
- Rank 2: Athletics at 2002 Asian Games (score=0.8471) -- gold
- Rank 3: Zhao Qinggang (score=0.0010) -- noise
- Rank 4: Daniel Stahl (score=0.0010) -- noise
- Rank 5: Luan Zhili (score=0.0008) -- noise

The reranker already knows docs 3-5 are irrelevant (1000x lower scores), but the system includes them anyway.

**How other systems handle this:**
- Distractor setting: 2 gold + 8 distractors provided; system predicts which are gold
- Fullwiki setting: systems use supporting-fact predictors or score-based cutoffs
- No system blindly passes fixed top-k without filtering

**Potential fix:** Reranker score threshold to filter irrelevant docs.

### joint_em = 0: Inherited

`joint_em = answer_em x sp_em = 0 x 0 = 0`

## F1 Metrics (Working Correctly)

- answer_f1 = 0.138 -- token overlap gives partial credit
- sp_f1 = 0.569 -- precision/recall on document titles
- joint_f1 = 0.058

## RAGAS Metrics (Solid)

- faithfulness = 0.922
- context_recall = 0.950
- context_precision = 0.841
- factual_correctness = 0.495

## Decision

Document as architectural findings. The F1 and RAGAS metrics provide the quality signal needed for the router. EM metrics are structurally incompatible with our generative RAG approach without additional post-processing.
