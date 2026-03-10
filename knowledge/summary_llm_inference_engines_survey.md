# Survey: Inference Engines for Large Language Models — Optimization and Efficiency

**Paper:** Park et al., "A Survey on Inference Engines for Large Language Models: Perspectives on Optimization and Efficiency" (2025)
**arXiv:** [2505.01658v3](https://arxiv.org/abs/2505.01658v3)
**Venue:** ACM TIST (submitted)
**Scope:** Comprehensive review of 25 open-source and commercial LLM inference engines

---

## Paper Overview

This survey systematically evaluates 25 LLM inference engines (13 new compared to prior surveys) along six dimensions: ease-of-use, ease-of-deployment, general-purpose support, scalability, throughput-awareness, and latency-awareness. The paper maps each engine to the optimization techniques it implements (batching, parallelism, compression, caching, attention optimization, speculative decoding, structured outputs) and includes empirical benchmarks on H100, A6000, and edge (Jetson) hardware.

---

## Key Inference Metrics

| Metric | Definition | Optimization Techniques |
|--------|-----------|------------------------|
| **TTFT** (Time-to-First-Token) | Time to generate first token | Batching, kernel fusion, prompt caching, speculative decoding |
| **TBT** (Time-Between-Tokens) | Inter-token latency | KV caching, kernel fusion, attention optimization, quantization |
| **End-to-end latency** | Total request → complete response | Batching, KV caching, pruning, speculative decoding, FlashAttention |
| **Throughput** | Tokens processed per unit time | Batching, prefill optimization, parallelism (TP/PP), quantization |

**Latency formula:** `Latency = TTFT + (TBT × number_of_tokens)`

---

## Engine Classification (by hardware scope)

### Single-Node, Heterogeneous Devices
Ollama, llama.cpp, MAX, MLC LLM, PowerInfer, TGI

### Single-Node, Homogeneous Devices
Unsloth, llama2.c, bitnet.cpp, OpenLLM, LightLLM, NanoFlow, vAttention, Sarathi-Serve, Friendli Inference

### Multi-Node, Heterogeneous Devices
**vLLM**, DeepSpeed-FastGen, SGLang, LitGPT, LMDeploy, Fireworks AI, Together Inference

### Multi-Node, Homogeneous Devices
TensorRT-LLM, DistServe, GroqCloud

---

## vLLM Deep Dive (our inference engine)

**Characteristics rated by the survey:**
- General-Purpose: **High** — GPUs, TPUs, AWS Inferentia
- Ease-of-Deploy: **High** — Docker/pip, but distributed config manual
- Ease-of-Use: **High** — OpenAI-compatible endpoints
- Latency-Aware: **Medium** — FlashAttention-3, PagedAttention
- Throughput-Aware: **High** — AsyncLLM scheduling, ZeroMQ multiprocessing
- Scalability: **High** — Built-in tensor parallelism, multi-GPU/node

**Key vLLM features:**
- **PagedAttention:** Non-contiguous KV cache storage, prevents memory fragmentation
- **Cascade inference:** Shared prefix detection → stores common KV cache in GPU shared memory → eliminates redundant prefix computation
- **FlashAttention-3** support
- **ZeroMQ-based multiprocessing** API server overlaps AsyncLLM and API layer
- Supports continuous batching, chunked-prefills, data parallelism, FSDP, expert parallelism, tensor parallelism, pipeline parallelism
- Quantization support: AWQ, AutoAWQ, bitsandbytes, DeepSpeed, GPTQ, LLM Compressor, Marlin
- Sparsity: Block sparsity, MoE, N:M sparsity
- Structured outputs: LM Format Enforcer, OpenAI, Outlines, XGrammar

---

## Optimization Techniques Taxonomy

### 1. Batch Optimization
- **Dynamic batching:** Group requests arriving within time window
- **Continuous batching (Orca):** Insert/remove requests mid-generation → no padding waste
- **Nano-batching (NanoFlow):** Sub-batch level interleaving to overlap prefill/decode/communication
- **Chunked-prefills (Sarathi):** Split long prefills into chunks, schedule with decode

### 2. Parallelism
- Data Parallelism, FSDP, Expert Parallelism, Tensor Parallelism, Pipeline Parallelism

### 3. Compression
- **Quantization:** PTQ, QAT, AQLM, SmoothQuant, KV Cache Quantization, GPTQ, Marlin, MXFP4
- **Pruning:** Wanda, token pruning (LazyLLM), post-training pruning
- **Sparsity:** Structured, dynamic, kernel-level, block, N:M, MoE, contextual

### 4. Caching
- **Prompt caching:** Store full prompt KV for reuse
- **Prefix caching:** Share KV of common prefix across requests
- **KV caching:** Store K,V across decode steps

### 5. Attention Optimization
- **PagedAttention** (vLLM): Non-contiguous KV cache blocks
- **FlashAttention** (1/2/3): I/O-aware tiling, minimize HBM access
- **RadixAttention** (SGLang): Radix tree for KV cache reuse
- **FlexAttention:** Programmable attention patterns
- **FireAttention** (Fireworks): MQA optimization

### 6. Sampling Optimization
- **Speculative decoding:** EAGLE, Medusa, ReDrafter — draft model proposes, main model verifies

### 7. Structured Outputs
- FSM, CFG, Outlines, XGrammar, LM Format Enforcer

---

## Empirical Evaluation Highlights

**Setup:** GuideLLM benchmarking tool, OpenAI API-compatible interface, 13 engines tested

### Server Performance (H100 × 8)
- **TTFT ranking (Llama-2-7B, 1024 prompt):** TensorRT-LLM (133ms) > TGI (186ms) > LMDeploy (290ms) > vLLM (320ms)
- **TBT ranking:** TensorRT-LLM consistently best (aggressive kernel/cache optimization on H100)
- **Throughput (req/s, concurrency 64):** TensorRT-LLM (3.68) > TGI (2.37) > LMDeploy (2.57) > vLLM (2.00)
- A6000 engines typically show 1.5-3× longer TTFT than H100

### Key Findings
1. TensorRT-LLM is fastest on NVIDIA hardware but harder to deploy (docker-only, medium install difficulty)
2. vLLM offers best balance of ease-of-use, ecosystem support, and performance
3. SGLang excels in structured generation and KV cache reuse scenarios
4. Default configurations vary significantly across engines — fair comparison requires standardized settings
5. Some engines fail on specific GPU architectures (e.g., vAttention lacks H100 kernels for some models)

---

## Energy-Related Insights

The paper identifies energy as an emerging concern:
- **Perf/$, Perf/W, Joule/request** listed as KPI targets for modern inference engines
- LLM inference needs "simultaneous optimization of Perf/$, Perf/W, and SLO"
- **DVFS** (Dynamic Voltage and Frequency Scaling) is effective for LLM inference due to repetitive decode structure
- Quantization reduces both memory and energy (lower precision → fewer memory accesses → less energy)
- MoE models "reduce inference latency, cost, and energy use" by activating only top-k experts
- Phase-aware partitioning and adaptive quantization optimize across heterogeneous hardware

---

## Future Directions (relevant to thesis)

### Inference Engine Selection Based on Application Needs
- "Fixed decoding strategies are insufficient" — need QoS-guided decoding policies
- Application-specific requirements (latency vs throughput) should drive engine and optimization selection

### Complex Logical Reasoning
- CoT increases decode tokens → quasi-linear FLOPs and memory growth
- Solutions: sparse KV caching, phase splitting (prefill vs decode on different devices)

### Application-Specific Decoding
- "Because applications differ in their priorities among accuracy, latency, and cost, fixed decoding strategies are insufficient to consistently ensure quality across domains, motivating QoS-guided decoding policies"

---

## Relevance to Thesis

### Direct Connections

1. **Router as inference-time optimization:**
   The survey confirms that "no single optimization can cover every scenario" and that "the selection and design of LLM inference engines should be based on a balance between application requirements and system constraints." Our RAG router does exactly this at the pipeline configuration level — selecting HyDE, reranking, and search type based on query characteristics.

2. **Energy optimization is recognized but under-explored:**
   The survey identifies Perf/W and Joule/request as KPI targets but notes most engines focus on latency/throughput only. Our thesis fills this gap by making energy a first-class routing objective alongside quality.

3. **vLLM as our engine is well-positioned:**
   Rated High on general-purpose, ease-of-use, throughput, and scalability. Medium on latency. This aligns with our deployment — vLLM gives us a solid, well-supported foundation. The survey validates our infrastructure choice.

4. **Optimization techniques map to our configs:**
   - C0 (baseline) = dense search, no extras
   - C1-C7 progressively add HyDE (extra LLM call → more energy), reranking (cross-encoder), hybrid search (BM25 + dense)
   - Each config effectively changes the inference workload characteristics (more tokens, more compute steps)

5. **QoS-guided decoding policies:**
   The paper advocates for "QoS-guided decoding policies that adapt search and verification budgets to SLOs and cost." Our router is exactly such a policy — adapting the RAG pipeline configuration to each query's needs.

6. **Quantization as energy lever:**
   While we don't currently modify quantization per-query, the survey's finding that quantization reduces energy could inform future work where the router also selects precision level.

### Potential Inspirations

1. **GuideLLM for benchmarking:** We could use GuideLLM to systematically benchmark our vLLM setup under different concurrency/token-length combinations, providing the throughput-latency curve for our specific deployment.

2. **Cascade inference for shared prefixes:** If many queries share a common system prompt or context prefix, vLLM's cascade inference could reduce energy. Our router could detect prefix-shareable batches.

3. **The paper's multi-axis evaluation framework** (ease-of-use, latency-aware, throughput-aware, etc.) is a good model for how we evaluate our own RAG configurations.

4. **Disaggregated inference** (separating prefill and decode phases across different hardware) is an architectural direction that could further reduce energy if we route compute-heavy configs to more efficient hardware.

### For Thesis Writing

This survey is a strong reference for:
- **Background/Related Work:** Justifying vLLM as our inference engine choice, explaining inference optimization landscape
- **Energy section:** Citing the gap between performance-focused optimization and energy-aware optimization
- **Router motivation:** Supporting the argument that query-adaptive configuration selection is a recognized need
- **Infrastructure description:** Using the survey's terminology and metrics (TTFT, TBT, throughput) consistently

### Key Citations to Include
- Park et al. (2025) for the inference engine survey itself
- Kwon et al. (2023) for vLLM and PagedAttention
- The survey's classification of 25 engines (Table 2) as context for our choice
