# Strategies to Measure Energy Consumption Using RAPL During Workflow Execution on Commodity Clusters

**Authors:** Philipp Thamm, Ulf Leser
**Arxiv:** [2505.09375v2](https://arxiv.org/abs/2505.09375v2)
**Year:** 2025

---

## Paper Summary

### Problem
Measuring energy consumption of scientific workflows running on Kubernetes-managed compute clusters is non-trivial. Intel RAPL (Running Average Power Limit) provides hardware energy counters for CPU and DRAM, but using them in distributed, containerized environments introduces challenges: limited root privileges in containers, multi-node coordination, register overflow handling, and concurrent task attribution.

### RAPL Background
- RAPL measures energy in microjoules (uJ) via Model-Specific Registers (MSRs).
- Available domains: **Package** (CPU cores + cache + I/O controller), **DRAM** (memory), Core, Graphics, Psys (system-level). Availability is CPU-model dependent.
- Counters are 32-38 bit and **overflow** (wrap to zero) every ~30 min to 24 hours depending on workload. No overflow flag is raised — continuous monitoring is required to detect wraparounds.
- Update frequency: ~1 kHz with low overhead.
- RAPL covers ~63% of total server power (up to 79% at high utilization). Missing: disk (2%), network (5%), other (14% — PSU loss, cooling).

### Four Measurement Strategies

| Method | How it works | Key trade-off |
|--------|-------------|--------------|
| **Part of Workflow** | Workflow code creates/deletes signal files; daemon pods read RAPL when signal is present | Misses first/last tasks; requires per-workflow code changes |
| **Shell Script** | External script starts RAPL measurement via kubectl, launches workflow, polls completion, stops measurement | Captures 100% of energy; requires user machine to stay connected |
| **Nextflow Plugin** | Plugin hooks into workflow lifecycle (before first task / after last task) to signal daemon pods | Near-complete capture; easy integration (1 CLI arg); misses startup overhead |
| **Prometheus + IPMI** | Prometheus continuously scrapes RAPL/IPMI counters; query by time range after execution | Always-on; no workflow changes; but adds significant continuous overhead and shows measurement discrepancies |

### Eight Design Criteria
1. No additional software needed
2. Self-contained on cluster
3. Deals with workflow faults
4. Full measurement of all tasks
5. Easy portability across workflows
6. No workflow modifications
7. Low overhead
8. Multi-tenancy (concurrent workflows)

**No method satisfies all 8.** Shell Script scores best overall (6/8, missing self-containment and multi-tenancy). None solve multi-tenancy without heuristics.

### Experimental Results
- Three workflows tested: RNASeq (25 min, 9 tasks), Quantms (2 min, 61 tasks), Rangeland (3 min, 280 tasks).
- Shell script captures 100% of RAPL energy. Plugin misses 0.19–7.08%, task-based misses 0.36–7.67% (worse for short workflows due to startup delay).
- For long workflows (>25 min), all three RAPL methods converge to <0.4% difference.
- Prometheus consistently deviates: -4% for long workflows, +30-36% for short ones. The discrepancy persists across 10s and 30s scraping intervals and remains unexplained.

### Key Findings
1. **Shell script and Nextflow plugin are both effective** — simple to implement (64 and 105 LoC respectively).
2. **Concurrent task energy attribution is unsolved** — when multiple tasks share a node, per-task energy must be approximated via CPU time or similar heuristics.
3. **Prometheus reads differ from direct RAPL reads** — possibly due to different internal aggregation or inclusion of additional components. Not fully understood.
4. **RAPL overflow handling is essential** — counter wraps every ~52 min under mixed load on Xeon Silver 4314.

---

## Relevance to This Thesis

### What We Already Do Well
Our RAG pipeline energy measurement (`src/lkc-llm/app/metrics/cpu.py`, `gpu.py`, `session.py`) already implements several best practices from this paper:

1. **Direct RAPL reading** — We read `/sys/class/powercap/intel-rapl:*/energy_uj` directly rather than going through Prometheus, avoiding the measurement discrepancies the paper documents.
2. **High sampling frequency** — 15 Hz (configurable via `METRICS_SAMPLING_HZ`), well above the overflow detection threshold.
3. **Session-based start/stop** — Similar to the "shell script" approach: measurement starts before the request and stops after, capturing full pipeline energy.
4. **Counter wraparound handling** — `analyze_stage_energy.py` checks for negative deltas (overflow) and handles them.
5. **GPU energy via NVML** — Goes beyond RAPL to include GPU energy, which this paper does not address.

### Gaps / Potential Improvements

1. **Overflow detection robustness**: The paper notes that 32-38 bit RAPL counters overflow every ~30 min to 24 hours. Our current handling treats `delta < 0` as 0, which discards the sample. A more robust approach would compute `max_counter - start + end` to recover the actual energy. For our short RAG requests (~2-10s) this is unlikely to matter, but for batch runs spanning hours, a counter could wrap mid-session.

2. **Idle/baseline power subtraction**: The paper implicitly assumes RAPL captures only the workload's energy. In reality, RAPL reports total system energy including idle consumption. Our analysis currently includes baseline power in the per-config energy numbers. For router training, this means energy differences between configs are valid (idle cancels out), but absolute values overstate actual feature costs. If we ever need absolute marginal energy (e.g., for carbon accounting), we should subtract idle baseline measured on the same hardware.

3. **Multi-tenancy / concurrent requests**: The paper identifies concurrent task attribution as the biggest unsolved challenge. Our setup runs one request at a time per node (sequential batch), so this is not currently an issue. However, if the router were deployed in production with concurrent users, per-request energy would need the CPU-time heuristic the paper suggests. This is worth noting as a deployment limitation.

4. **Missing energy components**: RAPL covers ~63-79% of server energy. Our measurements miss disk I/O, network, and PSU losses. Since our three nodes have different roles (vllm=GPU-heavy, embedding=mixed, milvus=storage-heavy), the missing components may affect nodes differently. The milvus node's disk I/O energy is not captured at all by RAPL.

5. **Prometheus discrepancy as cautionary note**: If we ever consider switching to Prometheus-based energy collection (e.g., for production monitoring), this paper warns that Prometheus IPMI readings can differ by 30-36% from direct RAPL for short operations. Our RAG requests are 2-10 seconds — exactly the regime where Prometheus is least accurate.

### Thesis Writing Connections

The paper provides useful references for the energy measurement methodology section:
- **RAPL accuracy**: cite Jay et al. 2023 (CPU accuracy), Alt et al. 2024 (memory accuracy)
- **RAPL coverage**: cite Lin et al. 2021 (63% of total server power), Barroso et al. 2018 (79% at high util)
- **Side-channel risk**: RAPL access requires root due to Platypus attack (Lipp et al. 2021) — explains why our metrics containers need elevated privileges
- **Energy breakdown**: CPU+DRAM = 63-79%, disk = 2%, network = 5%, other = 14% — useful context for explaining what our measurements capture vs. miss

### For the Router

The paper's finding that **short tasks are hardest to measure accurately** is relevant. Our RAG requests last 2-10 seconds. At 15 Hz sampling, that gives us 30-150 samples per request — adequate for delta computation. But the paper's Prometheus results suggest that any aggregation-based approach (vs. raw counter reads) introduces significant error at this timescale. Our direct-read approach is validated as the right choice.

The paper's energy model discussion also suggests an alternative to measurement: **approximate energy from proxy metrics** (CPU time, token count, etc.). This could be useful for the router at inference time — instead of measuring actual energy (which requires hardware access), predict energy from features already available. Our existing data (energy + token counts + latency) could train such a model.
