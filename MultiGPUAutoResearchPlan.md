# Plan: Autoresearch for Inference Serving Optimization

## Core Concept

Autoresearch works by having an AI agent **iteratively modify a single file** (`train.py`), run a time-boxed experiment, measure a metric, and keep/discard changes. We adapt this pattern: instead of optimizing a model's architecture to minimize `val_bpb`, the agent optimizes **inference serving configurations** to minimize latency.

---

## 1. Architecture Mapping (autoresearch → inference optimization)

| autoresearch                | Our system                                           |
| --------------------------- | ---------------------------------------------------- |
| `train.py` (modifiable)     | `serve_config.py` — all serving knobs in one file    |
| `prepare.py` (read-only)    | `benchmark.py` — fixed evaluation harness            |
| `program.md` (agent prompt) | `program.md` — adapted experiment loop instructions  |
| `val_bpb` (metric)          | Composite latency score (weighted TTFT + TPOT + E2E) |
| `peak_vram_mb` (constraint) | GPU memory usage, must stay under VRAM limit         |
| `results.tsv`               | `results.tsv` — same format, different columns       |

---

## 2. The Modifiable File: `serve_config.py`

This is the **only file the agent can edit**. It contains all tunable parameters as module-level constants (matching autoresearch's pattern):

```python
# === Model Configuration ===
MODEL = "Qwen/Qwen2.5-7B-Instruct"
QUANTIZATION = None          # None, "fp8", "awq", "gptq", "squeezellm"
DTYPE = "auto"               # "auto", "float16", "bfloat16"

# === Disaggregation Configuration ===
DISAGG_ENABLED = True
TRANSFER_BACKEND = "nixl"    # "nixl", "mooncake", "internal"
TRANSPORT = "tcp"            # "tcp", "rdma"

# === Memory & Batching ===
MEM_FRACTION_STATIC = 0.80   # GPU memory fraction [0.5 - 0.95]
MAX_MODEL_LEN = 4096         # Max sequence length
MAX_RUNNING_REQUESTS = None  # None = auto
MAX_NUM_REQS = 2048          # Max requests in queue
CHUNKED_PREFILL_SIZE = 8192  # Tokens per prefill chunk (-1 = disabled)

# === Scheduling ===
SCHEDULE_POLICY = "lpm"      # "lpm" (longest-prefix-match), "fcfs", "random"
SCHEDULE_CONSERVATIVENESS = 1.0

# === KV Cache ===
DISABLE_RADIX_CACHE = False
ENABLE_TORCH_COMPILE = False
ENABLE_FLASHINFER = True

# === Concurrency & Parallelism ===
TP_SIZE = 1                  # Tensor parallel degree
DP_SIZE = 1                  # Data parallel degree

# === Router Configuration ===
ROUTER_EVICTION_POLICY = "lru"  # "lru", "random"
ROUTER_CACHE_THRESHOLD = 0.5

# === Decode-Specific ===
DECODE_MAX_BATCH_SIZE = 64
DECODE_CONTINUOUS_BATCHING = True

# === Prefill-Specific ===
PREFILL_MAX_BATCH_SIZE = 32
```

---

## 3. The Read-Only Evaluation Harness: `benchmark.py`

Fixed, immutable benchmark (equivalent to autoresearch's `prepare.py`). The agent **cannot modify this file**.

```python
# Runs a standardized workload against the serving setup and outputs metrics
# Workload mix (realistic production traffic):
#   - 40% short  (128 input, 256 output tokens)
#   - 40% medium (1024 input, 512 output tokens)
#   - 20% long   (2048 input, 1024 output tokens)
#
# Fixed parameters:
#   - 50 requests per scenario
#   - Concurrency: 16
#   - Warmup: 5 requests (discarded)
#
# Output (printed to stdout, grep-able):
#   composite_score: <float>      <- PRIMARY METRIC (lower = better)
#   ttft_p50_ms: <float>
#   tpot_p50_ms: <float>
#   e2e_p50_ms: <float>
#   throughput_tps: <float>
#   peak_vram_mb: <float>
```

**The composite score** (what autoresearch hill-climbs on):

```
composite_score = 0.30 * norm(TTFT_p50)
                + 0.25 * norm(TPOT_p50)
                + 0.25 * norm(E2E_p50)
                + 0.20 * (1 / throughput_tps)
```

Weights are tunable but fixed in the read-only file. Lower is better (same convention as `val_bpb`).

---

## 4. Metrics to Measure

| Metric                          | Why It Matters                | How Measured                         |
| ------------------------------- | ----------------------------- | ------------------------------------ |
| **TTFT (p50, p95, p99)**        | User-perceived responsiveness | Time from request to first token     |
| **TPOT (p50, p95, p99)**        | Streaming smoothness          | Inter-token latency                  |
| **E2E latency (p50, p95, p99)** | Total request completion time | Request to last token                |
| **Throughput (tokens/sec)**     | System capacity               | Total output tokens / wall time      |
| **Peak VRAM (MB)**              | Constraint -- must not OOM    | `torch.cuda.max_memory_allocated()`  |
| **Request success rate**        | Constraint -- must be >99%    | Successful / total requests          |
| **Queue depth over time**       | Saturation indicator          | Sampled from server metrics endpoint |

**Primary optimization target:** `composite_score` (lower = better)
**Hard constraints:** VRAM < GPU limit, success rate > 99%

---

## 5. Data / Workload Fed Into the System

The benchmark harness uses **synthetic but realistic prompts**:

1. **Prompt templates** -- Pre-generated prompts of exact token lengths (128, 1024, 2048) stored in a parquet/jsonl file. These are fixed across experiments for reproducibility.

2. **Traffic pattern** -- Poisson arrival process at a fixed rate (e.g., 10 req/s) to simulate real load. The rate is fixed so comparisons are fair.

3. **Workload mix** -- The 40/40/20 short/medium/long split mirrors production traffic distributions.

The key insight: **the "training data" is the workload itself**. Unlike autoresearch which trains on text data to minimize perplexity, here the "data" is the request traffic pattern and the "loss" is latency.

---

## 6. The Agent Loop (`program.md`)

Adapted from autoresearch's `program.md`:

```markdown
## Inference Serving Optimization Agent

You are an autonomous agent optimizing LLM inference serving configuration.

### Setup

1. Create branch `autoresearch/<tag>`
2. Read all files: serve_config.py, benchmark.py, launch scripts
3. Deploy baseline configuration, run benchmark, log to results.tsv
4. This is your baseline composite_score to beat

### Experiment Loop (run forever)

1. Think about what configuration change might improve latency
2. Modify ONLY serve_config.py
3. git commit with a descriptive message
4. Run: ./deploy.sh && sleep 30 && python benchmark.py > run.log 2>&1
5. Extract: grep "^composite_score:\|^peak_vram_mb:" run.log
6. If composite_score improved -> KEEP (advance branch)
7. If equal/worse -> DISCARD (git reset)
8. If crash/OOM -> log as crash, revert, try something else
9. Append to results.tsv: commit, composite_score, vram_gb, status, description
10. NEVER STOP. Keep experimenting.

### Experiment Ideas (starting suggestions)

- Try different quantization (fp8, awq)
- Adjust mem_fraction_static (0.70 -> 0.95 in steps)
- Toggle radix cache on/off
- Tune chunked_prefill_size (4096, 8192, 16384, -1)
- Adjust max_running_requests
- Try torch.compile
- Experiment with schedule_policy (lpm vs fcfs)
- Tune decode batch size
- Adjust router cache threshold
- Combined changes: quantization + larger batch + more memory

### Rules

- Only modify serve_config.py
- Each experiment must complete in <10 minutes (kill after 15)
- Never modify benchmark.py or deploy.sh
- If VRAM exceeds limit, that's a failed experiment
- Prefer simple, clean configurations over complex ones
```

---

## 7. Supporting Infrastructure

**`deploy.sh`** (read-only) -- Reads `serve_config.py`, tears down any running servers, launches prefill/decode/router with the new config, waits for health checks:

```bash
#!/bin/bash
# 1. Kill existing servers
# 2. Source serve_config.py values
# 3. Launch prefill server with config
# 4. Launch decode server with config
# 5. Launch router
# 6. Health check loop (wait for all servers ready)
# 7. Print "READY" to stdout
```

**`results.tsv`** columns:

```
commit    composite_score    ttft_p50    tpot_p50    e2e_p50    throughput    vram_gb    status    description
```

---

## 8. Implementation Steps

| Step  | Action                                                                                                                        |
| ----- | ----------------------------------------------------------------------------------------------------------------------------- |
| **1** | Fork/clone autoresearch, strip the GPT training code                                                                          |
| **2** | Write `serve_config.py` with all SGLang knobs as constants                                                                    |
| **3** | Write `benchmark.py` -- fixed evaluation harness using existing `benchmark_custom.py` as a base, outputting grep-able metrics |
| **4** | Write `deploy.sh` -- reads config, redeploys servers, waits for ready                                                         |
| **5** | Adapt `program.md` -- agent instructions for serving optimization                                                             |
| **6** | Set up `results.tsv` format and `analysis.ipynb` for visualization                                                            |
| **7** | Run on RunPod setup: `claude --dangerously-skip-permissions -p program.md`                                                    |
| **8** | Let it run overnight -- wake up to an optimized config                                                                        |

---

## 9. What Makes This Different From Just Grid Search

The autoresearch agent approach is superior to grid search because:

- **Compositional reasoning** -- The agent can reason about _why_ a change helped and combine winning ideas (e.g., "fp8 quantization freed VRAM, so now I can increase batch size")
- **Adaptive exploration** -- It doesn't blindly enumerate; it pursues promising directions
- **Crash recovery** -- It can diagnose OOMs and back off intelligently
- **Unbounded search space** -- Grid search requires pre-defined ranges; the agent can try creative combinations
- **Cumulative improvement** -- Each accepted change compounds (hill-climbing on the branch)

---

## 10. Extensions

- **Multi-objective Pareto front**: Track configs on the throughput-vs-latency frontier instead of a single composite score
- **Hardware-aware**: Run the same loop on different GPU types (4090 vs A100 vs H100) to find per-hardware optimal configs
- **Model-aware**: Sweep across models (7B, 14B, 72B) with the same agent to build a config recommendation table
- **Load-adaptive**: Run experiments at different request rates to find configs optimal for different traffic levels
