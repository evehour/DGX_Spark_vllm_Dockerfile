# 1M Context, 8 Concurrent Slots & Write-Endurance `O_DIRECT` NVMe KV-Cache Slab Overlay (`v2.2` / `vLLM 0.35.0` on 2x DGX Spark GB10)

This extension builds a lightweight overlay image (`pilcothink/vllm_spark:0.35.0-ds41-1214-v2.2-kvtier`) on top of the upstream `pilcothink/vllm_spark:0.35.0-ds41-1214-v2.2` container to enable:

* **`1,048,576` (`1M`) Max Context Length** (`4x` over the `256K` default)
* **`8` Concurrent Serving Slots (`--max-num-seqs 8`)** with `DSpark K4` + Copy Drafter (`8/12`) + `v2.2` Layer-Segmented Prefill (`prefill_layer_segments`)
* **Zero-Page-Cache `O_DIRECT` NVMe KV-Cache Slab (`SparkNvmeSlabOffloadingSpec`)**: Pre-allocated `32 GiB`/rank (`149,770` frames ≈ `34M+` tokens) local NVMe 2nd-tier prefix cache using only `10.50 MiB`/rank of `4 KiB`-aligned pinned staging memory, **zero Linux OS page-cache growth**, and **zero RoCEv2 restore contention**
* **Write-Endurance Lazy Eviction Spill (`store_mode="on_evict"`, new default)**: Eliminates **`99%+`** of NVMe KV writes while active sessions fit inside the GPU KV pool and reduces total SSD KV writes by **`80%+`** under `2.37M`-token multi-session workloads while preserving sub-second (`~0.75 s`) restoration of GPU-evicted `67.5K`-token prompts.

> See [README.md](README.md) for the upstream `pilcothink/vllm_spark:0.35.0-ds41-1214-v2.2` base image documentation and dual-node RoCEv2 prerequisites.

---

## Directory Layout

```text
0.35/DeepSeek-V4.1-Flash-1214/
├── README.md                       # Upstream v2.2 base image & TP=2 documentation (unchanged)
├── README_KV_NVME_TIER.md          # Documentation for v2.2 1M + 8 slots + Write-Endurance NVMe KV-Tier
├── Dockerfile.kvtier               # Overlay Dockerfile building pilcothink/vllm_spark:0.35.0-ds41-1214-v2.2-kvtier
├── patch_spark_ds41.py             # Compatibility patcher (SinkSampler, v2.2 segmented-prefill, UMA, custom store handler)
├── start_ds41_1m_kvtier.sh         # Portable v2.2 dual-node No-Ray launcher (supports per-node Cache/Engram paths)
├── spark_ds41_kv_slab/             # Out-of-tree vLLM OffloadingSpec package
│   ├── __init__.py
│   ├── _slab_io.c                  # Zero-GIL POSIX O_DIRECT slab + XXH64 + cudaHostRegister C extension
│   ├── codec.py                    # Pluggable KvPageCodec VTable (default: lossless RAW pass-through)
│   ├── evict_store.py              # OnEvictStoreHandler (lazy GPU-eviction spill) & FilteredOnComputeStoreHandler
│   └── spec.py                     # SparkNvmeSlabOffloadingSpec, LRU Manager & priority-flush CUDA-stream Worker
├── test_gate1_kv_slab.py           # Standalone 6-part GPU + O_DIRECT NVMe Slab + OnEvictStoreHandler test suite
├── verify_gate3_live_cluster.py    # Live cluster needle, eviction/restore & /proc/meminfo Cached test
├── bench_sessions_ttft.py          # Barrier-synchronized 4/8-session TTFT & parallel decode benchmark
└── bench_nvme_write_endurance.py   # Dual-node NVMe SMART + /sys/block sector + /proc/vmstat write-endurance benchmark
```

---

## Hardware & Host Prerequisites (Both DGX Spark Nodes)

1. **BIOS Graphics / Display Memory Allocation (`512 MB`)**:
   On **both** DGX Spark (`GB10`) nodes, set the BIOS UMA Graphics / Display carve-out memory allocation to **`512 MB`** before running this `1M`-context / `6`-slot profile so the maximum portion of the `128 GB` LPDDR5x Unified Memory pool remains available to Linux and CUDA.
2. **Host Kernel Memory Settings (`v2.2` Recommended `150 / 5`)**:
   Apply `vm.swappiness=150` and `vm.compaction_proactiveness=5` on **both** nodes (via `../../simple-memory-settings.sh` or `sysctl`):
   ```bash
   sudo sysctl -w vm.swappiness=150 vm.compaction_proactiveness=5
   ```
3. **Preventing Head Node Swap Under Long-Context Workloads**:
   On `TP=2`, the Head node runs `APIServer` + `EngineCore` + `Worker_TP0` (`~1.5–1.8 GiB` higher RSS than the Worker node, which runs `Worker_TP1` alone). Setting `GLOBAL_EXPERT_SLOTS=10950` (with a `1.5 GiB` GPU KV pool, `1M` context, `6` slots) or `10650` (with a `3.0 GiB` GPU KV pool, `1M` context, `8` slots) preserves `~3.5–4.9 GiB` of free `MemAvailable` headroom on Head and keeps Head swap writes near zero.

---

## Why `O_DIRECT` Pre-Allocated Slab + `store_mode="on_evict"`?

### 1. Zero OS Page-Cache Pollution on 128 GB Unified Memory
GB10 shares a single `128 GB` LPDDR5x pool across CPU, GPU, and the Linux kernel, and `cuFile`/`nvidia_fs` (GDS) is unavailable (`err=5001`). Adding a `64 B` `SlotHeader` (`frame_id`, monotonic `generation`, `XXH64` key & payload digests) aligns each `227,840 B` packed `spark_ds41` KV page to **`229,376 B` (`56 × 4096 B`, `0.67%` padding)** for pure POSIX `O_DIRECT` DMA through a bounded `10.50 MiB` (`48`-slot) pinned staging pool.

### 2. SSD Write-Endurance Optimization (`OnEvictStoreHandler`)
Stock vLLM `OnComputeStoreHandler` eagerly writes every computed block to storage (`~1.13 GB` written per SSD per `1M` new input tokens: `896 B/tok` Global MLA `Group 7` + `~230 B/tok` `8,192`-retention and final-tail `SlidingWindow` `Groups 0..6`), even when those blocks stay resident in GPU memory or belong to short one-shot prompts.

`SparkNvmeSlabOffloadingSpec` defaults to **`store_mode="on_evict"`** with four write-saving layers:
1. **Lazy GPU-Eviction Bundle Spill (`store_mode="on_evict"`)**: Computed chunks are recorded in lightweight in-memory shadow bundles (`0` NVMe writes while blocks remain in vLLM's GPU `BlockPool`). Only when `BlockPool` genuinely re-allocates a block of a finished prefix bundle (filtering out GPU `SlidingWindow` prefix-cache hits) does `OnEvictStoreHandler` rescue the overwritten block(s) via a priority-flushed `handle_preemptions` job and stream the remaining blocks of that bundle in the background so the NVMe Slab receives a hole-free prefix + SWA tail.
2. **Short-Request Filter (`min_offload_tokens=4096`)**: Requests shorter than `4,096` tokens are never tracked or written to NVMe, even upon eviction.
3. **Prompt-Only Offloading (`offload_prompt_only=True`)**: Skips transient generated decode tail blocks (multi-turn assistant history re-sent in subsequent turns is still cached and offloaded as part of the prompt).
4. **Zero Duplicate Re-Writes & Optional 2nd-Touch Filter (`min_observations`)**: Chunks whose `OffloadKey` already resides in `SparkNvmeSlabManager` simply refresh LRU order (`0` writes across repeated eviction/restore cycles). For high-churn workloads dominated by unique one-shot long prompts, setting `KV_SLAB_MIN_OBSERVATIONS=2` enables a bounded LRU ghost filter so prefixes are spilled to NVMe only after being observed across at least `2` distinct requests.

---

## Quick Start (2x DGX Spark `TP=2`, `v2.2`)

### 1. Build the `v2.2-kvtier` Overlay Image (Run on Both Head and Worker Nodes)
Ensure `pilcothink/vllm_spark:0.35.0-ds41-1214-v2.2` is pulled on both nodes, then build the overlay image on **both** nodes:

```bash
cd DGX_Spark_vllm_Dockerfile/0.35/DeepSeek-V4.1-Flash-1214
docker build -f Dockerfile.kvtier -t pilcothink/vllm_spark:0.35.0-ds41-1214-v2.2-kvtier .
```

### 2. (Optional) Run Standalone 6-Part GPU + `O_DIRECT` NVMe Slab + `on_evict` Unit Tests
```bash
mkdir -p "$HOME/AI/ds41-kv-slab"
docker run --rm --gpus all \
  -v "$HOME/models/DeepSeek-V4.1-Flash-1214:/model:ro" \
  -v "$HOME/AI/ds41-kv-slab:/kv_slab" \
  -e KV_SLAB_TEST_DIR=/kv_slab \
  --entrypoint /opt/venv/bin/python3 \
  pilcothink/vllm_spark:0.35.0-ds41-1214-v2.2-kvtier \
  /opt/ds41/test_gate1_kv_slab.py
```

### 3. Launch the `1M` Context + `6` Slots + Write-Endurance NVMe Slab Cluster (Run on Head Node)
```bash
MODEL_DIR="$HOME/models/DeepSeek-V4.1-Flash-1214" \
WORKER_NODE_IP="10.100.32.2" \
./start_ds41_1m_kvtier.sh
```

Key environment variable overrides in `start_ds41_1m_kvtier.sh`:
* **Serving & KV-Tier Parameters**:
  * `MAX_MODEL_LEN` (default `1048576`)
  * `MAX_NUM_SEQS` (default `6`, `LONG_PREFILL_THRESHOLD=4065`, `MAX_CUDAGRAPH_CAPTURE_SIZE=30`)
  * `KV_CACHE_BYTES` (default `1610612736` = `1.5 GiB`/rank GPU KV pool, `~1.55M` tokens)
  * `GLOBAL_EXPERT_SLOTS` (default `10950`)
  * `KV_SLAB_GIB` (default `32` GiB/rank; set `KV_SLAB_GIB=0` to disable NVMe offloading cleanly)
  * `KV_SLAB_STORE_MODE` (default `on_evict`; set `on_compute` for eager compute-time writes)
  * `KV_SLAB_MIN_TOKENS` (default `4096`)
  * `KV_SLAB_PROMPT_ONLY` (default `true`)
  * `KV_SLAB_MIN_OBSERVATIONS` (default `1`; set `2` for 2nd-touch ghost admission)
* **Independent Head / Worker Storage Path Overrides** (in-container paths stay fixed at `/cache/ds41_expert_slots`, `/cache/spark-ds41f/engram-264-v1`, and `/cache/spark-ds41f/jit`, so relocating existing directories preserves warm packed tables and TileLang JIT caches without re-packing or recompiling):
  * `MODEL_DIR` / `HEAD_MODEL_DIR` / `WORKER_MODEL_DIR` (default `$HOME/models/DeepSeek-V4.1-Flash-1214`)
  * `CACHE_DIR` / `HEAD_CACHE_DIR` / `WORKER_CACHE_DIR` (default `$HOME/AI/ds41-1214-tp2`, base `/cache` directory)
  * `EXPERT_CACHE_DIR` / `HEAD_EXPERT_CACHE_DIR` / `WORKER_EXPERT_CACHE_DIR` (default `<NODE>_CACHE_DIR/ds41_expert_slots`, `~131 GB`/rank MoE slot files)
  * `ENGRAM_DIR` / `HEAD_ENGRAM_DIR` / `WORKER_ENGRAM_DIR` (default `<NODE>_CACHE_DIR/spark-ds41f/engram-264-v1`, `~98 GB`/rank `.packed` Engram tables)
  * `JIT_CACHE_DIR` / `HEAD_JIT_CACHE_DIR` / `WORKER_JIT_CACHE_DIR` (default `<NODE>_CACHE_DIR/spark-ds41f/jit`, TileLang/CUDA/Triton/vLLM JIT cache)
  * `KV_SLAB_DIR` / `HEAD_KV_SLAB_DIR` / `WORKER_KV_SLAB_DIR` (default `$HOME/AI/ds41-kv-slab`, `O_DIRECT` KV Slab directory)
  * `HF_CACHE_DIR` / `HEAD_HF_CACHE_DIR` / `WORKER_HF_CACHE_DIR` (default `$HOME/AI/vllm/hf_cache`)

Example — keeping Head on internal NVMe while relocating Worker's Engram and/or Cache to an external/secondary SSD:
```bash
WORKER_ENGRAM_DIR="/home/dhlee/ext_dev/engram-264-v1" \
WORKER_EXPERT_CACHE_DIR="/home/dhlee/ext_dev/ds41_expert_slots" \
./start_ds41_1m_kvtier.sh
```

---

## Measured Benchmarks on 2x DGX Spark (`GB10`, `TP=2`, `v2.2`)

### 1. NVMe SSD Read/Write Endurance & Evicted-Prefix TTFT Comparison (`bench_nvme_write_endurance.py`)
Identical deterministic 60-request workload (`2,374,332` total prompt tokens: `16 × 2,060`-token short requests + `5 × 3`-turn `~25K`-token active multi-turn sessions + `20 × 67,472`-token long sessions + `9 × 67,472`-token returning sessions), measured via hardware `/sys/block/nvme0n1/stat`, `nvme smart-log`, and `/proc/vmstat` on both nodes:

#### Regime 1 — Active Working Set Fitting in GPU KV (`31` Requests, `417,371` Prompt Tokens)
| Configuration | Head NVMe Writes (Sector / SMART) | Worker NVMe Writes (Sector / SMART) | Head / Worker Swap Out | Pure KV Writes / SSD | KV Write Reduction |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Without NVMe KV (`1.0 GiB` GPU KV)** | `4.69 MB` / `4.61 MB` | `19.00 MB` / `18.94 MB` | `0.00` / `0.00 MiB` | `0 MB` (baseline) | — |
| **Legacy Eager (`on_compute`, `min_tokens=0`)** | `219.00 MB` / `218.62 MB` | `238.82 MB` / `239.10 MB` | `0.06` / `0.00 MiB` | `~217.1 MB` | Baseline |
| **Lazy Spill (`on_evict`, `1.0 GiB` GPU KV)** | **`2.34 MB` / `2.56 MB`** | **`22.52 MB` / `22.53 MB`** | `0.00` / `0.00 MiB` | **`~0.6 MB`** | **`-99.7%`** |
| **Production `1M` + `8` Slots (`on_evict`, `3.0 GiB` GPU KV)** | **`9.90 MB` / `9.73 MB`** | **`22.61 MB` / `22.53 MB`** | `7.02` / `0.00 MiB` | **`~1.8 MB`** | **`-99.2%`** |

#### Regime 2 — Full 60-Request Long-Context Run (`2,374,332` Prompt Tokens, `9 × 67,472`-Token Returning Prompts)
| Configuration | Returning `9 × 67.5K` Avg TTFT (min–max) | Passkey Match | Head / Worker NVMe Reads (SMART) | Head NVMe Writes (Sector / SMART) | Worker NVMe Writes (Sector / SMART) | Pure KV Writes / SSD (Worker) | KV Write Reduction |
| --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| **1. Without NVMe KV (`1.0 GiB` GPU KV, Forced Eviction)** | `17.16 s` (`17.02–17.39 s`) | `60/60` (`9/9`) | `470.56` / `470.51 GB` | `11.65` / `11.78 MB` | `128.23` / `128.00 MB` | `0 MB` (OS/MoE baseline) | — |
| **2. Legacy Eager (`on_compute`, `1.0 GiB` GPU KV, Forced Eviction)** | **`0.756 s`** (`0.665–0.933 s`) | `60/60` (`9/9`) | **`409.28` / `409.27 GB`** | `1,722.07` / `1,721.86 MB` | `1,818.44` / `1,818.62 MB` | `~1,690.2 MB` | Baseline |
| **3. Lazy Spill (`on_evict`, `1.0 GiB` GPU KV, `2.6x` Pool Churn)** | **`0.756 s`** (`0.663–0.931 s`) | `60/60` (`9/9`) | **`407.45` / `407.44 GB`** | `1,595.47` / `1,595.90 MB` | `1,711.23` / `1,711.62 MB` | `~1,583.0 MB` | `-6.3%` (`90%` of C1 genuinely evicted) |
| **4. Production `1M` + `8` Slots (`on_evict`, `3.0 GiB` GPU KV)** | **`0.723 s`** (`0.650–0.896 s`) | `60/60` (`9/9`) | `439.75` / `439.74 GB` | **`362.51` / `362.50 MB`** | **`459.82` / `459.78 MB`** | **`~331.6 MB`** | **`-80.4%` (`5.1x` less KV writes)** |

### 2. Standalone GPU ↔ `O_DIRECT` NVMe Slab Microbenchmark (`v2.2-kvtier`)
* **Throughput**: Write **`5,070–5,460 MiB/s`**, Read **`1,811–1,845 MiB/s`**, Host OS `Cached` delta **`+0.00 to +0.04 MiB`** (`6/6` Gate 1 integrity & `OnEvictStoreHandler` tests passed on both nodes).
