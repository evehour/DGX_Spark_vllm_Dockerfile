#!/bin/bash
#
# start_ds41_1m_kvtier.sh
# Launch DeepSeek-V4.1-Flash-1214 (v2.2, TP=2, DSpark K4 + Copy Drafter, 1M Context, 6 Slots)
# with Write-Endurance O_DIRECT NVMe KV-Cache Slab (`store_mode=on_evict`) on 2x NVIDIA DGX Spark (GB10).
# Supports independent Head / Worker host paths for Cache, MoE Expert Slots, Engram, JIT, Model, and KV Slab.
#
set -euo pipefail

DRY_RUN="${DRY_RUN:-0}"
EXTRA_VLLM_ARGS=()
for arg in "$@"; do
  if [[ "$arg" == "--dry-run" ]]; then
    DRY_RUN=1
  else
    EXTRA_VLLM_ARGS+=("$arg")
  fi
done

normalize_path() {
  local p="$1"
  local home_dir="$2"
  if [[ "$p" == "~" ]]; then
    p="$home_dir"
  elif [[ "$p" == "~/"* ]]; then
    p="${home_dir}/${p#\~/}"
  fi
  if [[ "$p" != "/" ]]; then
    p="${p%/}"
  fi
  printf '%s' "$p"
}

shell_join() {
  local out=""
  local arg q
  for arg in "$@"; do
    printf -v q '%q' "$arg"
    out+="$q "
  done
  printf '%s' "${out% }"
}

VLLM_IMAGE="${VLLM_IMAGE:-pilcothink/vllm_spark:0.35.0-ds41-1214-v2.2-kvtier}"

MN_IF_NAME="${MN_IF_NAME:-enp1s0f1np1}"
NCCL_HCA="${NCCL_HCA:-rocep1s0f1,roceP2p1s0f1}"
WORKER_NODE_IP="${WORKER_NODE_IP:-10.100.32.2}"
CONTAINER_NAME="${CONTAINER_NAME:-ds41-1214-kvtier}"
API_PORT="${API_PORT:-8000}"
MASTER_PORT="${MASTER_PORT:-29501}"

# Shared default host paths (used for both Head and Worker unless HEAD_* / WORKER_* is overridden)
MODEL_DIR="${MODEL_DIR:-$HOME/models/DeepSeek-V4.1-Flash-1214}"
HOST_AI_DIR="${HOST_AI_DIR:-$HOME/AI}"
HF_CACHE_DIR="${HF_CACHE_DIR:-$HOST_AI_DIR/vllm/hf_cache}"
CACHE_DIR="${CACHE_DIR:-$HOST_AI_DIR/ds41-1214-tp2}"
EXPERT_CACHE_DIR="${EXPERT_CACHE_DIR:-}"
ENGRAM_DIR="${ENGRAM_DIR:-}"
JIT_CACHE_DIR="${JIT_CACHE_DIR:-}"
KV_SLAB_DIR="${KV_SLAB_DIR:-$HOST_AI_DIR/ds41-kv-slab}"

HEAD_HOME="$HOME"
WORKER_HOME="${WORKER_HOME:-$HOME}"
if [[ "$DRY_RUN" != "1" ]]; then
  if ! REMOTE_HOME=$(ssh -o BatchMode=yes -o ConnectTimeout=5 -o StrictHostKeyChecking=no "$WORKER_NODE_IP" 'printf "%s" "$HOME"' 2>/dev/null); then
    echo "Error: Passwordless SSH to Worker ($WORKER_NODE_IP) failed." >&2
    exit 1
  fi
  [[ -n "$REMOTE_HOME" && -z "${WORKER_HOME_EXPLICIT:-}" ]] && WORKER_HOME="$REMOTE_HOME"
fi

# Per-node host path overrides (Head = Rank 0, Worker = Rank 1)
HEAD_MODEL_DIR=$(normalize_path "${HEAD_MODEL_DIR:-$MODEL_DIR}" "$HEAD_HOME")
WORKER_MODEL_DIR=$(normalize_path "${WORKER_MODEL_DIR:-$MODEL_DIR}" "$WORKER_HOME")

HEAD_HF_CACHE_DIR=$(normalize_path "${HEAD_HF_CACHE_DIR:-$HF_CACHE_DIR}" "$HEAD_HOME")
WORKER_HF_CACHE_DIR=$(normalize_path "${WORKER_HF_CACHE_DIR:-$HF_CACHE_DIR}" "$WORKER_HOME")

HEAD_CACHE_DIR=$(normalize_path "${HEAD_CACHE_DIR:-$CACHE_DIR}" "$HEAD_HOME")
WORKER_CACHE_DIR=$(normalize_path "${WORKER_CACHE_DIR:-$CACHE_DIR}" "$WORKER_HOME")

HEAD_EXPERT_CACHE_DIR=$(normalize_path "${HEAD_EXPERT_CACHE_DIR:-${EXPERT_CACHE_DIR:-$HEAD_CACHE_DIR/ds41_expert_slots}}" "$HEAD_HOME")
WORKER_EXPERT_CACHE_DIR=$(normalize_path "${WORKER_EXPERT_CACHE_DIR:-${EXPERT_CACHE_DIR:-$WORKER_CACHE_DIR/ds41_expert_slots}}" "$WORKER_HOME")

HEAD_ENGRAM_DIR=$(normalize_path "${HEAD_ENGRAM_DIR:-${ENGRAM_DIR:-$HEAD_CACHE_DIR/spark-ds41f/engram-264-v1}}" "$HEAD_HOME")
WORKER_ENGRAM_DIR=$(normalize_path "${WORKER_ENGRAM_DIR:-${ENGRAM_DIR:-$WORKER_CACHE_DIR/spark-ds41f/engram-264-v1}}" "$WORKER_HOME")

HEAD_JIT_CACHE_DIR=$(normalize_path "${HEAD_JIT_CACHE_DIR:-${JIT_CACHE_DIR:-$HEAD_CACHE_DIR/spark-ds41f/jit}}" "$HEAD_HOME")
WORKER_JIT_CACHE_DIR=$(normalize_path "${WORKER_JIT_CACHE_DIR:-${JIT_CACHE_DIR:-$WORKER_CACHE_DIR/spark-ds41f/jit}}" "$WORKER_HOME")

HEAD_KV_SLAB_DIR=$(normalize_path "${HEAD_KV_SLAB_DIR:-$KV_SLAB_DIR}" "$HEAD_HOME")
WORKER_KV_SLAB_DIR=$(normalize_path "${WORKER_KV_SLAB_DIR:-$KV_SLAB_DIR}" "$WORKER_HOME")

# Production Profile: 1M context + 6 concurrent slots + 1.5 GiB GPU KV Pool + 32 GiB O_DIRECT NVMe Slab
# Note: KV_CACHE_BYTES=1610612736 (1.5 GiB, ~1.55M tokens) + GLOBAL_EXPERT_SLOTS=10950 + MAX_NUM_SEQS=6
# reserves ~4.0 GiB free UMA headroom on Head and ~4.9 GiB on Worker with zero Linux swap writes.
MAX_MODEL_LEN="${MAX_MODEL_LEN:-1048576}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-6}"
KV_CACHE_BYTES="${KV_CACHE_BYTES:-1610612736}"
GLOBAL_EXPERT_SLOTS="${GLOBAL_EXPERT_SLOTS:-10950}"
CUDAGRAPH_CAPTURE_SIZES="${CUDAGRAPH_CAPTURE_SIZES:-[1,2,3,4,6,8,12,16,20,24,28,30]}"
MAX_CUDAGRAPH_CAPTURE_SIZE="${MAX_CUDAGRAPH_CAPTURE_SIZE:-30}"
LONG_PREFILL_THRESHOLD="${LONG_PREFILL_THRESHOLD:-4065}"
PREFILL_SEGMENTS_ENABLED="${PREFILL_SEGMENTS_ENABLED:-true}"

# NVMe KV-Tier & SSD Write-Endurance parameters (set KV_SLAB_GIB=0 to disable NVMe offloading cleanly)
KV_SLAB_GIB="${KV_SLAB_GIB:-32}"
KV_SLAB_CODEC="${KV_SLAB_CODEC:-raw}"
KV_SLAB_STAGING_SLOTS="${KV_SLAB_STAGING_SLOTS:-48}"
KV_SLAB_READ_THREADS="${KV_SLAB_READ_THREADS:-4}"
KV_SLAB_WRITE_THREADS="${KV_SLAB_WRITE_THREADS:-1}"
KV_SLAB_MAX_INFLIGHT="${KV_SLAB_MAX_INFLIGHT:-4096}"
KV_SLAB_STORE_MODE="${KV_SLAB_STORE_MODE:-on_evict}"
KV_SLAB_MIN_TOKENS="${KV_SLAB_MIN_TOKENS:-4096}"
KV_SLAB_PROMPT_ONLY="${KV_SLAB_PROMPT_ONLY:-true}"
KV_SLAB_MIN_OBSERVATIONS="${KV_SLAB_MIN_OBSERVATIONS:-1}"

VLLM_HOST_IP="${VLLM_HOST_IP:-$(ip -4 -o addr show "$MN_IF_NAME" 2>/dev/null | awk 'NR==1 {split($4,a,"/"); print a[1]}')}"
if [[ -z "$VLLM_HOST_IP" ]]; then
  echo "Error: Could not determine Head IPv4 address on interface '$MN_IF_NAME' (set VLLM_HOST_IP or MN_IF_NAME)." >&2
  exit 1
fi

build_volume_args() {
  local hf_dir="$1"
  local model_dir="$2"
  local cache_dir="$3"
  local expert_dir="$4"
  local engram_dir="$5"
  local jit_dir="$6"
  local kv_dir="$7"
  local args=(
    -v "$hf_dir:/root/.cache/huggingface"
    -v "$model_dir:/model:ro"
    -v "$cache_dir:/cache"
    -v "$kv_dir:/kv_slab"
  )
  if [[ "$expert_dir" != "$cache_dir/ds41_expert_slots" ]]; then
    args+=(-v "$expert_dir:/cache/ds41_expert_slots")
  fi
  if [[ "$engram_dir" != "$cache_dir/spark-ds41f/engram-264-v1" ]]; then
    args+=(-v "$engram_dir:/cache/spark-ds41f/engram-264-v1")
  fi
  if [[ "$jit_dir" != "$cache_dir/spark-ds41f/jit" ]]; then
    args+=(-v "$jit_dir:/cache/spark-ds41f/jit")
  fi
  printf '%s\n' "${args[@]}"
}

mapfile -t HEAD_VOLUME_ARGS < <(build_volume_args \
  "$HEAD_HF_CACHE_DIR" "$HEAD_MODEL_DIR" "$HEAD_CACHE_DIR" \
  "$HEAD_EXPERT_CACHE_DIR" "$HEAD_ENGRAM_DIR" "$HEAD_JIT_CACHE_DIR" "$HEAD_KV_SLAB_DIR")

mapfile -t WORKER_VOLUME_ARGS < <(build_volume_args \
  "$WORKER_HF_CACHE_DIR" "$WORKER_MODEL_DIR" "$WORKER_CACHE_DIR" \
  "$WORKER_EXPERT_CACHE_DIR" "$WORKER_ENGRAM_DIR" "$WORKER_JIT_CACHE_DIR" "$WORKER_KV_SLAB_DIR")

echo "=================================================================="
echo " DeepSeek-V4.1-Flash-1214 v2.2 TP2 + O_DIRECT NVMe KV-Tier Launcher"
echo " Image         : $VLLM_IMAGE"
echo " Head / Worker : $VLLM_HOST_IP / $WORKER_NODE_IP ($NCCL_HCA)"
echo " Max Context   : $MAX_MODEL_LEN tokens | Slots: $MAX_NUM_SEQS"
echo " GPU KV Pool   : $KV_CACHE_BYTES bytes | MoE Global Slots: $GLOBAL_EXPERT_SLOTS"
echo " NVMe KV Slab  : ${KV_SLAB_GIB} GiB/rank (codec=$KV_SLAB_CODEC)"
echo " Write Policy  : mode=$KV_SLAB_STORE_MODE min_tokens=$KV_SLAB_MIN_TOKENS prompt_only=$KV_SLAB_PROMPT_ONLY min_obs=$KV_SLAB_MIN_OBSERVATIONS"
echo " [Head Paths ($VLLM_HOST_IP)]"
echo "   Model       : $HEAD_MODEL_DIR"
echo "   Cache Root  : $HEAD_CACHE_DIR"
echo "   MoE Slots   : $HEAD_EXPERT_CACHE_DIR"
echo "   Engram      : $HEAD_ENGRAM_DIR"
echo "   JIT Cache   : $HEAD_JIT_CACHE_DIR"
echo "   KV Slab     : $HEAD_KV_SLAB_DIR"
echo " [Worker Paths ($WORKER_NODE_IP)]"
echo "   Model       : $WORKER_MODEL_DIR"
echo "   Cache Root  : $WORKER_CACHE_DIR"
echo "   MoE Slots   : $WORKER_EXPERT_CACHE_DIR"
echo "   Engram      : $WORKER_ENGRAM_DIR"
echo "   JIT Cache   : $WORKER_JIT_CACHE_DIR"
echo "   KV Slab     : $WORKER_KV_SLAB_DIR"
echo "=================================================================="

KV_TRANSFER_ARGS=()
if awk "BEGIN {exit !($KV_SLAB_GIB > 0)}"; then
  KV_TRANSFER_JSON=$(printf '{"kv_connector":"OffloadingConnector","kv_role":"kv_both","kv_connector_extra_config":{"spec_name":"SparkNvmeSlabOffloadingSpec","spec_module_path":"spark_ds41_kv_slab","root_dir":"/kv_slab","slab_gib":%s,"codec":"%s","staging_slots":%d,"read_threads":%d,"write_threads":%d,"max_inflight_store_frames":%d,"store_mode":"%s","min_offload_tokens":%d,"offload_prompt_only":%s,"min_observations":%d}}' \
    "$KV_SLAB_GIB" "$KV_SLAB_CODEC" "$KV_SLAB_STAGING_SLOTS" "$KV_SLAB_READ_THREADS" "$KV_SLAB_WRITE_THREADS" "$KV_SLAB_MAX_INFLIGHT" "$KV_SLAB_STORE_MODE" "$KV_SLAB_MIN_TOKENS" "$KV_SLAB_PROMPT_ONLY" "$KV_SLAB_MIN_OBSERVATIONS")
  KV_TRANSFER_ARGS=(--kv-transfer-config "$KV_TRANSFER_JSON")
fi

ADDITIONAL_CFG_JSON=$(printf '{"ced":{"prefix_extend":false,"replay_window":128},"display_carveout_weights":true,"expert_offload":{"cache_dir":"/cache/ds41_expert_slots","global_pool":true,"global_slots":%d,"half_life":128,"hotlist":"multidomain","hotlist_mode":"pure","lookahead":true,"lookahead_cap":2,"lookahead_topk":4,"lru_window_frac":0.5,"prefill_protect_rows":24,"slots":240,"static_slots":0},"l2_prefetch":{"enabled":true,"ffn_mb":12,"grid":2,"next_mb":12,"wo_bands":"17-32=12","wo_mb":15},"sink":{"enabled":true},"scheduler":{"prefill_layer_segments":{"enabled":%s,"min_tokens":3840,"boundaries":[2,5,8,11,14,17,20],"max_interleave_steps":1}}}' \
  "$GLOBAL_EXPERT_SLOTS" "$PREFILL_SEGMENTS_ENABLED")

COMMON_DOCKER_ARGS=(
  --ipc=host
  --device=/dev/infiniband
  --cap-add=IPC_LOCK
  --security-opt seccomp=unconfined
  --ulimit memlock=-1
  --ulimit stack=67108864
  --ulimit core=0
  --cpuset-cpus=0-9,15-19
  -e "NCCL_SOCKET_IFNAME=$MN_IF_NAME"
  -e "NCCL_IB_HCA=$NCCL_HCA"
  -e NCCL_IB_DISABLE=0
  -e NCCL_IGNORE_CPU_AFFINITY=1
  -e "GLOO_SOCKET_IFNAME=$MN_IF_NAME"
  -e "SPARKNET_ROCE_HCA=$NCCL_HCA"
)

VLLM_SERVE_BASE_CMD=(
  vllm serve /model
  --served-model-name deepseek-v4.1-flash
  --host 0.0.0.0
  --port "$API_PORT"
  --tensor-parallel-size 2
  --load-format direct
  --dtype bfloat16
  --attention-backend TILELANG
  --linear-backend tilelang
  --moe-backend tilelang
  --engram-config '{"table_memory":"disk","disk_resident_scales":false,"projection_tp":true}'
  --additional-config "$ADDITIONAL_CFG_JSON"
  --gpu-memory-utilization 0.82
  --kv-cache-memory-bytes "$KV_CACHE_BYTES"
  --mm-processor-cache-gb 0
  --block-size 256
  --enable-prefix-caching
  --prefix-cache-retention-interval 8192
  --enable-chunked-prefill
  --max-model-len "$MAX_MODEL_LEN"
  --max-num-seqs "$MAX_NUM_SEQS"
  --max-num-batched-tokens 4096
  --long-prefill-token-threshold "$LONG_PREFILL_THRESHOLD"
  --compilation-config "{\"cudagraph_mode\":\"PIECEWISE\",\"custom_ops\":[\"all\"],\"cudagraph_capture_sizes\":${CUDAGRAPH_CAPTURE_SIZES}}"
  --max-cudagraph-capture-size "$MAX_CUDAGRAPH_CAPTURE_SIZE"
  --no-enable-flashinfer-autotune
  --tokenizer-mode deepseek_v41
  --reasoning-parser deepseek_v41
  --tool-call-parser deepseek_v41
  --enable-auto-tool-choice
  --speculative-config '{"method":"dspark","num_speculative_tokens":4,"draft_tensor_parallel_size":2,"attention_backend":"TILELANG","draft_sample_method":"greedy","rejection_sample_method":"block","enable_adaptive_verification":true,"copy_drafts_initial_drafts":8,"copy_drafts_max_drafts":12}'
  "${KV_TRANSFER_ARGS[@]}"
  "${EXTRA_VLLM_ARGS[@]}"
)

if [[ "$DRY_RUN" == "1" ]]; then
  echo "[Dry Run] Head volume args   : $(shell_join "${HEAD_VOLUME_ARGS[@]}")"
  echo "[Dry Run] Worker volume args : $(shell_join "${WORKER_VOLUME_ARGS[@]}")"
  echo "[Dry Run] Base vLLM command  : $(shell_join "${VLLM_SERVE_BASE_CMD[@]}")"
  exit 0
fi

if [[ ! -d "$HEAD_MODEL_DIR" ]]; then
  echo "Error: Head model directory does not exist: $HEAD_MODEL_DIR" >&2
  exit 1
fi

mkdir -p \
  "$HEAD_HF_CACHE_DIR" \
  "$HEAD_CACHE_DIR" \
  "$HEAD_CACHE_DIR/ds41_expert_slots" \
  "$HEAD_CACHE_DIR/spark-ds41f/engram-264-v1" \
  "$HEAD_CACHE_DIR/spark-ds41f/jit" \
  "$HEAD_EXPERT_CACHE_DIR" \
  "$HEAD_ENGRAM_DIR" \
  "$HEAD_JIT_CACHE_DIR" \
  "$HEAD_KV_SLAB_DIR"
rm -f "$HEAD_KV_SLAB_DIR"/kv_slab_*.slab

WORKER_PREP_CMD=$(printf \
  'if [[ ! -d %q ]]; then echo "Error: Worker model directory does not exist: %s" >&2; exit 1; fi; mkdir -p %q %q %q %q %q %q %q %q %q && rm -f %q/kv_slab_*.slab' \
  "$WORKER_MODEL_DIR" "$WORKER_MODEL_DIR" \
  "$WORKER_HF_CACHE_DIR" \
  "$WORKER_CACHE_DIR" \
  "$WORKER_CACHE_DIR/ds41_expert_slots" \
  "$WORKER_CACHE_DIR/spark-ds41f/engram-264-v1" \
  "$WORKER_CACHE_DIR/spark-ds41f/jit" \
  "$WORKER_EXPERT_CACHE_DIR" \
  "$WORKER_ENGRAM_DIR" \
  "$WORKER_JIT_CACHE_DIR" \
  "$WORKER_KV_SLAB_DIR" \
  "$WORKER_KV_SLAB_DIR")
ssh -o BatchMode=yes -o StrictHostKeyChecking=no "$WORKER_NODE_IP" "$WORKER_PREP_CMD"

CLUSTER_ACTIVE="false"
stop_cluster_containers() {
  echo "Stopping head container: $CONTAINER_NAME"
  docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true
  echo "Stopping worker container on $WORKER_NODE_IP: $CONTAINER_NAME"
  ssh -o BatchMode=yes -o StrictHostKeyChecking=no "$WORKER_NODE_IP" \
    "docker rm -f $(printf '%q' "$CONTAINER_NAME") >/dev/null 2>&1 || true" \
    >/dev/null 2>&1 || true
}

cleanup() {
  set +e
  if [[ "$CLUSTER_ACTIVE" == "true" ]]; then
    stop_cluster_containers
  fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP

docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true
ssh -o BatchMode=yes -o StrictHostKeyChecking=no "$WORKER_NODE_IP" \
  "docker rm -f $(printf '%q' "$CONTAINER_NAME") >/dev/null 2>&1 || true" \
  >/dev/null 2>&1 || true

CLUSTER_ACTIVE="true"

echo "Starting idle head container: $CONTAINER_NAME"
docker run \
  --entrypoint /bin/bash \
  --network host \
  --name "$CONTAINER_NAME" \
  --gpus all \
  -d \
  --rm \
  "${HEAD_VOLUME_ARGS[@]}" \
  "${COMMON_DOCKER_ARGS[@]}" \
  -e "VLLM_HOST_IP=$VLLM_HOST_IP" \
  "$VLLM_IMAGE" -lc 'sleep infinity' >/dev/null

echo "Starting idle worker container on $WORKER_NODE_IP: $CONTAINER_NAME"
WORKER_RUN_ARGS=(
  docker run
  --entrypoint /bin/bash
  --network host
  --name "$CONTAINER_NAME"
  --gpus all
  -d
  --rm
  "${WORKER_VOLUME_ARGS[@]}"
  "${COMMON_DOCKER_ARGS[@]}"
  -e "VLLM_HOST_IP=$WORKER_NODE_IP"
  "$VLLM_IMAGE"
  -lc
  "sleep infinity"
)
WORKER_RUN_CMD=$(shell_join "${WORKER_RUN_ARGS[@]}")
ssh -o BatchMode=yes -o StrictHostKeyChecking=no "$WORKER_NODE_IP" "$WORKER_RUN_CMD" >/dev/null

WORKER_VLLM_CMD=(
  "${VLLM_SERVE_BASE_CMD[@]}"
  --nnodes 2
  --node-rank 1
  --master-addr "$VLLM_HOST_IP"
  --master-port "$MASTER_PORT"
  --headless
)
WORKER_VLLM_STR=$(shell_join "${WORKER_VLLM_CMD[@]}")
WORKER_PAYLOAD="$WORKER_VLLM_STR >> /proc/1/fd/1 2>&1"
printf -v REMOTE_EXEC_CMD 'docker exec -d %q bash -lc %q' "$CONTAINER_NAME" "$WORKER_PAYLOAD"

echo "Launching no-ray worker rank 1 on $WORKER_NODE_IP"
ssh -o BatchMode=yes -o StrictHostKeyChecking=no "$WORKER_NODE_IP" "$REMOTE_EXEC_CMD"

HEAD_VLLM_CMD=(
  "${VLLM_SERVE_BASE_CMD[@]}"
  --nnodes 2
  --node-rank 0
  --master-addr "$VLLM_HOST_IP"
  --master-port "$MASTER_PORT"
)
HEAD_VLLM_STR=$(shell_join "${HEAD_VLLM_CMD[@]}")

echo "Launching no-ray head rank 0 on $VLLM_HOST_IP"
if [[ -t 0 ]]; then
  docker exec -it "$CONTAINER_NAME" bash -lc "$HEAD_VLLM_STR"
else
  docker exec -i "$CONTAINER_NAME" bash -lc "$HEAD_VLLM_STR"
fi
