#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN_ID="${1:-$(date +%Y%m%d_%H%M%S)}"
IMG="${IMG:-quay.io/ascend/sglang:v0.5.20-cann9.0.0-a3}"
MODEL="${MODEL:-/data_lib/data/models/GLM-5.2-w4a8}"
PORT="${PORT:-18023}"
NAME="cyt-m31-w4a8-cost"
LOG="$ROOT/LOGS/cost_microbench_${RUN_ID}"
CTX="${CTX:-65536}"
MAXPREF="${MAXPREF:-32768}"
CHUNKED="${CHUNKED:-8192}"
MEM="${MEM:-0.85}"
if [[ "${1:-}" == stop ]]; then
  sudo -n docker stop "$NAME" >/dev/null 2>&1 || true
  sudo -n docker rm -f "$NAME" >/dev/null 2>&1 || true
  echo stopped
  exit 0
fi
mkdir -p "$LOG/cost_microbench"
DEV=(); for i in $(seq 0 15); do DEV+=(--device "/dev/davinci$i"); done
DEV+=(--device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc)
LAUNCH="set -eo pipefail
unset https_proxy http_proxy HTTPS_PROXY HTTP_PROXY ASCEND_LAUNCH_BLOCKING
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
export SGLANG_HOST_IP=10.120.72.23 HCCL_IF_IP=10.120.72.23
export GLOO_SOCKET_IFNAME=bond4 HCCL_SOCKET_IFNAME=bond4
export HCCL_BUFFSIZE=1000 HCCL_OP_EXPANSION_MODE=AIV
export DEEP_NORMAL_MODE_USE_INT8_QUANT=1
export DEEPEP_NORMAL_LONG_SEQ_ROUND=72 DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS=1024
export DEEPEP_NORMAL_COMBINE_ENABLE_LONG_SEQ=1
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=64
export SGLANG_NPU_USE_MULTI_STREAM=1 STREAMS_PER_DEVICE=32 SGLANG_SET_CPU_AFFINITY=1
export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1
export SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True TRANSFORMERS_VERBOSITY=error PYTHONDONTWRITEBYTECODE=1 TE_PARALLEL_COMPILER=1
python3 -m sglang.launch_server \\
  --model-path /models/model --served-model-name glm-5.2 \\
  --host 0.0.0.0 --port $PORT --device npu --attention-backend ascend \\
  --dtype bfloat16 --quantization modelslim --trust-remote-code \\
  --tp-size 16 --ep-size 16 --dp-size 1 --nnodes 1 --node-rank 0 --dist-timeout 1800 \\
  --moe-a2a-backend deepep --deepep-mode normal --disable-shared-experts-fusion \\
  --ep-num-redundant-experts 0 \\
  --forward-hooks=\$(cat /runexp/forward_hooks.json) \\
  --context-length $CTX --chunked-prefill-size $CHUNKED --max-prefill-tokens $MAXPREF --max-total-tokens $CTX \\
  --max-running-requests 1 --mem-fraction-static $MEM \\
  --disable-prefill-cuda-graph --disable-decode-cuda-graph --disable-overlap-schedule --disable-radix-cache \\
  --enable-cache-report --enable-metrics --watchdog-timeout 3600 \\
  2>&1 | tee /exp-logs/server.log"
printf '%s\n' "$LAUNCH" > "$LOG/launch.sh"
sudo -n docker rm -f "$NAME" >/dev/null 2>&1 || true
sudo -n docker run -d --name "$NAME" --net host --ipc host --shm-size 16g --pids-limit -1 --ulimit nofile=65535:65535 --security-opt seccomp=unconfined \
  --label owner=chengyetai --label experiment=m31-w4a8-cost \
  "${DEV[@]}" \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware:ro \
  -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
  -v /var/queue_schedule:/var/queue_schedule \
  -v "$MODEL:/models/model:ro" \
  -v "$ROOT/COMMANDS/cost_hook.py:/usr/local/python3.11.15/lib/python3.11/site-packages/cost_hook.py:ro" \
  -v "$ROOT/LAUNCH_CONFIGS/forward_hooks.json:/runexp/forward_hooks.json:ro" \
  -v "$ROOT/INPUTS/m3_ungated_plan_32k.json:/runexp/m3_ungated_plan_32k.json:ro" \
  -v "$LOG:/exp-logs" \
  --entrypoint bash "$IMG" -lc "$LAUNCH" >/dev/null
echo "started name=$NAME port=$PORT log=$LOG"
