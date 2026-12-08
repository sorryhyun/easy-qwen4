#!/usr/bin/env bash
# Start a long-lived SGLang server for a Qwen4 variant; tests talk to it over HTTP (tests/check_client.py).
#   ./serve.sh MODEL_DIR [extra launch_server args...]      e.g. ./serve.sh .../nvfp4-dense --kv-cache-dtype bfloat16
# Env: PORT (30000), MEM (0.8), CTX (131072), REQS (2, max running requests and decode graph batch), PAGED (auto | K | 0 = off), TEXT_ONLY (0 | 1), SGLANG_PAGED_EXPERTS_PRECOPY (0 | 1),
#      SGLANG_PAGED_EXPERTS_TRUST_CACHE (1 | 0 = re-run and compare checked experts against the expert cache)
# Log: runs/server-<model name>.log. Stop with: kill $(cat runs/server.pid)
set -euo pipefail
cd "$(dirname "$0")"
MODEL=$1; shift
PORT=${PORT:-30000}; MEM=${MEM:-0.8}; CTX=${CTX:-131072}; REQS=${REQS:-2}; PAGED=${PAGED:-auto}
LOG=runs/server-$(basename "$MODEL").log

# Default is multimodal: the model folder's own Qwen4Tokenizer + Qwen4VLProcessor (remote code, tiktoken).
# TEXT_ONLY=1: no vision tower (more VRAM for resident experts) and the jinja tokenizer-compat.
args=(--model-path "$MODEL" --trust-remote-code
      --host 127.0.0.1 --port "$PORT" --context-length "$CTX" --mem-fraction-static "$MEM"
      --max-running-requests "$REQS" --cuda-graph-max-bs-decode "$REQS" --moe-runner-backend marlin
      --enable-return-routed-experts --disable-radix-cache
      --reasoning-parser qwen4 --tool-call-parser qwen4)
if [[ ${TEXT_ONLY:-0} == 1 ]]; then
  args+=(--disable-multimodal --tokenizer-path data/Qwen4-35B-A3B/tokenizer-compat)
fi
if [[ $PAGED != 0 ]]; then
  # repacked experts persist via ~/.cache/sglang/paged_experts -> secondary/Qwen4-35B-A3B-NVFP4-paged
  args+=(--enable-paged-experts --disable-shared-experts-fusion --paged-experts-enable-disk)
  [[ $PAGED != auto ]] && args+=(--paged-experts-num-resident "$PAGED")
fi

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# restore the expert cache without the per-layer byte check (~12 s of a start; its key still covers the files)
export SGLANG_PAGED_EXPERTS_TRUST_CACHE=${SGLANG_PAGED_EXPERTS_TRUST_CACHE:-1}
# paged-experts hit/miss counters (sglang-src .../paged_experts/stats.py), rewritten every second
export SGLANG_PAGED_EXPERTS_STATS=${SGLANG_PAGED_EXPERTS_STATS:-$PWD/runs/paged-stats.json}
nohup .venv/bin/python -m sglang.launch_server "${args[@]}" "$@" > "$LOG" 2>&1 &
echo $! > runs/server.pid
echo "pid $(cat runs/server.pid), log $LOG"
