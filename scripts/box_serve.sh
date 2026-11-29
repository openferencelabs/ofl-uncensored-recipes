#!/bin/bash
# Serve a model directory with vLLM on the RENTED box (single GPU) for evaluation.
#   bash box_serve.sh /workspace/base                 # the original model, images enabled
#   bash box_serve.sh /workspace/run/merged           # the baked candidate
#   MM=0 bash box_serve.sh /workspace/base            # text only (images disabled)
#   SPEC=1 bash box_serve.sh <dir>                    # with the DSpark speculator (off by default: gates measure the plain model)
# The key is generated into /workspace/.env on first use and never printed. Log: /workspace/serve.log
# Waits until /health answers (or fails with the log tail), so a following command can rely on the server.
set -euo pipefail
W=/workspace
MODEL_DIR="${1:?model dir}"
touch "${W}/.env"; chmod 600 "${W}/.env"
grep -q '^OFL_API_KEY=' "${W}/.env" || echo "OFL_API_KEY=ofl-$(openssl rand -hex 24)" >> "${W}/.env"
KEY="$(grep '^OFL_API_KEY=' "${W}/.env" | cut -d= -f2-)"
# shellcheck disable=SC1091
source "${W}/vllm-env/bin/activate"

extra=()
if [ "${SPEC:-0}" = "1" ]; then extra+=(--speculative-config '{"method":"dspark","num_speculative_tokens":7}'); fi
if [ "${MM:-1}" = "1" ]; then extra+=(--limit-mm-per-prompt '{"image":4}'); else extra+=(--limit-mm-per-prompt '{"image":0}'); fi

pkill -f "vllm serve" 2>/dev/null || true
sleep 5
nohup vllm serve "${MODEL_DIR}" --served-model-name ofl-26b --host 127.0.0.1 --port 8000 \
  --api-key "${KEY}" --tensor-parallel-size 1 --max-model-len "${MAXLEN:-32768}" \
  --gpu-memory-utilization "${GPU_UTIL:-0.90}" --max-num-seqs "${MAX_SEQS:-64}" \
  --reasoning-parser inkling --tool-call-parser inkling --enable-auto-tool-choice \
  "${extra[@]}" > "${W}/serve.log" 2>&1 &
PID=$!
echo "started vllm (pid ${PID}) for ${MODEL_DIR}; MM=${MM:-1} SPEC=${SPEC:-0}"
for i in $(seq 1 "${WAIT_ITERS:-180}"); do
  if curl -sf -H "Authorization: Bearer ${KEY}" http://127.0.0.1:8000/health >/dev/null 2>&1; then echo "READY after $((i * 5))s"; exit 0; fi
  if ! kill -0 "${PID}" 2>/dev/null; then echo "vllm EXITED; log tail:"; tail -40 "${W}/serve.log"; exit 1; fi
  sleep 5
done
echo "vllm not ready in time; log tail:"; tail -40 "${W}/serve.log"; exit 1
