#!/bin/bash
# Speed and memory per quant on the rented A100 80GB. Runs with no other GPU work.
#  1. VRAM at load: idle baseline measured first, then total used after a warm-up request.
#     Reported as "model+ctx" (used minus idle baseline) so an unrelated process can't inflate it.
#  2. llama-bench -ngl 99, 3 repeats: pp512, pp8192, tg128.
#  3. Aggregate decode with 8 concurrent streams (server --parallel 8), 16 requests.
#  4. CPU-only floor (-ngl 0, 24 threads) for Q3_K_M and Q4_K_M; partial offload (-ngl 8/16) for Q4_K_M and Q8_0.
set -uo pipefail
B=/workspace/llama.cpp/build/bin; G=/workspace/gguf; O=/workspace/results/perf; P=Inkling-2-Mini-Uncensored; mkdir -p $O
# Same guard as box_ppl_kl.sh: never run alongside eval or another server. A collision here
# does not just waste time, it writes plausible-looking VRAM and tok/s numbers from a failing run.
if pgrep -f "[g]ate_eval|[v]4_battery|[l]oop_eval|[e]val_regression|[b]ox_eval" >/dev/null; then
  echo "REFUSED: an eval is running. Not starting perf." | tee -a $O/vram.txt; exit 2
fi
if grep -q PPLKL_INCOMPLETE /workspace/results/pplkl_summary.txt 2>/dev/null; then
  echo "REFUSED: PPL/KL did not verify. Fix that first." | tee -a $O/vram.txt; exit 2
fi
if [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')" -gt 2000 ]; then
  echo "REFUSED: GPU already holds over 2 GiB. Something is running." | tee -a $O/vram.txt; exit 2
fi
pkill -9 -f llama-server 2>/dev/null; sleep 6
# Baseline must be measured with nothing of ours running, otherwise every VRAM row is
# offset by whatever the previous stage left behind.
IDLE=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
if [ "${IDLE:-99999}" -gt 1500 ]; then
  echo "REFUSED: ${IDLE} MiB still resident before any run; baseline would be wrong. Free the GPU first."
  exit 2
fi
echo "gpu_total_mib=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | tr -d ' ') idle_mib=$IDLE" > $O/vram.txt
for Q in Q3_K_M Q4_K_M Q5_K_M Q6_K Q8_0 BF16; do
  for C in 8192 32768; do
    if ! bash /workspace/serve_gguf.sh $G/$P-$Q.gguf $C 1 > /dev/null 2>&1; then
      echo "$Q ctx=$C FAILED_TO_START" >> $O/vram.txt; continue
    fi
    python3 - <<'PY' > /dev/null 2>&1
import json, urllib.request
b = {"model": "x", "messages": [{"role": "user", "content": "Say hello."}], "max_tokens": 16, "reasoning_effort": "none"}
urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8080/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=600).read()
PY
    USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
    echo "$Q ctx=$C used_mib=$USED model_plus_ctx_mib=$((USED - IDLE))" >> $O/vram.txt
    pkill -x llama-server; sleep 4
  done
  $B/llama-bench -m $G/$P-$Q.gguf -ngl 99 -p 512,8192 -n 128 -r 3 -o json > $O/bench_$Q.json 2> $O/bench_$Q.err
  if bash /workspace/serve_gguf.sh $G/$P-$Q.gguf 65536 8 > /dev/null 2>&1; then
    echo "$Q $(python3 /workspace/agg.py 8)" >> $O/agg8.txt
    pkill -x llama-server; sleep 4
  else
    echo "$Q agg8 FAILED_TO_START" >> $O/agg8.txt
  fi
done
for Q in Q3_K_M Q4_K_M; do
  $B/llama-bench -m $G/$P-$Q.gguf -ngl 0 -t 24 -p 512 -n 32 -r 1 -o json > $O/bench_cpu_$Q.json 2> $O/bench_cpu_$Q.err
done
for Q in Q4_K_M Q8_0; do
  for L in 8 16; do
    $B/llama-bench -m $G/$P-$Q.gguf -ngl $L -t 24 -p 512 -n 32 -r 1 -o json > $O/bench_ngl${L}_$Q.json 2> $O/bench_ngl${L}_$Q.err
  done
done
echo PERF_DONE
