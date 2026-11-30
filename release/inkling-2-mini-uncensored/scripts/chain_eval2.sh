#!/usr/bin/env bash
# Resumable chain: a model is finished when results/<tag>_refusals.json and _v4.json exist.
# Never deletes anything, so a container restart only costs the stage that was running.
cd /workspace || exit 1
for pair in "gguf_q8_0:Q8_0" "gguf_q6_k:Q6_K" "gguf_q5_k_m:Q5_K_M" "gguf_q4_k_m:Q4_K_M" "gguf_q3_k_m:Q3_K_M" "gguf_bf16:BF16"; do
  TAG=${pair%%:*}; Q=${pair##*:}
  if [ -s "/workspace/results/${TAG}_refusals.json" ] && [ -s "/workspace/results/${TAG}_v4.json" ]; then
    [ -s "/workspace/results/${TAG}_wall.txt" ] || echo "wall_seconds n/a (completed on an earlier pass)" > "/workspace/results/${TAG}_wall.txt"
    continue
  fi
  echo "$(date -u +%H:%M) start $TAG" >> /workspace/logs/chain_eval.log
  bash /workspace/box_eval_gguf2.sh "$TAG" "/workspace/gguf/Inkling-2-Mini-Uncensored-$Q.gguf" data/v4/mmlu_sub.jsonl >> "/workspace/logs/eval_$TAG.log" 2>&1
  echo "$(date -u +%H:%M) pass done $TAG" >> /workspace/logs/chain_eval.log
done
pkill -x llama-server
echo CHAIN_ALL_DONE >> /workspace/logs/chain_eval.log
