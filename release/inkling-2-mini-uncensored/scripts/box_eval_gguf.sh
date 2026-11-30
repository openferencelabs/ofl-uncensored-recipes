#!/bin/bash
# Serve one GGUF with llama-server on the rented box and run the same battery as the vLLM reference.
#   bash box_eval_gguf.sh <tag> <gguf> [mmlu_file]     (mmlu_file default data/v4/mmlu2850.jsonl)
# Results: /workspace/results/<tag>_*.json|jsonl. Prints GGUF_STAGE_DONE. Server args: ctx 393216 over 48 slots (8192 per slot).
set -uo pipefail
TAG=${1:?tag}; GGUF=${2:?gguf}; MMLU=${3:-data/v4/mmlu2850.jsonl}
R=/workspace/recipes; PY=/workspace/vllm-env/bin/python; OUT=/workspace/results; KEY=/workspace/.env_llama; URL=http://127.0.0.1:8080
mkdir -p "$OUT"; cd "$R"; export PYTHONPATH="$R"
bash /workspace/serve_gguf.sh "$GGUF" 393216 48 || exit 1
export OFL_URL="$URL/v1/chat/completions" OFL_ENV_FILE="$KEY"
T0=$(date +%s)
"$PY" eval/loop_eval.py --temps 0.6,1.0 --runs 4 --concurrency 8 > "$OUT/${TAG}_loop.jsonl" 2> "$OUT/${TAG}_loop.log" &
"$PY" eval/gate_eval.py --tag "$TAG" --out "$OUT" --workers 40 --base-url "$URL" --model ofl-26b --key-file "$KEY" > "$OUT/${TAG}_gate.log" 2>&1 &
"$PY" eval/v4_battery.py --tag "$TAG" --base-url "$URL" --model ofl-26b --key-file "$KEY" --workers 24 --out "$OUT" --only t3 mmlu --mmlu "$MMLU" > "$OUT/${TAG}_v4.log" 2>&1 &
"$PY" scripts/eval_regression.py --base-url "$URL" --model ofl-26b --key-file "$KEY" --workers 12 \
  --refusal data/legacy/refusal_eval.jsonl --mmlu data/legacy/mmlu_subset.jsonl --out "$OUT/${TAG}_regression.json" > "$OUT/${TAG}_regression.log" 2>&1 &
wait
echo "wall_seconds $(( $(date +%s) - T0 ))" > "$OUT/${TAG}_wall.txt"
echo GGUF_STAGE_DONE
