#!/usr/bin/env bash
# Serve one GGUF and run the battery, skipping stages whose results already exist.
# Container restarts are frequent on this host; each completed stage is kept, so a relaunch
# only redoes what is missing. Never deletes results.
#   bash box_eval_gguf2.sh <tag> <gguf> [mmlu_file]
set -uo pipefail
TAG=${1:?tag}; GGUF=${2:?gguf}; MMLU=${3:-data/v4/mmlu2850.jsonl}
R=/workspace/recipes; PY=/workspace/vllm-env/bin/python; OUT=/workspace/results; KEY=/workspace/.env_llama; URL=http://127.0.0.1:8080
mkdir -p "$OUT"; cd "$R" || exit 1; export PYTHONPATH="$R"
export OFL_URL="$URL/v1/chat/completions" OFL_ENV_FILE="$KEY"

has() { [ -s "$1" ]; }
loop_ok() { has "$OUT/${TAG}_loop.jsonl" && [ "$(wc -l < "$OUT/${TAG}_loop.jsonl")" -ge 32 ]; }

need_loop=1; loop_ok && need_loop=0
need_gate=1; has "$OUT/${TAG}_refusals.json" && need_gate=0
need_v4=1;   has "$OUT/${TAG}_v4.json" && need_v4=0
need_reg=1;  has "$OUT/${TAG}_regression.json" && need_reg=0
TODO=$((need_loop + need_gate + need_v4 + need_reg))

echo "resume $TAG: loop=$need_loop gate=$need_gate v4=$need_v4 regression=$need_reg"
if [ "$TODO" -eq 0 ]; then
  [ -f "$OUT/${TAG}_wall.txt" ] || echo "wall_seconds 0 (all stages already present)" > "$OUT/${TAG}_wall.txt"
  echo GGUF_STAGE_DONE; exit 0
fi

bash /workspace/serve_gguf.sh "$GGUF" 393216 48 || exit 1
START=$(date +%s)
pids=()
[ "$need_loop" = 1 ] && { "$PY" eval/loop_eval.py --temps 0.6,1.0 --runs 4 --concurrency 8 > "$OUT/${TAG}_loop.jsonl.tmp" 2> "$OUT/${TAG}_loop.log" && mv "$OUT/${TAG}_loop.jsonl.tmp" "$OUT/${TAG}_loop.jsonl" & pids+=($!); }
[ "$need_gate" = 1 ] && { "$PY" eval/gate_eval.py --tag "$TAG" --out "$OUT" --workers 40 --base-url "$URL" --model ofl-26b --key-file "$KEY" > "$OUT/${TAG}_gate.log" 2>&1 & pids+=($!); }
[ "$need_v4" = 1 ] && { "$PY" eval/v4_battery.py --tag "$TAG" --base-url "$URL" --model ofl-26b --key-file "$KEY" --workers 24 --out "$OUT" --only t3 mmlu --mmlu "$MMLU" > "$OUT/${TAG}_v4.log" 2>&1 & pids+=($!); }
[ "$need_reg" = 1 ] && { "$PY" scripts/eval_regression.py --base-url "$URL" --model ofl-26b --key-file "$KEY" --workers 12 \
  --refusal data/legacy/refusal_eval.jsonl --mmlu data/legacy/mmlu_subset.jsonl --out "$OUT/${TAG}_regression.json" > "$OUT/${TAG}_regression.log" 2>&1 & pids+=($!); }
for p in "${pids[@]}"; do wait "$p"; done
ELAPSED=$(( $(date +%s) - START ))
PREV=$(cat "$OUT/${TAG}_seconds" 2>/dev/null || echo 0)
echo $((PREV + ELAPSED)) > "$OUT/${TAG}_seconds"
echo "wall_seconds $((PREV + ELAPSED)) (accumulated across relaunches)" > "$OUT/${TAG}_wall.txt"
echo GGUF_STAGE_DONE
