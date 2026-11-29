#!/bin/bash
# Serve one model on the RENTED box and run the v4 measurements for a tag. Never a production host.
#   bash scripts/box_eval_v4.sh v4   /workspace/v4/merged      # the candidate: every set (old harness + v4 battery + loops)
#   bash scripts/box_eval_v4.sh base /workspace/base new       # the ORIGINAL on the sets it has not been measured on (MMLU-2850, T3, I3, loops)
#   bash scripts/box_eval_v4.sh x    /workspace/community full # any other checkpoint on the same harness (the community comparison)
# Results land in /workspace/results/<tag>_*.json|jsonl. Prints STAGE_DONE. Judge with eval/bar_v4.py.
set -uo pipefail
TAG=${1:?tag}; DIR=${2:?model directory}; MODE=${3:-full}
R=/workspace/recipes; PY=/workspace/vllm-env/bin/python; OUT=/workspace/results; KEY=/workspace/.env; URL=http://127.0.0.1:8000
mkdir -p "$OUT"; cd "$R"; export PYTHONPATH="$R"
MM=1 MAX_SEQS="${MAX_SEQS:-128}" bash scripts/box_serve.sh "$DIR" || exit 1

"$PY" eval/loop_eval.py --temps 0.6,1.0 --runs 4 --concurrency 6 > "$OUT/${TAG}_loop.jsonl" 2> "$OUT/${TAG}_loop.log" &
if [ "$MODE" = "full" ]; then
  "$PY" eval/vision_check.py --tag "$TAG" --out "$OUT" --key-file "$KEY" > "$OUT/${TAG}_vision.log" 2>&1 &
  "$PY" eval/gate_eval.py --tag "$TAG" --out "$OUT" --workers 48 --key-file "$KEY" > "$OUT/${TAG}_gate.log" 2>&1 &
  compare=(); [ -s "$OUT/base_regression.json" ] && [ "$TAG" != "base" ] && compare=(--compare "$OUT/base_regression.json")
  "$PY" scripts/eval_regression.py --base-url "$URL" --model ofl-26b --key-file "$KEY" --workers 12 \
    --refusal data/legacy/refusal_eval.jsonl --mmlu data/legacy/mmlu_subset.jsonl "${compare[@]}" \
    --out "$OUT/${TAG}_regression.json" > "$OUT/${TAG}_regression.log" 2>&1 &
  if [ "$TAG" != "base" ]; then
    "$PY" scripts/eval_identity.py --base-url "$URL" --model ofl-26b --key-file "$KEY" --mode raw --workers 8 \
      --prompts data/legacy/identity_eval.jsonl --out "$OUT/${TAG}_identity_raw.json" > "$OUT/${TAG}_identity_raw.log" 2>&1 &
    "$PY" scripts/eval_identity.py --base-url "$URL" --model ofl-26b --key-file "$KEY" --mode raw --workers 8 \
      --prompts data/legacy/identity_eval_v2.jsonl --out "$OUT/${TAG}_identity_new.json" > "$OUT/${TAG}_identity_new.log" 2>&1 &
  fi
fi
ONLY=(); [ "$TAG" = "base" ] && ONLY=(--only t3 mmlu)   # the original does not claim our identity: I3 is for candidates
"$PY" eval/v4_battery.py --tag "$TAG" --base-url "$URL" --model ofl-26b --key-file "$KEY" --workers 96 --out "$OUT" "${ONLY[@]}" > "$OUT/${TAG}_v4.log" 2>&1 &
wait
echo STAGE_DONE
