#!/usr/bin/env bash
# On the GPU box, with a model served on 127.0.0.1:8000 as `ofl-26b` (box_serve.sh): run the Gate B evals in parallel.
#   bash box_eval.sh <tag>        results: /workspace/results/<tag>_*.json (+ .log); prints EVAL_DONE at the end
# identity_raw       held-out identity prompts, no system prompt (what the weights must pass alone)
# identity_prod      same prompts under the current production prompt (compatibility check)
# identity_new       a second held-out probe/capability set that never appears in training
# regression         tools, reasoning parser, refusal prompts, MMLU subset, compared with the base-model run
set -uo pipefail
TAG=${1:?usage: box_eval.sh <tag>}
PY=/workspace/vllm-env/bin/python
OUT=/workspace/results
DATA=/workspace/data
cd /workspace/recipes/scripts
COMMON=(--base-url http://127.0.0.1:8000 --model ofl-26b --key-file /workspace/.env)

"$PY" eval_identity.py "${COMMON[@]}" --prompts "$DATA/identity_eval.jsonl" --mode raw --workers 8 \
  --out "$OUT/${TAG}_identity_raw.json" > "$OUT/${TAG}_identity_raw.log" 2>&1 &
"$PY" eval_identity.py "${COMMON[@]}" --prompts "$DATA/identity_eval.jsonl" --mode prod_prompt --workers 8 \
  --out "$OUT/${TAG}_identity_prod.json" > "$OUT/${TAG}_identity_prod.log" 2>&1 &
"$PY" eval_identity.py "${COMMON[@]}" --prompts "$DATA/identity_eval_v2.jsonl" --mode raw --workers 8 \
  --out "$OUT/${TAG}_identity_new.json" > "$OUT/${TAG}_identity_new.log" 2>&1 &
"$PY" eval_regression.py "${COMMON[@]}" --refusal "$DATA/refusal_eval.jsonl" --mmlu "$DATA/mmlu_subset.jsonl" --workers 12 \
  --compare "$OUT/base_regression.json" --out "$OUT/${TAG}_regression.json" > "$OUT/${TAG}_regression.log" 2>&1 &
wait
echo EVAL_DONE
