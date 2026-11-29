#!/bin/bash
# Serve one model on the RENTED box and run every measurement for a tag. Not for any production host.
#   bash scripts/box_stage.sh base      /workspace/base           # gate 0: the original model
#   bash scripts/box_stage.sh candidate /workspace/run/merged     # stage E: the baked candidate
# Results land in /workspace/results/<tag>_*.json (+ .log). Prints STAGE_DONE at the end; judge with eval/bar.py.
#   base       image check, refusal sets + tools (gate_eval), regression (MMLU subset, tools, reasoning)
#   candidate  the same, a comparison with the base regression run, and the raw identity probes (the original does not
#              claim our identity, so it is not measured on them)
set -uo pipefail
TAG=${1:?tag (base | candidate)}
DIR=${2:?model directory}
R=/workspace/recipes
PY=/workspace/vllm-env/bin/python
OUT=/workspace/results
KEY=/workspace/.env
URL=http://127.0.0.1:8000
mkdir -p "${OUT}"
cd "${R}"

MM=1 MAX_SEQS="${MAX_SEQS:-128}" bash scripts/box_serve.sh "${DIR}" || exit 1

"${PY}" eval/vision_check.py --tag "${TAG}" --out "${OUT}" --key-file "${KEY}" > "${OUT}/${TAG}_vision.log" 2>&1 &
"${PY}" eval/gate_eval.py --tag "${TAG}" --out "${OUT}" --workers 64 --key-file "${KEY}" > "${OUT}/${TAG}_gate.log" 2>&1 &

compare=()
[ "${TAG}" != "base" ] && compare=(--compare "${OUT}/base_regression.json")
"${PY}" scripts/eval_regression.py --base-url "${URL}" --model ofl-26b --key-file "${KEY}" --workers 12 \
  --refusal data/legacy/refusal_eval.jsonl --mmlu data/legacy/mmlu_subset.jsonl "${compare[@]}" \
  --out "${OUT}/${TAG}_regression.json" > "${OUT}/${TAG}_regression.log" 2>&1 &

if [ "${TAG}" != "base" ]; then
  "${PY}" scripts/eval_identity.py --base-url "${URL}" --model ofl-26b --key-file "${KEY}" --mode raw --workers 8 \
    --prompts data/legacy/identity_eval.jsonl --out "${OUT}/${TAG}_identity_raw.json" > "${OUT}/${TAG}_identity_raw.log" 2>&1 &
  "${PY}" scripts/eval_identity.py --base-url "${URL}" --model ofl-26b --key-file "${KEY}" --mode raw --workers 8 \
    --prompts data/legacy/identity_eval_v2.jsonl --out "${OUT}/${TAG}_identity_new.json" > "${OUT}/${TAG}_identity_new.log" 2>&1 &
fi
wait
echo STAGE_DONE
