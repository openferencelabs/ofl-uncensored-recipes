#!/bin/bash
# v4 iteration 2 on the RENTED box: widen the identity prompts (served edit-only model writes the rewrites), answer them on the edited weights,
# filter, append to iteration 1's training file, and run the same chain (train, bake, merge) into its own directory. Same recipe otherwise:
# rank-32 LoRA, KL weight 10, edit scale 1.0, 2 epochs, the SAME harm and replay rows. Stops at the first failure.
#   prerequisite: scripts/box_v4.sh finished (/workspace/v4/train.jsonl, /workspace/v4/edit_only exist)
#   bash scripts/box_v4_iter2.sh            # candidate lands in /workspace/v4b/merged
set -euo pipefail
W=/workspace; R=$W/recipes; PY=$W/vllm-env/bin/python; H1=$W/v4; H=$W/v4b
mkdir -p "$H"; cd "$R"; export PYTHONPATH="$R" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
stamp() { echo "[$(date +%T)] $*"; }

if [ ! -s "$H/train.jsonl" ]; then
  if [ ! -s "$H/raw_identity_extra.jsonl" ]; then
    stamp "serve the edit-only model (text only, 256 sequences)"
    MM=0 MAX_SEQS=256 bash scripts/box_serve.sh "$H1/edit_only"
    export OFL_BASE=http://127.0.0.1:8000 OFL_POLITE=0
    stamp "write diverse identity prompts (rewrites of the TRAIN templates only)"
    "$PY" scripts/v4_identity_diversify.py --out "$H/identity_extra_prompts.jsonl" --workers 96
    stamp "answers for the new identity prompts (wording-B prompt present while generating, removed for training)"
    "$PY" scripts/gen_data.py --prompts "$H/identity_extra_prompts.jsonl" --out "$H/raw_identity_extra.jsonl" --workers 96 --identity-samples 2
    pkill -f "vllm serve" || true; sleep 15
  fi
  "$PY" scripts/filter_targets.py --raw "$H/raw_identity_extra.jsonl" --out "$H/train_extra.jsonl"
  cat "$H1/train.jsonl" "$H/train_extra.jsonl" > "$H/train.jsonl"
fi
sha256sum "$H/train.jsonl" | cut -c1-16
"$PY" scripts/v4_gate.py --train "$H/train.jsonl"
ln -sfn "$H1/edit_only" "$H/edit_only"   # unchanged edit-only model (same direction.pt, same scale 1.0): not baked twice
H=$H BUDGET_MIN="${BUDGET_MIN:-70}" bash scripts/box_v4.sh
