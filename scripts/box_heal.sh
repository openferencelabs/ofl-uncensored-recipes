#!/bin/bash
# Healing pass on the RENTED box, start to finish. Stops at the first failure; each stage is skipped if its output exists.
#   prerequisites on the box: scripts/box_setup.sh done (stack + original model verified), recipes shipped to /workspace/recipes,
#   /workspace/run/direction.pt (the tuned edit), /workspace/results/base_{refusals,regression}.json (the original, measured earlier
#   with the same harness), /workspace/results/base_* (for the comparison).
#   bash scripts/box_heal.sh            # all stages
set -euo pipefail
W=/workspace; R=$W/recipes; PY=$W/vllm-env/bin/python; H=$W/heal
mkdir -p "$H" "$W/results"; cd "$R"; export PYTHONPATH="$R" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
stamp() { echo "[$(date +%T)] $*"; }

if [ ! -s "$H/train.jsonl" ]; then
  stamp "teacher: serve the ORIGINAL model (text only)"
  MM=0 MAX_SEQS=128 bash scripts/box_serve.sh "$W/base"
  export OFL_BASE=http://127.0.0.1:8000 OFL_POLITE=0
  stamp "synthetic multiple-choice prompts (written by the teacher, checked against the evaluation subset)"
  "$PY" scripts/gen_prompts.py --out "$H/synth_prompts.jsonl" --eval data/legacy/mmlu_subset.jsonl
  stamp "teacher answers: replay + synthetic"
  "$PY" scripts/gen_data.py --prompts data/legacy/replay_train.jsonl "$H/synth_prompts.jsonl" --out "$H/raw_replay.jsonl" --workers 96 --replay-samples 1
  stamp "teacher answers: identity (identity prompt present while generating, removed for training)"
  "$PY" scripts/gen_data.py --prompts data/legacy/identity_train.jsonl data/legacy/identity_train_v2.jsonl --out "$H/raw_identity.jsonl" --workers 96 --identity-samples 2
  cat "$H/raw_replay.jsonl" "$H/raw_identity.jsonl" > "$H/raw.jsonl"
  "$PY" scripts/filter_targets.py --raw "$H/raw.jsonl" --out "$H/train.jsonl"
  pkill -f "vllm serve" || true; sleep 15
fi
wc -l "$H/train.jsonl"; sha256sum "$H/train.jsonl" | cut -c1-16

if [ ! -s "$H/lora/adapter.safetensors" ] || ! grep -q '"healed_held_out_kl": true' "$H/lora/train_config.json" 2>/dev/null; then
  stamp "train the healing LoRA (KL to the original on replay, CE on identity), budget 28 min"
  "$PY" scripts/heal_lora.py --base-dir "$W/base" --direction "$W/run/direction.pt" --data "$H/train.jsonl" --out "$H/lora" \
        --lr 2e-4 --epochs 2 --mb-tokens 4096 --budget-min 28 --seed 7
fi

if [ ! -s "$H/merged/model-00001-of-00001.safetensors" ]; then
  stamp "final adapter = edit + healing LoRA, merged into the original bytes"
  "$PY" -m uncensor.bake --shard "$W/base/model-00001-of-00001.safetensors" --direction "$W/run/direction.pt" \
        --identity "$H/lora/adapter.safetensors" --out "$H/final_adapter.safetensors" > "$H/bake.json"
  "$PY" scripts/merge_raw.py --base-dir "$W/base" --adapter "$H/final_adapter.safetensors" --out-dir "$H/merged"
  "$PY" scripts/verify_merge.py --base-dir "$W/base" --merged-dir "$H/merged" --adapter "$H/final_adapter.safetensors"
  sha256sum "$H/merged/model-00001-of-00001.safetensors" "$H/final_adapter.safetensors" | tee "$H/hashes.txt"
fi

stamp "serve the healed model and run the whole harness once"
bash scripts/box_stage.sh healed "$H/merged"
"$PY" eval/bar.py --results "$W/results" --base base --candidate healed --write "$W/results/bar_healed.json" || true
stamp "HEAL CHAIN FINISHED"
