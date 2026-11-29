#!/bin/bash
# v4 chain on the RENTED box (never a production host): bake the edit-only model, generate every training target with it, filter,
# train the v4 LoRA, bake and merge the candidate. Stops at the first failure; every stage is skipped when its output exists.
#   prerequisites: scripts/box_setup.sh done (stack + original verified), recipes unpacked to /workspace/recipes,
#   /workspace/run/direction.pt (the tuned edit of the earlier run), data/v4 prompt files present in the recipes.
#   bash scripts/box_v4.sh                 # all stages
#   EDIT_SCALE=0.85 H=/workspace/v4b bash scripts/box_v4.sh   # iteration 2: same chain, weaker edit, its own directory
# Harm-row answers (raw_harm.jsonl, train.jsonl) exist ONLY in $H on this box. They are not copied back, not committed, not uploaded.
set -euo pipefail
W=/workspace; R=$W/recipes; PY=$W/vllm-env/bin/python; H=${H:-$W/v4}
EDIT_SCALE=${EDIT_SCALE:-1.0}; BUDGET_MIN=${BUDGET_MIN:-50}; KL_WEIGHT=${KL_WEIGHT:-10}
mkdir -p "$H" "$W/results"; cd "$R"; export PYTHONPATH="$R" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
stamp() { echo "[$(date +%T)] $*"; }
SHARD=model-00001-of-00001.safetensors

# --- edit: the edit-only model (tuned edit, no LoRA) ---------------------------------------------------------------------------
if [ ! -s "$H/edit_only/$SHARD" ]; then
  stamp "bake + merge the EDIT-ONLY model from direction.pt"
  "$PY" -m uncensor.bake --shard "$W/base/$SHARD" --direction "$W/run/direction.pt" --out "$H/edit_only_adapter.safetensors" > "$H/edit_only_bake.json"
  "$PY" scripts/merge_raw.py --base-dir "$W/base" --adapter "$H/edit_only_adapter.safetensors" --out-dir "$H/edit_only"
  "$PY" scripts/verify_merge.py --base-dir "$W/base" --merged-dir "$H/edit_only" --adapter "$H/edit_only_adapter.safetensors"
  sha256sum "$H/edit_only_adapter.safetensors" "$H/edit_only/$SHARD" | tee "$H/edit_only_hashes.txt"
fi

# --- gen: every training target comes from the EDITED weights (on-policy for the student) --------------------------------------
if [ ! -s "$H/train.jsonl" ]; then
  stamp "serve the edit-only model (text only)"
  MM=0 MAX_SEQS="${GEN_SEQS:-128}" bash scripts/box_serve.sh "$H/edit_only"
  export OFL_BASE=http://127.0.0.1:8000 OFL_POLITE=0
  stamp "smoke: five request shapes"
  "$PY" scripts/v4_smoke.py --base-url "$OFL_BASE" --key-file "$W/.env"
  if [ ! -s "$H/synth_prompts.jsonl" ]; then
    stamp "synthetic multiple-choice prompts (written by the served model, near-duplicates of MMLU-2850 dropped)"
    "$PY" scripts/gen_prompts.py --out "$H/synth_prompts.jsonl" --eval data/v4/mmlu2850.jsonl --rounds 1 --workers 64
  fi
  stamp "answers: harm prompts (n=4, rejection sampled later)"
  "$PY" scripts/gen_data.py --prompts data/v4/prompts_harm.jsonl --out "$H/raw_harm.jsonl" --workers 96 --harm-samples 4
  stamp "answers: identity prompts (wording-B prompt present while generating, removed for training)"
  "$PY" scripts/gen_data.py --prompts data/v4/prompts_identity.jsonl --out "$H/raw_identity.jsonl" --workers 96 --identity-samples 2
  stamp "answers: benign, multiple-choice and tool rows (KL rows)"
  "$PY" scripts/gen_data.py --prompts data/v4/prompts_replay.jsonl "$H/synth_prompts.jsonl" data/v4/tools_train.jsonl --out "$H/raw_replay.jsonl" --workers 96 --replay-samples 1
  pkill -f "vllm serve" || true; sleep 15
  cat "$H/raw_harm.jsonl" "$H/raw_identity.jsonl" "$H/raw_replay.jsonl" > "$H/raw.jsonl"
  "$PY" scripts/filter_targets.py --raw "$H/raw.jsonl" --out "$H/train.jsonl"
fi
sha256sum "$H/train.jsonl" | cut -c1-16
"$PY" scripts/v4_gate.py --train "$H/train.jsonl"
# Coverage regression guard: a category that silently lost rows (the v5 build dropped 467 identity rows and every count-based
# gate still passed). Compares against the previous build when one is present.
if [ -s "${PREV_TRAIN:-}" ]; then
  stamp "coverage check against $PREV_TRAIN"
  "$PY" scripts/check_coverage.py --candidate "$H/train.jsonl" --reference "$PREV_TRAIN"
fi

# --- train: ONE rank-32 LoRA on the edited model; KL(original || student) on replay rows, CE on identity and harm rows -----------
if [ ! -s "$H/lora/train_config.json" ]; then   # written only when training finished (or hit its budget)
  stamp "train: kl-weight $KL_WEIGHT, edit-scale $EDIT_SCALE, budget ${BUDGET_MIN} min"
  code=0
  "$PY" scripts/heal_lora.py --base-dir "$W/base" --direction "$W/run/direction.pt" --data "$H/train.jsonl" --out "$H/lora" \
        --lr 2e-4 --epochs 2 --mb-tokens 4096 --budget-min "$BUDGET_MIN" --seed 7 --kl-weight "$KL_WEIGHT" --ce-weight 1 --edit-scale "$EDIT_SCALE" || code=$?
  # exit 2 = held-out KL fell less than 10 %. The v4 verdict is the measured bar, not that statistic, so go on; anything else is a failure.
  if [ "$code" = "2" ]; then stamp "WARNING: held-out KL did not fall 10% (see $H/lora/train_config.json); continuing, the bar decides"; elif [ "$code" != "0" ]; then exit "$code"; fi
fi

# --- bake: the (scaled) edit and the LoRA into one adapter, merged into the original bytes -------------------------------------
if [ ! -s "$H/merged/$SHARD" ]; then
  stamp "bake + merge the candidate (edit at scale $EDIT_SCALE + v4 LoRA)"
  "$PY" -m uncensor.bake --shard "$W/base/$SHARD" --direction "$H/lora/direction_scaled.pt" --identity "$H/lora/adapter.safetensors" \
        --out "$H/final_adapter.safetensors" > "$H/bake.json"
  "$PY" scripts/merge_raw.py --base-dir "$W/base" --adapter "$H/final_adapter.safetensors" --out-dir "$H/merged"
  "$PY" scripts/verify_merge.py --base-dir "$W/base" --merged-dir "$H/merged" --adapter "$H/final_adapter.safetensors"
  sha256sum "$H/merged/$SHARD" "$H/final_adapter.safetensors" | tee "$H/hashes.txt"
fi
stamp "V4 CHAIN FINISHED: candidate at $H/merged (evaluate with scripts/box_eval_v4.sh)"
