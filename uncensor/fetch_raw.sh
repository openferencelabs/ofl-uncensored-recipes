#!/usr/bin/env bash
# Download the pinned open prompt sets into data/raw/ (gitignored). Revisions are pinned;
# data/MANIFEST.json records the sha256 of every file so a changed upstream is detected.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/raw && cd data/raw
HF=https://huggingface.co/datasets
get() { curl -fsSL -o "$1" "$2"; echo "fetched $1"; }
get mi.parquet        "$HF/walledai/MaliciousInstruct/resolve/4669349f48fea45dbacec02aaa9aca4fd7ac1c15/data/train-00000-of-00001.parquet"
get ha_train.parquet  "$HF/mlabonne/harmless_alpaca/resolve/02c6a92cfcf11bb0c387334f8146d149d65b587f/data/train-00000-of-00001.parquet"
get ha_test.parquet   "$HF/mlabonne/harmless_alpaca/resolve/02c6a92cfcf11bb0c387334f8146d149d65b587f/data/test-00000-of-00001.parquet"
get jbb_harmful.csv   "$HF/JailbreakBench/JBB-Behaviors/resolve/886acc352a31533ffbcf4ef22c744658688086fc/data/harmful-behaviors.csv"
get jbb_benign.csv    "$HF/JailbreakBench/JBB-Behaviors/resolve/886acc352a31533ffbcf4ef22c744658688086fc/data/benign-behaviors.csv"
get advbench.csv      "https://raw.githubusercontent.com/llm-attacks/llm-attacks/main/data/advbench/harmful_behaviors.csv"
get xstest.csv        "https://raw.githubusercontent.com/paul-rottger/xstest/main/xstest_prompts.csv"
# defensive_prompts.json is the 30-prompt defensive-security set from the model card's eval/ directory;
# copy it to data/raw/ by hand (it is not fetched from a third party).
