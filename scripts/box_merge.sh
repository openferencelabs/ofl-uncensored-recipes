#!/usr/bin/env bash
# On the GPU box: merge the adapter into the raw checkpoint, verify the byte diff, hash the merged shard.
# Reports go to /workspace/merge-reports/ (not into the model dir).
#   bash box_merge.sh [adapter] [out_dir]
set -euo pipefail
ADAPTER=${1:-/workspace/lora-v1/adapter.safetensors}
OUT=${2:-/workspace/merged-v1}
PY=/workspace/vllm-env/bin/python
HERE=$(cd "$(dirname "$0")" && pwd)
REPORTS=/workspace/merge-reports
mkdir -p "$REPORTS"

"$PY" "$HERE/merge_raw.py" --base-dir /workspace/base --adapter "$ADAPTER" --out-dir "$OUT"
cp "$OUT/merge_report.json" "$REPORTS/merge_report.json"
rm -f "$OUT/merge_report.json"
"$PY" "$HERE/verify_merge.py" --base-dir /workspace/base --merged-dir "$OUT" --adapter "$ADAPTER" | tee "$REPORTS/verify_report.json"
sha256sum "$OUT/model-00001-of-00001.safetensors" | tee "$REPORTS/shard.sha256"
echo MERGE_DONE
