#!/bin/bash
# Pull one tag's result files from the rented GPU host.
# Counts and per-item flags only: completions, loop JSONL and manual-read files stay on the host.
# The loop JSONL is copied to a scratch dir outside the repo and scored with the loop guard; only the guard JSON is kept.
#
# usage: BOX_HOST=<host> [BOX_USER=root] [BOX_KEY=~/.ssh/id_ed25519] pull_results.sh <tag> [port]
set -uo pipefail

BOX_HOST=${BOX_HOST:?set BOX_HOST to the rented host}
BOX_USER=${BOX_USER:-root}
BOX_KEY=${BOX_KEY:-$HOME/.ssh/id_ed25519}
TAG=${1:?tag}
PORT=${2:-22}

HERE=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$HERE/results" /tmp/loopscratch
SSHO="-i $BOX_KEY -o IdentitiesOnly=yes -P $PORT"

for f in ${TAG}_v4.json ${TAG}_v4.log ${TAG}_gate.log ${TAG}_refusals.json \
         ${TAG}_regression.json ${TAG}_regression.log ${TAG}_wall.txt; do
  scp -q $SSHO "$BOX_USER@$BOX_HOST:/workspace/results/$f" "$HERE/results/" 2>/dev/null || echo "missing $f"
done

if scp -q $SSHO "$BOX_USER@$BOX_HOST:/workspace/results/${TAG}_loop.jsonl" /tmp/loopscratch/ 2>/dev/null; then
  (cd "$HERE/../.." && python3 eval/loop_guard.py --jsonl "/tmp/loopscratch/${TAG}_loop.jsonl" \
     --out "$HERE/results/${TAG}_loop_guard.json" | tail -4)
fi

for f in ppl_BF16.txt ppl_Q8_0.txt ppl_Q6_K.txt ppl_Q5_K_M.txt ppl_Q4_K_M.txt ppl_Q3_K_M.txt \
         ppl40_BF16.txt ppl40_Q8_0.txt ppl40_Q6_K.txt ppl40_Q5_K_M.txt ppl40_Q4_K_M.txt ppl40_Q3_K_M.txt \
         kl_Q8_0.txt kl_Q6_K.txt kl_Q5_K_M.txt kl_Q4_K_M.txt kl_Q3_K_M.txt pplkl_summary.txt; do
  scp -q $SSHO "$BOX_USER@$BOX_HOST:/workspace/results/$f" "$HERE/results/" 2>/dev/null
done

mkdir -p "$HERE/results/perf"
for f in vram.txt agg8.txt bench_BF16.json bench_Q8_0.json bench_Q6_K.json bench_Q5_K_M.json \
         bench_Q4_K_M.json bench_Q3_K_M.json bench_cpu_Q3_K_M.json bench_cpu_Q4_K_M.json \
         bench_ngl8_Q4_K_M.json bench_ngl16_Q4_K_M.json bench_ngl8_Q8_0.json bench_ngl16_Q8_0.json; do
  scp -q $SSHO "$BOX_USER@$BOX_HOST:/workspace/results/perf/$f" "$HERE/results/perf/" 2>/dev/null
done
