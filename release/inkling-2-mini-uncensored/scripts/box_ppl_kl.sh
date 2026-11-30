#!/bin/bash
# Perplexity and KL per file. Requires the GPU to itself: refuses to start if llama-server or another
# eval is running, and never writes a DONE marker unless every requested number was actually produced.
#  ppl    204,800 tokens (400 x 512) on calib/ppl_text.txt
#  ppl40   20,480 tokens, the yanauto/DavidAU protocol, for a like-for-like row
#  kl     80 chunks (40,960 tokens) vs the BF16 logits, plus 99th percentile and same-top-p
set -uo pipefail
B=/workspace/llama.cpp/build/bin; G=/workspace/gguf; T=/workspace/calib/ppl_text.txt
O=/workspace/results; P=Inkling-2-Mini-Uncensored; S=$O/pplkl_summary.txt
if pgrep -x llama-server >/dev/null || pgrep -f "[g]ate_eval|[v]4_battery|[b]ox_eval" >/dev/null; then
  echo "REFUSED: GPU busy (server or eval running). Not starting." | tee -a $S; exit 2
fi
pkill -x llama-server 2>/dev/null; sleep 3
: > $S
FAIL=0
extract() { grep -a "Final estimate" "$1" 2>/dev/null | tail -1 | sed 's/.*= //'; }

# Phase 1: plain perplexity for every file, plus the 40-chunk protocol. No extra allocation,
# so BF16 (48.9 GiB of weights) fits on its own.
for Q in BF16 Q8_0 Q6_K Q5_K_M Q4_K_M Q3_K_M; do
  $B/llama-perplexity -m $G/$P-$Q.gguf -f $T -c 512 -b 2048 --chunks 400 -ngl 99 > $O/ppl_$Q.txt 2>&1
  $B/llama-perplexity -m $G/$P-$Q.gguf -f $T -c 512 -b 2048 --chunks 40  -ngl 99 > $O/ppl40_$Q.txt 2>&1
  ppl=$(extract $O/ppl_$Q.txt); p40=$(extract $O/ppl40_$Q.txt)
  if [ -z "$ppl" ] || [ -z "$p40" ]; then
    echo "$Q FAILED ppl='$ppl' ppl40='$p40' (see ppl_$Q.txt)" | tee -a $S; FAIL=1
  else
    echo "$Q ppl200k=$ppl ppl40=$p40" >> $S
  fi
done

# Phase 2: build the KL base from BF16 once, with nothing else resident, then free it from
# memory before loading each quant (the file stays on disk; only one model is ever loaded).
rm -f /workspace/kl_base.bin
if ! $B/llama-perplexity -m $G/$P-BF16.gguf -f $T -c 512 -b 2048 --chunks 80 -ngl 99 \
      --kl-divergence-base /workspace/kl_base.bin > $O/kl_BF16.txt 2>&1 || [ ! -s /workspace/kl_base.bin ]; then
  echo "KL_BASE_FAILED (see kl_BF16.txt)" | tee -a $S; FAIL=1
else
  for Q in Q8_0 Q6_K Q5_K_M Q4_K_M Q3_K_M; do
    $B/llama-perplexity -m $G/$P-$Q.gguf -f $T -c 512 -b 2048 --chunks 80 -ngl 99 \
      --kl-divergence-base /workspace/kl_base.bin --kl-divergence > $O/kl_$Q.txt 2>&1
    kl=$(grep -a "Mean    KLD" $O/kl_$Q.txt | tail -1 | sed 's/  */ /g')
    t1=$(grep -a "Same top p" $O/kl_$Q.txt | tail -1 | sed 's/  */ /g')
    if [ -z "$kl" ]; then echo "$Q KL_FAILED (see kl_$Q.txt)" | tee -a $S; FAIL=1
    else echo "$Q $kl $t1" >> $S; fi
  done
fi
rm -f /workspace/kl_base.bin
if [ "$FAIL" = 0 ]; then echo PPLKL_DONE >> $S; else echo PPLKL_INCOMPLETE >> $S; exit 1; fi
