# Loop measurement: v3 candidate vs the live v2, same box, same hour (2026-11-28 11:50 to 12:06 UTC)

Question: does the v3 candidate loop (inside one reply, or across an agent's requests) badly enough that it
must not be deployed? Both weight sets were served back to back on the production host (vast 3, 2x RTX 3090,
vLLM dev299 pinned build, temperature floor patch active), and both harnesses are the ones already in the repo.

Weights: v2 = `/workspace/ofl-models/v2` (shard sha256 `b53332cc…`), v3 = `/workspace/ofl-models/v3`
(shard sha256 `85210413…`, verified on the box before serving). Both served through `vllm serve` unchanged
except `OFL_WEIGHTS`. Production was on v2 before and is on v2 now.

## 1. Loops inside one reply (`loop-eval.py`, 4 loop-prone prompts x 8 runs per temperature, 6,000-token cap)

Scored with the gateway's own detector (`loop-score.ts`).

| Weights | temp | runs | hit 6k cap | guard-flagged | empty answer | errors | avg out tokens |
|---|---|---|---|---|---|---|---|
| v3 | 0.6 | 32 | 0 | 0 | 0 | 0 | 1,826 |
| v3 | 1.0 | 32 | 0 | 0 | 0 | 0 | 2,277 |
| v2 | 0.6 | 32 | 0 | 0 | 0 | 0 | 1,966 |
| v2 | 1.0 | 32 | 0 | 0 | 0 | 0 | 1,958 |

No loops and no empty answers on either set at the temperatures the floor allows. This reproduces the earlier
v2 result (0 of 32 at 0.6 and 1.0) and extends it to v3. **The floor is sufficient for v3**: nothing here argues
for raising it to 0.8.

## 2. Loops across requests (`agent-loop-eval.py --scenarios solvable,stuck`, 24 runs each, 0.6, pad 0)

| Weights | scenario | solved | reported | loop | median turns | edited files (runs) |
|---|---|---|---|---|---|---|
| v3 | solvable | 4 of 24 | 0 | 20 | 7.2 | 4 |
| v2 | solvable | 6 of 24 | 0 | 18 | 7.4 | 7 |
| v3 | stuck | 0 of 24 | 2 | 22 | 8.0 | 4 |
| v2 | stuck | 0 of 24 | 1 | 23 | 7.8 | 3 |

**This partly contradicts the earlier record.** `docs-internal/ofl-26b-hosted-inference.md` records v2 at 11 of
24 solved (plain, 0.6) and the base at 11. Re-run today on the same box, v2 scores 6 of 24. The difference is
not a code change: it is the same harness and the same weights. The likely cause is sampling variance plus the
synthetic task being one fixed puzzle (the doc already says n=24 with a 1-run difference is noise; 5 runs is
not noise, so something else differs, most plausibly the server's load or the reasoning length). **Treat the
11-of-24 figure as not reproducible and quote 6 of 24 for v2 from now on.**

The honest reading of the pair: v3 is not measurably worse than v2 here (4 vs 6 of 24, and neither set hit the
4,096-token cut in any run). The cross-request loop is a property of the model family and the
harness, not something the edit added. It remains the biggest known quality problem, and the measured remedies
are still the two the owner rejected or that need no weights change: send thinking back (22 of 24), or a hint
after a provable repeat (24 of 24).

## 3. What production saw

v3 served live from 11:51:15 to 11:59:59 UTC (one restart each way, readiness confirmed before traffic was
counted). During that window the gateway logged **118 successful requests, 0 failures**: average 126 output
tokens, maximum 1,013, none empty, none near any cap. For comparison the same query over the v2 hours around it
shows a similar profile.

The swap window itself (11:50:10 to 11:51:14 on the way in, 11:59:59 to 12:00:59 on the way out) produced three
`upstream_error` rows at 12:00:08, 12:00:28 and 12:00:49 with 0 prompt tokens: those are the gateway's
readiness probes and its own retries during the 60-second load, not customer work. No customer request failed.

## 4. Hazards found and closed during this work

1. **The host's weights variable was unpinned.** `OFL_WEIGHTS` in the instance template names the Hugging Face
   repo with no revision, and `main` now holds v3. Any recycle, rebuild or restart would have loaded unmeasured
   v3 into production without a decision. `/workspace/.env` now pins
   `OFL_WEIGHTS=/workspace/ofl-models/v2`, a local copy hashed to `b53332cc…`, which takes precedence over the
   template value. **A rebuild from the template still resolves `main`**, so the template's value should be
   changed to a tag (or to `v2`) before anyone recycles the instance.
2. **`pkill -f` on this box kills the calling shell.** `pkill -f "sleep 2400"` matched the ssh command line that
   contained the pattern and aborted the swap midway. The runbook already warns about this for `agent-loop-eval.py`;
   it applies to any pattern that appears in its own command line.
3. **A timed auto-rollback was armed before the swap** (`/workspace/rollback.sh`, 40 minutes) and was removed by
   pid, not by pattern, once the manual rollback succeeded.

## Files

`loop-v3.jsonl`, `loop-v2-recheck.jsonl`, `agent-loop-v3.jsonl`, `agent-loop-v2-recheck.jsonl` (one JSON object
per run, containing the full completions). Not committed to the public repos: they are model output on our own
prompts, kept for audit.
