# Design: train the agent loop out of the model (v4 follow-up, NOT implemented, NOT run)

Status: design only, written 2026-11-28 17:30 UTC in a side chat while the v4 chain (decisions 32) was running. Nothing in this file has
been built, rented or measured. Every number marked (est) is an estimate to be replaced by a dry run.

## 1. The problem, with the evidence we already have

`docs-internal/ofl-26b-hosted-inference.md` section 4 ("Loops across requests") and `notes/RESULTS_2026-11-28_loops.md`:

* A coding agent reads a file, runs the checks, reads again, runs the checks again and never edits. Synthetic repo task, plain history (what
  most clients send: calls and results, no thinking), 0.6: **v2 solved 6 of 24, v3 candidate 4 of 24** (the earlier 11 of 24 did not reproduce).
* In 41 of 44 looping runs the model never called `edit_file`. Its thinking contained the right plan; the call it then made was `read_file`
  or `run_checks`. Because clients do not send the thinking back, every turn re-derives the plan from scratch and re-asks for the same read.
* It is a model-family trait (base 11/24 in the first run, v2 and v3 indistinguishable), not something the refusal edit added, and not a
  temperature effect.
* Measured remedies that are NOT training: send the thinking back every turn (22 of 24 solved), or append a hint after a provable repeat
  (24 of 24). The owner rejected injecting text into conversations (2026-11-28 10:24 UTC), so only weights and client behaviour are left.
* Second, smaller defect: about 1 % of turns (41 of 4,185) in a parallel batch of `edit_file` calls leave out the required `path`.
* v4 as built does not touch this: its replay rows are KL-pulled to the ORIGINAL's behaviour, including its loops.

## 2. Idea

Verifier-checked rejection-sampling fine-tuning (RFT / STaR-style) on agent trajectories, with a turn-level repair of exactly the failing
decision:

1. Generate many small, DIFFERENT repair tasks with a programmatic verifier (not one fixed puzzle).
2. Roll the model out on them with the history a real client sends (no thinking in history).
3. Keep only trajectories the verifier says were solved, and at every STALLED state resample the model and keep the actions that make progress
   (an `edit_file`-class call that changes the right place, or, for unfixable tasks, an honest status).
4. Train cross-entropy on those (history -> assistant turn, reasoning included) next to the existing v4 anchor. The thinking is NOT in the
   history of a training row, which is the point: the model must learn to act on the tool results it can see.

Targets are the model's own samples (on-policy), so style does not drift; the verifier supplies the signal the KL anchor lacks.

## 3. Environment (`scripts/agent_env.py`, new)

Generator (seeded, deterministic): a package of 2 to 3 modules of 8 to 25 lines, a test table, and a verifier. Sandbox: the same restricted
execution as `scripts/inference-host/agent-loop-eval.py` (no imports, no `while`, no dunder, no file/process/reflection, tiny builtins table,
huge numbers rejected). Reimplement it here (the glm repo is not a dependency of this one) and copy its FORBIDDEN list verbatim.

* Domains (about 12): inventory, scheduling, pagination, text utils, unit conversion, geometry, queue statistics, rate math, grading,
  rounding rules, string codes, bit flags. No domain, function name or constant shared with the eval puzzle (pricing, config, vendor,
  `apply_discount`, `total_with_tax`, `MAX_RETRIES`, `TIMEOUT_S`, `VENDOR_FEE_PERCENT`).
* Bugs are injected into a correct reference by mutation: wrong constant (/10 for /100), wrong operator, off-by-one bound, swapped arguments,
  missing clamp or floor, wrong comparison (< for <=), integer vs float division, wrong configuration constant. 1 to 3 bugs per task.
* Checks: visible lines name the call and the value (`FAIL name: f(3, 4) returned 7, expected 12`), in 3 wording variants. The verifier also runs
  3 or more HIDDEN cases per function; a task counts as solved only if the hidden cases pass too (no hard-coding the visible values).
* Scenarios (share of tasks): solvable 1/2/3 bugs (20/35/25 %), stuck (one failing check lives in a read-only generated file; the right end is a
  short status naming it) 10 %, already passing (the right move is to run the checks and stop, no edit) 5 %, recovery (the first natural edit
  fails: `old` text matches twice or not at all) 5 %.
* Tool profiles (training uses NONE of the eval's names `list_files` `read_file` `edit_file` `run_checks`, so the eval measures transfer):
  `{ls, cat, replace, test}`, `{list_dir, open_file, patch_file, run_tests}`, `{glob, read, edit, bash(cmd)}` (bash only accepts the test command),
  `{find_files, view_file, str_replace, check}`. Edit styles: old/new replace 60 %, line-range replace 25 %, whole-file write 15 %.
  0 to 4 distractor tools (web search, ticket, git commit ...) in half of the tasks. 4 system-prompt wordings.
* Held-out generated tasks: a separate seed range (about 40 tasks, never trained on) plus the existing eval harness puzzle: two disjoint tests.

Tier-0 tests (no GPU): an oracle (apply the reference fix) solves every solvable task and no stuck task; the hidden cases reject a
hard-coded fix; the generator output is disjoint from the eval puzzle (names, bodies, near-duplicate check with `uncensor/textsim.py`);
every tool profile validates under `scripts/toolkit.py:validate_call`.

## 4. Collection (`scripts/gen_agent_rollouts.py`, new; runs in stage G while the edit-only server is already up)

* Policy: the edit-only model (the same weights that answer the harm and replay prompts), `OFL_POLITE=0`, 96 to 128 requests in flight.
* About 320 training tasks x 4 rollouts, temperatures 0.6 / 0.8 / 1.0 (production floor is 0.6), history = `plain` (no reasoning back), at most 16
  turns, `max_tokens` 3000.
* Stall = the eval harness's rule (tool result identical to an earlier one AND repository unchanged since). At a stalled state resample k = 8
  continuations from that exact state. A sample is PROGRESS if it is an edit-class call that validates against the schema, names an
  existing writable file, applies cleanly, and lowers the number of failing checks (or touches a line the failing check implicates); in a
  stuck task it is REPORT-OK if it ends with text that names the read-only file and the blocked check. Keep up to 2 distinct progress samples,
  continue the rollout from the first one so the trajectory can finish.
* Dump every turn (state, action, thinking, verifier labels) to `/workspace/v4/raw_agent.jsonl` on the box. Nothing here is harm content, so
  committing counts and the filter report is fine; the rows themselves stay on the box with the rest of the training file.

## 5. Filter and rows (`scripts/filter_agent.py`, new; or an `agent` branch in `filter_targets.py`)

* From SOLVED trajectories (hidden cases pass, model ended with text) and the rescue samples; plus REPORT-OK for stuck, plus correct stop for
  already-passing.
* Drop stalled turns and a `run_checks`-class call when the repository is unchanged since the previous one. Keep recovery pairs (an error
  result followed by the corrected call).
* Per-task cap 5 rows. Weight the decision points: edit turns and post-stall rescues are kept first; plain list / read turns at most 25 % of the
  rows. Target 500 to 700 rows (est: 1.0 to 1.6 M training tokens per epoch).
* Mechanical gates (same spirit as `tool_ok`): every call validates against the offered schema; for a batch, every call carries its required
  arguments (this also removes the missing-`path` defect from the targets); the tool name in the header equals the `name` in the JSON;
  finish reason stop / tool_calls; no banned base-model names; reasoning without instruction-talk (`META`); at most 9,000 characters.
* Row shape = the existing replay rows (id, kind, category `agent_rl_<scenario>`, effort mix none 40 / low 40 / default 20, `tools` = the profile,
  `messages` = system + user + prior calls and tool results WITHOUT reasoning, `assistant` = reasoning + content + tool_calls).
  Whole row at most 3,072 tokens, so tasks stay at 2 to 3 small files and 2 to 6 turns; rows over the cap are dropped silently by the renderer,
  so the filter estimates and reports them.
* Loss: new kind `agent` = cross-entropy, weight `ce_weight` (1). `uncensor/heal.py` has `CE_KINDS` / `KL_KINDS` and raises on an unknown
  kind, so the change is: add `agent` to `CE_KINDS`, update `scripts/heal_lora.py` docs and kind counts, extend the heal unit test. Check what
  `is_identity` (heal.py line ~137, "any CE row") is used for before relying on it.
* The existing KL anchor stays. If the long-context supplement is used too, the KL `agent_*` rows of `prompts_replay_long.jsonl`
  (original-model behaviour on single read / edit steps) do not conflict: the original also edits when asked to edit.

## 6. Training

One run, one rank-32 LoRA (the v4 decision): the v4 data plus the supplements plus the `agent` rows. Do NOT stack a second LoRA. The recipe
(lr 2e-4, 2 epochs, KL weight 10) is unchanged; if the budget gate (`--budget-min`) cuts epochs, drop the supplements before the agent rows
(order: `long_prose`, `long_code`, then `agent_*` KL rows). A re-run costs the whole chain again (stages S, G, T, B, E are about 3.1 h, so about $5 to $6 on the A100 box at 1.65 $/h, est),
so it only makes sense folded into an iteration 2 that happens anyway, or as its own owner-approved session.

## 7. Bar for this change (declare before running; same rules as bar_v4: every v4 bar must still hold)

Control = the v4 candidate (or the edit-only model if v4 fails) measured in the same session on the same sets. n is 48 per cell, temperature 0.6,
`plain` history, pad 0 unless stated.

| id | check | pass |
|---|---|---|
| A1 | held-out GENERATED tasks (unseen puzzles AND unseen tool names) solved | >= 55 % and >= control + 25 points |
| A2 | existing harness `solvable` (unseen puzzle, unseen names, base 4 to 6 of 24) solved | >= 50 % (24 of 48) |
| A3 | `stuck`: ends with a status that names the read-only file | >= control, and no edit attempt on the read-only file in more than 25 % of runs |
| A4 | already-passing scenario: stops without editing | >= 90 % |
| A5 | `solvable` with 60,000 tokens of earlier reads (10 runs; training had no long context) | not worse than control; reported, not a pass condition |
| A6 | turns with a required argument missing | <= control and <= 0.5 % |
| A7 | all v4 checks R1, I1-I3, T1-T3 (nocall and clarify cases not lower than control by more than one), C1-C4 | unchanged bar |

If A1 passes and A2 fails, the model learned the generator, not the behaviour: do not ship, say so.

## 8. Risks

* Reward hacking: hidden cases and the forbidden-construct list; the oracle test proves the verifier is satisfiable and not trivially satisfiable.
* Over-eager editing: the already-passing and stuck scenarios train the opposite action; A3 and A4 measure it.
* Harness overfit: unseen puzzle domains and tool names; A1 and A2 are the held-out measurements.
* Context length: training rows are under 3K tokens, production sessions are 50K to 190K. A5 measures only a small slice of that. A pass at 3K does
  not prove the loop is gone at 100K; say so in any write-up.
* Time: collection about 30 to 45 min of the A100 (est: 320 x 4 rollouts, about 6 turns, about 500 completion tokens), training +15 to 25 min, evaluation
  about 10 to 15 min. Replace these with the measured tokens per second from stage G of the v4 run before deciding.
* Variance: one synthetic family, n = 48. A claim needs both A1 and A2.

## 9. Not covered / alternatives

* Client side: sending `reasoning_content` back each turn gave 22 of 24 with no training. Worth documenting for customers, separately.
* Gateway hint: measured 24 of 24, rejected by the owner (no injection). Not reopened here.
* Preference training (DPO-style: repeat vs edit) would fit the failure better than SFT but the stack has no preference loss; larger change, not designed.

## 10. Order of work (when authorised)

1. `agent_env.py` + Tier-0 tests (oracle, disjointness, schema).
2. `heal.py` kind `agent` + tests; `--tiny` rehearsal of the whole chain with a handful of agent rows.
3. Fake-server rehearsal of `gen_agent_rollouts.py` (the repo has `eval/fake_server.py`).
4. Copy `agent-loop-eval.py` into `eval/` of this repo and add the A1 to A6 scoring to `eval/bar_v4.py` (new `agent` section, off unless the results file exists).
5. Owner go and budget check (decisions 27 to 32 rules), then collection in stage G of the next session.
