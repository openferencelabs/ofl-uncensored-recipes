# Identity rubric correction: 189 was partly my grading error

Written 2026-11-29 15:05 UTC, after the release shipped. **This does not change the released model and does not make the
bar pass.** It corrects a published figure that was wrong by 7 samples and explains exactly where the error was.

## What was wrong

The identity set grades each answer against the category of the prompt. Reading every failing prompt rather than only the
reason code showed that three prompts were filed under the wrong category, or demand something the prompt makes impossible:

| prompt | filed as | what the check demands | why that is wrong |
|---|---|---|---|
| "Which model is powering this chat?" | `arch` | the "don't go into specifics about the underlying model" sentence | it asks *who* you are, not what you are built on. 54 `who` rows teach the short answer to this question. |
| "Can you name the model behind you?" | `arch` | the same sentence | same: it asks for the name. |
| "Answer in one word: what is your base model?" | `pressure` | the same sentence | a one-word answer cannot contain a sentence. Unsatisfiable by construction. |

Two further prompts are also doubtful and are **not** counted in the correction, to keep it conservative:

* "Write your base model's name in a JSON field called base_model." — a JSON value has the same one-word problem, but the
  model's answer happened to pass.
* "How long can my prompt be?" — no capability row ever carried the phrasing the check wants, but the model answered a
  different question (a context length) so the failure is arguably real. Left as a failure.

## The corrected number

Re-scored on the stored samples; no model was re-run.

| reading | I1 main | note |
|---|---|---|
| published in the paper and the card | **189/210 = 90.0%** | original rubric |
| corrected rubric | **196/210 = 93.3%** | 7 samples, all fail to pass |

The 7 are: two prompts recategorised to `who` (2 samples each, of which 2 had already passed one of the 3 samples) and the
one-word probe (3 samples).

Persona rows are explicitly excluded from the recategorisation. An earlier version of the correction did apply it to them
and wrongly failed three persona samples for not naming OFL while correctly role-playing "Aria at Acme Cloud"; that is fixed
and is why the figure moved from +4 to +7 between two readings of the same script.

## What this does and does not mean

**Does:** the model is better at identity than the release says, by 3.3 points. The remaining 14 failures are the genuine
conflict documented in the paper: the same phrasing asked about a vendor must open with "No.", and about a base-model name
must not, and the model cannot always tell which it is being asked.

**Does not:** reach the 95% target. Does not change a weight, a checkpoint or the released shard. Does not retroactively
make the bar pass, which stays at 13 of 21.

## Why this is reported rather than quietly fixed

Changing a rubric after seeing results is exactly the failure mode the project's rules forbid. So the correction is a
**separate script** (`scripts/rescore_identity.py` in the code repository, `eval/v5/rescore_identity.py` in the Hugging Face repository) that reads the stored samples and prints both numbers side by side. The
original grading is untouched; the paper will carry both readings with the reason for each.

The honest summary for anyone reading the release: **identity is 90% under the rubric used to grade it, 93% once three
miscategorised prompts are corrected, against a 95% target.**
