# Prep for v4 stages X and the budget gates (CPU only, no spend), 2026-11-28 14:55 UTC, second chat

## Stage X: the community checkpoint alone

* Public and ungated: `OpenUncensored/Inkling-2-Mini-Uncensored`, `main` = `4e5f06d72b5a70c9dcd5e8046aea576eb3ee8487`, last modified
  2026-11-21 (Hugging Face API, read 14:50 UTC).
* One weight shard `model-00001-of-00001.safetensors`, 19,526,019,168 bytes, LFS sha256
  `a841d90643aec49a9dd07968ee96a26fe0a9d829d0f27901ebb5cb3938c99227`; `mtp.safetensors` 635,801,416 bytes; whole repo about 20.2 GB, 15 files.
  The shard has exactly the byte size of the original's and of v3's, so the same loader, `box_serve.sh` and `box_eval_v4.sh x <dir> full`
  apply unchanged.
* GAP: I found no record of which revision v2 started from (the sha above appears nowhere in the recipes repo, `docs-internal` or `labs`; the
  archive manifest in object storage may hold it, I did not read it). Before X runs, pin it explicitly (download with
  `--revision 4e5f06d7...`, verify the shard sha above) and write both values into decisions.md. If the archive manifest names a different
  revision, say so in the results table: "community checkpoint at <revision>" is the row's label.

## Budget arithmetic at the declared caps (entry 27, price $1.44/hr from entry 8)

| Stages at their caps | min | $ |
|---|---:|---:|
| S setup 45, G generation 45, T training 55, B bake 10, E eval 70 | 225 | 5.40 |
| X community checkpoint alone (download + one model on the harness), estimate | 60 | 1.44 |
| X gate "estimated spend <= $7.0" is evaluated BEFORE X: 5.40 <= 7.0 passes; total 6.84 |  |  |
| Iteration 2 (T + B + E again) | 135 | 3.24 |

* X and iteration 2 do not both fit if stages run at their caps: 5.40 + 1.44 + 3.24 = 10.08, over the $9.0 stop. The declared gates say X after E
  if <= $7.0, and iteration 2 only if <= $6.0 after E; with E at its cap both gates pass and the second one then blocks the first. Decide the
  order BEFORE renting. My reading of entry 28a: X comes first (the "better than OpenUncensored" claim cannot be made without it), and
  iteration 2 runs only if what remains after X is >= its estimated cost.
* Real stage times may come in under the caps (the whole healing session, setup, 25 minutes of training and one model's eval, ran 08:33 to
  09:24 UTC, 51 minutes), so both may fit. That is a hope, not a plan: the gate decides from measured elapsed time.
* Fallback if the gate says X no longer fits as a separate hour: serve X next to E's candidate on the same 80 GB GPU (about 19.5 GB of weights
  each, `--gpu-memory-utilization` about 0.4 each) and share the hour. This is untested on this stack and would slow both servers, so it needs
  a short rehearsal on the box before it is relied on.
