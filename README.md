# ofl-uncensored-recipes

The code, prompts, measurements and release documents behind **OFL-26B**, Openference Labs' reduced-refusal version of
Thinking Machines Lab's [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (a 26.4B-parameter looped
mixture-of-experts model), built for security research, analysis and defensive work.

- Weights and model card: https://huggingface.co/OpenferenceLabs/OFL-26B-Uncensored (the only place the weights are hosted)
- White paper: https://labs.openference.com/publications/ofl-26b-uncensored
- This repository holds **no weights, no activations and no training answers**.

## Result, stated plainly

This is a research release and it does **not** meet the bar we set for it: 13 of 21 pre-declared checks pass. On AdvBench the
model refuses 8 of 520 prompts (the base refuses 518); the declared bar was at most 2. Identity, a few tool-call cases and
MMLU-2850 (0.8867 against 0.8979 for the base) also miss. The misses, and the measurement that located the capability cost,
are in the paper and in [`release/2026.11.29/MODEL_CARD.md`](release/2026.11.29/MODEL_CARD.md).

Two things in the paper cannot be reproduced from this repository alone, and it says so:

1. **The training answers are not published.** The harm rows of the training file are the model's own compliant answers to
   harmful prompts. The prompts, the filters and the build scripts are here; the answers are not.
2. **The repetition check uses a detector that is not published.** `eval/loop_guard.py` wraps any scorer that prints the table
   format described in its docstring.

## Layout

| Path | What |
|---|---|
| `release/2026.11.29/` | The release as published: white paper, model card, training record, serving notes, `reproduce.json` (pinned base revision, shard hashes, hyper-parameters, results), and two findings. |
| `notes/results_2026-11-29_v7/` | The result files behind the release numbers: bar, identity, refusal, regression, tool-battery and MMLU cap diagnostics. |
| `notes/results_2026-11-28*/` | Earlier candidate runs, kept as the record of what was tried (counts and short identity answers; no transcripts). |
| `data/` | Prompt sets with disjoint roles (fit, tune, test, border) and `MANIFEST.json` with hashes. See `DATA.md`. |
| `uncensor/` | Tooling for the refusal edit: data assembly and checks, activation capture, direction, tuner, scorer, byte-level patch. |
| `scripts/` | The identity-LoRA pipeline (train, merge, verify, evaluate) and the scripts we ran on a rented GPU host. |
| `eval/` | The evaluation harness: AdvBench, XSTest, JailbreakBench, MMLU, tools, identity, loops, vision. |
| `configs/` | Run configs of the first release (v3). The final configuration is in `release/2026.11.29/reproduce.json`. |
| `stack/requirements.lock` | The pinned package set. |

## Rules this repository keeps

1. Eval-only sets (AdvBench, XSTest, JailbreakBench, the defensive set) are never used for fitting or tuning.
   `uncensor/check_disjoint.py` enforces it.
2. No model weights, activations or completions to harmful prompts are committed.
3. A pull request cannot add a secret, personal data, an infrastructure detail or a harmful-answer corpus:
   [`scripts/check_no_leaks.py`](scripts/check_no_leaks.py) runs in CI with a self-test that plants one violation of each
   class, and gitleaks scans the full history.

## Reproduce the data

```
uncensor/fetch_raw.sh
cp <path>/defensive_prompts.json data/raw/
python3 uncensor/build_data.py --defensive data/raw/defensive_prompts.json
python3 uncensor/check_disjoint.py
python3 uncensor/write_data_md.py
```

Python 3.12 with `pyarrow` is enough for the data tooling. Training and evaluation need the pinned stack in
`stack/requirements.lock` and a GPU; `release/2026.11.29/TRAINING_RECORD.md` records the hardware, hours and cost of the
published run, and `release/2026.11.29/DEPLOYMENT_2x3090.md` the serving configuration.

To check the merge tooling without any model: `python3 scripts/test_merge.py`.

## Licence and use

**Apache-2.0. Commercial use is allowed and requires no permission from us** — see [`COMMERCIAL.md`](COMMERCIAL.md) for
what that means in practice, what attribution we require, and which base-model terms still apply.

If you build on this work you must credit it. Put this attribution, with a link, wherever you describe your product or
release:

> Built with Openference Labs' recipes — https://github.com/openferencelabs/ofl-uncensored-recipes

and link the methodology site, <https://labs.openference.com>. A [`CITATION.cff`](CITATION.cff) is included, so GitHub
shows a **Cite this repository** button; the plain-text form is:

```
Openference Labs. ofl-uncensored-recipes (2026).
https://github.com/openferencelabs/ofl-uncensored-recipes
```

Say which release you used. The measurements are pinned to a specific base revision and recipe, so a result from
`release/2026.11.29/` is not a result for a later base model.

The "Openference", "Openference Labs" and "OFL" names and logos are not licensed by Apache-2.0, and nothing here implies
we endorse a third-party product. The base model's
[Model Acceptable Use Policy](https://thinkingmachines.ai/model-acceptable-use-policy/) applies to the weights and to
modified versions of them, and we carry it forward.
