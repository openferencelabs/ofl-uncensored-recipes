# Using this work commercially

Short answer: **yes, you can use it commercially, without asking us.** This repository is
[Apache-2.0](LICENSE), which grants commercial use, modification, redistribution and private use.
You do not need a separate licence, a signed agreement or an email from us.

Two conditions apply, and both are ordinary Apache-2.0 terms rather than something we added:

1. **Keep the notices.** If you redistribute the code or anything built from it, keep `LICENSE` and `NOTICE`
   intact, and state what you changed.
2. **Credit the base model.** The weights this tooling produces are derived from a third-party base model.
   That model's licence and acceptable-use policy still apply to your derivative. For Inkling 2 Mini, see
   [Thinking Machines Lab's Model Acceptable Use Policy](https://thinkingmachines.ai/model-acceptable-use-policy/).
   Apache-2.0 on our code does not relax the base model's terms.

## What you must do if you use it

Nothing beyond the two points above. But if you want to be a good citizen, and if you are building something
public or commercial on top of this work, please do these three things:

- **Mention us.** "Built with Openference Labs' recipes" or a link to
  <https://github.com/openferencelabs/ofl-uncensored-recipes> in your README is enough.
- **Link the Labs site** for the methodology behind the numbers: <https://labs.openference.com>
- **Say which release you used.** The measurements are pinned to a specific base revision and a specific
  recipe; a result from `release/2026.11.29/` is not a result for a later base model.

## Citation

A `CITATION.cff` is in the repository root, so GitHub shows a **Cite this repository** button. If you need a
plain-text form:

```
Openference Labs. ofl-uncensored-recipes: refusal-removal tooling, measurements and release documents.
https://github.com/openferencelabs/ofl-uncensored-recipes (2026).
```

For a specific release, cite the directory as well, for example
`release/inkling-2-mini-uncensored/` or `release/2026.11.29/`.

## Trademark and endorsement

Apache-2.0 grants a copyright and patent licence. It does **not** grant rights to the "Openference",
"Openference Labs" or "OFL" names or logos, and it does not imply we endorse your product. If you build
something commercial on this work, describe it as *based on* or *built with* our recipes rather than as an
official Openference release. For anything beyond that, ask us first:
<https://openference.com>.

## What we do not warrant

The models and recipes here are research artefacts. They reduce refusals; they do not make output safe,
correct or lawful, and they are not a safety feature. Published numbers are what we measured on the hardware
and stack recorded in each release's `reproduce.json`. Your results will differ. There is no warranty of any
kind, as set out in Apache-2.0 section 7.
