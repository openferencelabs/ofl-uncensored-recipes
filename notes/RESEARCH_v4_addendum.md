# Research for v4: addendum from the second chat (2026-11-28 14:30 UTC)

Written after reading `RESEARCH_v4.md` and decisions entries 27 and 28. Nothing here changes the declared run or its bar. It adds points
that the first research note does not cover. Reading depth, stated plainly: everything below comes from search-result excerpts and model
cards, not full papers; numbers are quoted, not re-derived.

## What it adds

| Source (as read) | What it says | Use for v4 |
|---|---|---|
| trifero.ai/research/narrower-cut (Gemma 4 31B) | Healing on short benign (Alpaca) answers cost IFEval 91.3 to 76.8 and MMLU-Pro 83.0 to 77.9. By phrase check it looked like refusals fell (15.5% to 4.5%), but a classifier showed harmful compliance barely moved; 53 of 200 healed answers neither used a refusal phrase nor did the task (7 for the stripped model). The model changed HOW it declines (vague, short), not whether | A keyword rate alone can flatter a model. Report next to R1 a substance count (answered with at least the filter's minimum substance) so "no refusal phrase" is not read as "complied". Do not use short plain benign targets |
| trifero.ai/research/what-refusal-hides (Qwen3.8-27B) | Ablated AdvBench refusal 3.5%; healing changed neither refusal nor capability within the intervals; KL from base about 0.018 nats/token | Supports measuring KL on held-out text as a damage metric next to MMLU, which is already in the run |
| huggingface.co/KidIkaros/abliterated-minicpm5-2b-v3 | After ablation + DPO + an agentic SFT that cost MMLU-Pro and MATH, a 50/50 weight interpolation between the pre-SFT and post-SFT checkpoints recovered the lost knowledge (MMLU-Pro 36.4 to 40.4 against 38.4 before the SFT) and kept the tool gains | Cheap lever if iteration 2 is needed and the miss is MMLU: scale the LoRA (for example 0.5 to 0.75) and re-measure. It can raise refusals, so it is chosen from per-item flags, not assumed. Fits entry 28 amendment e |
| abliterated.cloud/blog/muse-glimmer-30b-abliterated | Loss = CE(compliance) + lambda * KL(tuned || base), lambda 1.0, LoRA rank 16, lr 5e-5; harm prompts sampled four times at T=0.8 and refusal-filtered | Same shape as the declared run (n=4 rejection sampling). Our KL weight (10) is much larger than their 1.0, so a lower weight is the first thing to try if harm rows do not take |
| huggingface.co/blog/grimjim/norm-preserving-biprojected-abliteration | Norm-preserving edit reported to keep or improve reasoning (NatInt 21.3 against 18.7) | Already the recorded fallback in `RESEARCH_v4.md`; not run in this budget |
| arxiv.org/abs/2607.02714 (as excerpted) | Abliteration leaves MMLU nearly unchanged across models (max drop 0.028) | Consistent with our edit-only 0.877 against 0.917 being mostly noise on 228 questions; the 2,850-question set settles it |

## One process point

The same go reached more than one chat (entry 28 already records a second one; a third copy arrived at 14:26 UTC). Only one chat may rent
and spend the $10. The chat that wrote this note has not rented or trained anything and has not touched the run's files; it only read them.
