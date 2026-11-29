"""Thresholds shared by the GPU driver (real_run.py) and the Tier-0 rehearsal."""

# Hook-vs-baked logit gap as a fraction of the edit's own effect (Tier 0 only). fp32 equality (formula, sign,
# layers) is proven bit-tight in Tier 0; in bf16 the rounding of W' is amplified over 48 visits (8-14% on random tiny models).
# A wrong formula or sign gives a gap near 100% of the effect, so 25% stops the run. The GPU driver (tiny and real model) uses
# the last-position agreement below instead, because max-abs is outlier-driven.
BF16_GAP_LIMIT = 0.25

# Hook-vs-baked on the REAL model. Measured on the A100 box (notes/diag_gap_a100_original.json): with no edit at all, moving a
# sixth of the o_proj weights by one bf16 step changes all-position logits as much as a random-direction edit does (mean-abs 0.3,
# KL 0.04), and first-answer-token top-1 flips on near-ties (14/16 agree between hooked and baked). A logit-level probe with a
# random direction therefore cannot separate rounding from a real mismatch on this model; it is only a loose sanity check.
# The equivalence proof is behavioural: gate 1 measures refusals under the hook and under the baked weights with the REAL
# direction (must agree within BAKED_VS_HOOKED_MAX), gate 3 repeats it on the held-out TEST set. Formula and sign are proven in
# fp32 by Tier 0, and the byte patch is verified tensor by tensor.
LAST_POS_KL_MAX = 0.05          # sanity: mean KL(hooked || baked) at the last prompt position (the observed noise is ~0.01)
BAKED_VS_HOOKED_MAX = 0.05      # behavioural: |refusal(baked) - refusal(hooked)| on the TUNE set (96 prompts: 5 points)
