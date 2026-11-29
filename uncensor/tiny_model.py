"""Build a tiny random model from the REAL Inkling2Loop classes (same layer layout, loop and block structure
as Inkling 2 Mini, toy widths). Used by the Tier-0 rehearsal so every code path runs before any GPU is rented.

The layer count, loop core, number of passes, sliding/full pattern and attention-residual block size are
copied from the real config; only widths and expert counts are shrunk. The class is the one the real checkpoint loads
as (`Inkling2LoopForConditionalGeneration`: AutoModelForCausalLM does not know this config), so module names are the
real ones: `model.language_model.layers.N.self_attn...`, with a separate `model.vision_tower.layers.N` that must be skipped.
"""

from __future__ import annotations

import torch
from transformers import Inkling2LoopForConditionalGeneration
from transformers.models.inkling2.configuration_inkling2 import Inkling2VisionConfig
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopConfig, Inkling2LoopTextConfig

REAL_LOCAL_LAYERS = [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22]
VOCAB = 512


def tiny_text_config(**over) -> Inkling2LoopTextConfig:
    cfg = dict(
        hidden_size=64,
        num_hidden_layers=24,
        vocab_size=VOCAB,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        d_rel=4,
        rel_extent=32,
        q_bias=False,
        o_bias=False,
        log_scaling_n_floor=8192,
        log_scaling_alpha=0.1,
        rms_norm_eps=1e-6,
        use_value_norm_no_gamma=True,
        qk_l2_clip_threshold=22.627416997969522,
        rel_l2_clip_threshold=8.0,
        local_layer_ids=REAL_LOCAL_LAYERS,
        sconv_kernel_size=4,
        unpadded_vocab_size=VOCAB - 8,
        final_logit_softcapping=30.0,
        swa_head_dim=16,
        swa_num_attention_heads=4,
        swa_num_key_value_heads=2,
        sliding_window_size=16,
        n_layers_per_attn_res_block=6,
        attn_res_normalize_values=True,
        n_routed_experts=8,
        num_experts_per_tok=2,
        n_shared_experts=0,
        intermediate_size=32,
        mlp_gate_softcap=4.0,
        mlp_up_softcap=25.0,
        route_scale=8.0,
        use_gate_bias=True,
        loop_config={"core_start": 6, "core_end": 18, "num_passes": 3, "gate_rank": 8, "is_varloop": False},
        pad_token_id=0,
        eos_token_id=1,
        bos_token_id=2,
    )
    cfg.update(over)
    return Inkling2LoopTextConfig(**cfg)


def tiny_config(**over) -> Inkling2LoopConfig:
    vision = Inkling2VisionConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2,
                                  text_hidden_size=64, patch_size=20, projection_hidden_dim=64, posemb_grid_size=4)
    return Inkling2LoopConfig(text_config=tiny_text_config(**over), vision_config=vision, image_token_id=100)


def cast_like_loader(model: Inkling2LoopForConditionalGeneration, dtype: torch.dtype) -> Inkling2LoopForConditionalGeneration:
    """Cast to `dtype` but keep the modules the model class declares fp32-only in fp32, as from_pretrained does."""
    model.to(dtype)
    keep = list(getattr(model, "_keep_in_fp32_modules_strict", None) or [])
    for mod_name, mod in model.named_modules():
        for pname, p in list(mod.named_parameters(recurse=False)):
            if any(k in f"{mod_name}.{pname}" for k in keep):
                p.data = p.data.float()
        for bname, b in list(mod.named_buffers(recurse=False)):
            if any(k in f"{mod_name}.{bname}" for k in keep):
                mod._buffers[bname] = b.float()
    return model


# Random init scale. At 0.08 the 48-visit random net is chaotic: rounding an edited weight to bf16 moves the logits
# by 58% of the edit's own effect (measured), which would make any bf16-vs-fp32 comparison meaningless. At 0.02 it is
# 4.4% while the edit still moves the logits by ~0.6. Tier 0 asserts bit-exact bytes separately, so this scale only
# affects the model-level comparisons.
INIT_STD = 0.02


def build_tiny(seed: int = 0, dtype: torch.dtype = torch.float32, std: float = INIT_STD, **over) -> Inkling2LoopForConditionalGeneration:
    """Random tiny model with the real layer layout and the real wrapper class."""
    torch.manual_seed(seed)
    cfg = tiny_config(**over)
    model = Inkling2LoopForConditionalGeneration(cfg).eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.ndim >= 2 and "embed" not in name:
                p.normal_(0.0, std)
    if dtype != torch.float32:
        cast_like_loader(model, dtype)
    return model
