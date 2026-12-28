"""Inference-only CogVideoX attention for Apple Silicon."""

import os
import warnings
from functools import lru_cache

import torch
import torch.nn.functional as F
from diffusers.models.attention_processor import CogVideoXAttnProcessor2_0

# Each thread rotates a pair of adjacent features of both Q and K. Index
# only the video tokens, leaving the text prefix in each head untouched.
# Separate FP32 multiplies and addition match Diffusers' rounding before
# the final BF16 conversion. Contracting into an FMA changes some outputs.
_ROTARY = """
#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)
kernel void rotate_qk(device bfloat2 *q, device bfloat2 *k,
                      device const float2 *cosine, device const float2 *sine,
                      constant uint &prefix,
                      uint2 tid [[thread_position_in_grid]],
                      uint2 grid [[threads_per_grid]]) {
    const ulong i = ulong(tid.y) * (grid.x + prefix) + prefix + tid.x;
    const float2 a = float2(q[i]), b = float2(k[i]);
    const float2 c = cosine[tid.x], s = sine[tid.x] * float2(-1, 1);
    q[i] = bfloat2(a * c + a.yx * s);
    k[i] = bfloat2(b * c + b.yx * s);
}
"""


@lru_cache(maxsize=1)
def _rotary_kernel():
    return torch.mps.compile_shader(_ROTARY).rotate_qk


class MPSCogVideoXAttnProcessor(CogVideoXAttnProcessor2_0):
    """Keep dense PyTorch attention, fusing just the rotary embedding."""

    def __call__(
        self,
        attn,
        hidden_states,
        encoder_hidden_states=None,
        attention_mask=None,
        image_rotary_emb=None,
    ):
        if (
            torch.is_grad_enabled()
            or hidden_states.device.type != "mps"
            or hidden_states.dtype != torch.bfloat16
            or hidden_states.numel() == 0
            or torch.is_autocast_enabled("mps")
            or attention_mask is not None
            or attn.is_cross_attention
            or attn.norm_q is None
            or attn.norm_k is None
            or attn.inner_dim != attn.heads * 64
            or attn.inner_kv_dim != attn.inner_dim
            or image_rotary_emb is None
            or len(image_rotary_emb) != 2
            or any(
                t.shape != (hidden_states.size(1), 64)
                or t.dtype != torch.float32
                or t.device != hidden_states.device
                for t in image_rotary_emb
            )
        ):
            return super().__call__(
                attn,
                hidden_states,
                encoder_hidden_states,
                attention_mask,
                image_rotary_emb,
            )

        batch, video_tokens, _ = hidden_states.shape
        text_tokens = encoder_hidden_states.size(1)
        states = torch.cat((encoder_hidden_states, hidden_states), dim=1)

        def heads(projected):
            shape = (batch, text_tokens + video_tokens, attn.heads, 64)
            return projected.view(shape).transpose(1, 2)

        q = attn.norm_q(heads(attn.to_q(states))).contiguous()
        k = attn.norm_k(heads(attn.to_k(states))).contiguous()
        v = heads(attn.to_v(states)).contiguous()
        del states
        # Metal bindings do not check scalar types. Never reinterpret a
        # normalization layer's float32 output as packed BF16 pairs.
        if q.dtype != torch.bfloat16 or k.dtype != torch.bfloat16:
            return super().__call__(
                attn,
                hidden_states,
                encoder_hidden_states,
                attention_mask,
                image_rotary_emb,
            )
        cos, sin = image_rotary_emb
        _rotary_kernel()(
            q,
            k,
            cos.contiguous(),
            sin.contiguous(),
            text_tokens * 32,
            threads=(video_tokens * 32, batch * attn.heads),
        )
        output = F.scaled_dot_product_attention(q, k, v)
        output = output.transpose(1, 2).reshape(batch, -1, attn.inner_dim)
        output = attn.to_out[1](attn.to_out[0](output))
        return output[:, text_tokens:], output[:, :text_tokens]


def enable_mps_attention(pipe):
    """Only replace standard CogVideoX processors on the two denoisers."""
    if os.environ.get("MAGICMOTION_MPS_ATTENTION") == "0":
        return
    if not hasattr(torch.mps, "compile_shader"):
        return
    try:
        _rotary_kernel()
    except (RuntimeError, SyntaxError) as error:
        warnings.warn(
            f"Metal rotary kernel unavailable, keeping Diffusers attention: {error}"
        )
        return
    for model in (pipe.controlnet, pipe.transformer):
        for block in model.transformer_blocks:
            if type(block.attn1.processor) is CogVideoXAttnProcessor2_0:
                block.attn1.set_processor(MPSCogVideoXAttnProcessor())
