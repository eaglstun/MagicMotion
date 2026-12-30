"""Inference-only CogVideoX attention for Apple Silicon."""

import os
import warnings
from functools import lru_cache
from pathlib import Path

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


_TOKENS = 226 + 13 * 30 * 45
_HEADS_PER_GROUP = 16


def _dispatch_dense(lib, q, k, v, packed_k, packed_v, output):
    # The shader processes 16 rows per SIMD group, four groups per threadgroup.
    lib.pack_kv(k, v, packed_k, packed_v, threads=(k.numel() // 2,))
    lib.dense(
        q,
        packed_k,
        packed_v,
        output,
        threads=(((_TOKENS + 63) // 64) * 128, q.numel() // (_TOKENS * 64)),
        group_size=(128, 1),
    )


def _run_dense(lib, q, k, v, *, heads_per_group=None):
    output = torch.empty_like(q)
    if heads_per_group is None:
        _dispatch_dense(lib, q, k, v, torch.empty_like(k), torch.empty_like(v), output)
        return output

    # Each head attends to the entire sequence independently. Reuse the same
    # two buffers on the MPS stream, including across the two guidance batches.
    queries, keys, values, result = (x.flatten(0, 1) for x in (q, k, v, output))
    packed_k = torch.empty_like(keys[:heads_per_group])
    packed_v = torch.empty_like(values[:heads_per_group])
    for first in range(0, len(queries), heads_per_group):
        group = slice(first, first + heads_per_group)
        _dispatch_dense(
            lib,
            queries[group],
            keys[group],
            values[group],
            packed_k,
            packed_v,
            result[group],
        )
    return output


@lru_cache(maxsize=1)
def _dense_library():
    """Return the verified library and optional head limit without advancing render RNG."""
    get_name = getattr(torch.backends.mps, "get_name", None)
    if get_name is None or get_name() != "Apple M4 Max":
        return None
    try:
        source = Path(__file__).with_name("dense_attention.metal").read_text()
        lib = torch.mps.compile_shader(source)
        generator = torch.Generator().manual_seed(63)
        q, k, v = [
            torch.randn(
                1, 2, _TOKENS, 64, dtype=torch.bfloat16, generator=generator
            ).to("mps")
            for _ in range(3)
        ]
        reference = F.scaled_dot_product_attention(q, k, v)
        if not torch.equal(_run_dense(lib, q, k, v), reference):
            warnings.warn(
                "Dense Metal attention failed its output check, using PyTorch SDPA"
            )
            return None
    except (OSError, RuntimeError, SyntaxError, ValueError) as error:
        warnings.warn(f"Dense Metal attention unavailable, using PyTorch SDPA: {error}")
        return None

    # Verify nonzero storage offsets and buffer reuse with two small groups.
    try:
        if torch.equal(_run_dense(lib, q, k, v, heads_per_group=1), reference):
            return lib, _HEADS_PER_GROUP
    except (RuntimeError, ValueError) as error:
        warnings.warn(f"Grouped Metal attention unavailable, using all heads: {error}")
    else:
        warnings.warn("Grouped Metal attention failed its output check, using all heads")
    return lib, None


def _full_attention(q, k, v):
    # Do not bind arbitrary strides, types or sizes to the fixed-grid shader.
    if (
        q.shape[-2:] == (_TOKENS, 64)
        and q.ndim == 4
        and q.shape[:2] in ((1, 48), (2, 48))
        and q.device.type == "mps"
        and all(
            x.shape == q.shape and x.dtype == torch.bfloat16 and x.is_contiguous()
            for x in (q, k, v)
        )
    ):
        backend = _dense_library()
        if backend is not None:
            lib, heads_per_group = backend
            return _run_dense(lib, q, k, v, heads_per_group=heads_per_group)
    return F.scaled_dot_product_attention(q, k, v)


def _windowed_attention(q, k, v, text_tokens, frame_tokens):
    """Approximate preview attention without allocating a quadratic mask."""
    # Text and the conditioning frame can see the entire clip. All other
    # queries keep that prefix and a pair of frames with one neighbor on
    # either side. Every query is evaluated once, in its original order.
    prefix = text_tokens + frame_tokens
    outputs = [F.scaled_dot_product_attention(q[:, :, :prefix], k, v)]
    for start in range(prefix, q.size(2), 2 * frame_tokens):
        stop = start + 2 * frame_tokens
        left = max(prefix, start - frame_tokens)
        right = stop + frame_tokens
        if left == prefix:
            keys, values = k[:, :, :right], v[:, :, :right]
        else:
            keys = torch.cat((k[:, :, :prefix], k[:, :, left:right]), dim=2)
            values = torch.cat((v[:, :, :prefix], v[:, :, left:right]), dim=2)
        outputs.append(
            F.scaled_dot_product_attention(q[:, :, start:stop], keys, values)
        )
    return torch.cat(outputs, dim=2)


class MPSCogVideoXAttnProcessor(CogVideoXAttnProcessor2_0):
    """Fused rotary embedding with full attention or opt-in temporal windows."""

    def __init__(self, *, windowed=False):
        super().__init__()
        self.windowed = windowed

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
        # Only the released 49-frame 480x720 model has this latent grid.
        if self.windowed and video_tokens == 13 * 30 * 45:
            output = _windowed_attention(q, k, v, text_tokens, 30 * 45)
        else:
            output = _full_attention(q, k, v)
        output = output.transpose(1, 2).reshape(batch, -1, attn.inner_dim)
        output = attn.to_out[1](attn.to_out[0](output))
        return output[:, text_tokens:], output[:, :text_tokens]


def enable_mps_attention(pipe, *, windowed=None):
    """Only replace standard CogVideoX processors on the two denoisers."""
    mode = os.environ.get("MAGICMOTION_MPS_ATTENTION")
    if mode == "0":
        return
    if windowed is None:
        windowed = mode == "windowed"
    if not hasattr(torch.mps, "compile_shader"):
        return
    try:
        _rotary_kernel()
    except (RuntimeError, SyntaxError) as error:
        warnings.warn(
            f"Metal rotary kernel unavailable, keeping Diffusers attention: {error}"
        )
        return
    if windowed:
        print("[ MagicMotion ] Using approximate windowed attention for MPS previews")
    for model in (pipe.controlnet, pipe.transformer):
        blocks = model.transformer_blocks
        for index, block in enumerate(blocks):
            if type(block.attn1.processor) is CogVideoXAttnProcessor2_0:
                # Preserve the first and last six blocks and mix information
                # across the full clip every fourth block in between.
                local = windowed and 6 <= index < len(blocks) - 6 and index % 4 != 0
                block.attn1.set_processor(MPSCogVideoXAttnProcessor(windowed=local))
