"""Inference-only Metal projections for CogVideoX-5B feed-forward blocks."""

import os
import warnings
from functools import lru_cache
from pathlib import Path

import torch
from diffusers.models.activations import GELU
from diffusers.models.attention import FeedForward
from torch import nn
from torch.nn import functional as F

from .mps_int8 import Int8Linear


def _project(kernel, x, weight, bias):
    # One 64-thread group writes 32 rows and 64 output channels.
    out = x.new_empty((*x.shape[:-1], weight.size(0)))
    rows = x.numel() // x.size(-1)
    kernel(
        x, weight, bias, out, threads=(weight.size(0), rows // 32), group_size=(64, 1)
    )
    return out


def _matches_pytorch(lib):
    # Use a private generator and reuse the same weight storage in both
    # orientations. Test both rounding boundaries before touching a render.
    generator = torch.Generator().manual_seed(15)

    def sample(*shape):
        return torch.randn(*shape, generator=generator, dtype=torch.bfloat16).to("mps")

    x = sample(256, 3072)
    weight = sample(12288, 3072) / 64
    bias = sample(12288)
    expected = F.gelu(F.linear(x, weight, bias), approximate="tanh")
    if not torch.equal(_project(lib.expand_gelu, x, weight, bias), expected):
        return False
    weight = weight.view(3072, 12288)
    bias = sample(3072)
    return torch.equal(
        _project(lib.contract, expected, weight, bias), F.linear(expected, weight, bias)
    )


@lru_cache(maxsize=1)
def _library():
    get_name = getattr(torch.backends.mps, "get_name", None)
    if (
        not hasattr(torch.mps, "compile_shader")
        or get_name is None
        or get_name() != "Apple M4 Max"
    ):
        return None
    try:
        source = Path(__file__).with_name("feed_forward.metal").read_text()
        lib = torch.mps.compile_shader(source)
        if _matches_pytorch(lib):
            return lib
        warnings.warn("Metal feed-forward output check failed, keeping Diffusers")
    except (OSError, RuntimeError, SyntaxError, ValueError) as error:
        warnings.warn(f"Metal feed-forward unavailable, keeping Diffusers: {error}")
    return None


def _supported(net):
    # Only bypass the stock layers when both dropouts are identities.
    return (
        len(net) == 4
        and type(net[0]) is GELU
        and net[0].approximate == "tanh"
        and type(net[0].proj) in (nn.Linear, Int8Linear)
        and type(net[2]) in (nn.Linear, Int8Linear)
        and all(type(d) is nn.Dropout and d.p == 0 for d in (net[1], net[3]))
        and net[0].proj.weight.shape == (12288, 3072)
        and net[2].weight.shape == (3072, 12288)
        and net[0].proj.bias is not None
        and net[0].proj.bias.shape == (12288,)
        and net[2].bias is not None
        and net[2].bias.shape == (3072,)
    )


class MPSFeedForward(FeedForward):
    def __init__(self, original):
        # Keep the original modules and state_dict keys. Reconstructing the
        # projections here would briefly duplicate the model's weights.
        nn.Module.__init__(self)
        self.net = original.net
        self.training = original.training

    def forward(self, hidden_states, *args, **kwargs):
        x = hidden_states
        if (
            args
            or kwargs
            or torch.is_grad_enabled()
            or x.device.type != "mps"
            or torch.is_autocast_enabled("mps")
            or x.ndim != 3
            or x.shape[-1] != 3072
            # Limit the fixed-grid kernel to at most one guided clip.
            or not 0 < x.shape[0] * x.shape[1] <= 2 * 17776
            or (x.shape[0] * x.shape[1]) % 32
            or not _supported(self.net)
            or any(
                hasattr(m, "_hf_hook") or m._forward_hooks or m._forward_pre_hooks
                for m in self.net.modules()
            )
        ):
            return super().forward(x, *args, **kwargs)

        up, down = self.net[0].proj, self.net[2]
        # In particular, sequential offload may have replaced weights with
        # meta tensors. Let Diffusers invoke the hooks that materialize them.
        if not all(
            t.device == x.device and t.dtype == torch.bfloat16 and t.is_contiguous()
            for t in (x, up.bias, down.bias)
        ):
            return super().forward(x)
        for layer in (up, down):
            dtype = torch.int8 if isinstance(layer, Int8Linear) else torch.bfloat16
            if (
                layer.weight.device != x.device
                or layer.weight.dtype != dtype
                or not layer.weight.is_contiguous()
            ):
                return super().forward(x)
        lib = _library()
        if lib is None:
            return super().forward(x)
        # Unpack one projection at a time. Metal always receives BF16.
        expanded = _project(lib.expand_gelu, x, _weight(up), up.bias)
        return _project(lib.contract, expanded, _weight(down), down.bias)


def _weight(layer):
    return layer.unpack() if isinstance(layer, Int8Linear) else layer.weight


def enable_mps_feed_forward(pipe):
    if os.environ.get("MAGICMOTION_MPS_FF") == "0" or _library() is None:
        return
    for model in (pipe.controlnet, pipe.transformer):
        for block in model.transformer_blocks:
            ff = block.ff
            if (
                type(ff) is FeedForward
                and _supported(ff.net)
                and not (
                    ff._forward_hooks
                    or ff._forward_pre_hooks
                    or hasattr(ff, "_hf_hook")
                )
            ):
                block.ff = MPSFeedForward(ff)
