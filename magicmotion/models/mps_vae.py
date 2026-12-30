"""Inference-only spatial normalization for the tiled CogVideoX decoder."""

import os
import warnings
from functools import lru_cache
from pathlib import Path

import torch
from diffusers.models.autoencoders.autoencoder_kl_cogvideox import (
    CogVideoXCausalConv3d,
    CogVideoXSpatialNorm3D,
)
from torch import nn
from torch.nn import functional as F


def _affine(kernel, x, scale, bias):
    # Only called with contiguous BF16 tensors and integral scale factors.
    n, c, frames, height, width = x.shape
    latent_frames = scale.size(2)
    temporal = (
        (frames - 1) // (latent_frames - 1) if frames % 2 else frames // latent_frames
    )
    kernel(
        x,
        scale,
        bias,
        width // scale.size(4),
        temporal,
        latent_frames,
        frames,
        threads=(width, height, n * c * frames),
        group_size=(32, 8, 1),
    )
    return x


def _matches_pytorch(kernel):
    # Check both temporal layouts and rounding using a private generator.
    generator = torch.Generator().manual_seed(19)

    def sample(*shape):
        return torch.randn(*shape, dtype=torch.bfloat16, generator=generator).to("mps")

    for frames in (8, 9):
        z = sample(1, 16, 2 + frames % 2, 4, 7)
        x = sample(1, 128, frames, 32, 56)
        if frames % 2:
            first = F.interpolate(z[:, :, :1], scale_factor=(1, 8, 8))
            rest = F.interpolate(z[:, :, 1:], scale_factor=(4, 8, 8))
            enlarged = torch.cat([first, rest], dim=2)
        else:
            enlarged = F.interpolate(z, size=x.shape[-3:])
        weights = [sample(128, 16, 1, 1, 1) for _ in range(2)]
        scale, bias = (F.conv3d(enlarged, w) for w in weights)
        reference = x * scale + bias
        small = [F.conv3d(z, w).contiguous() for w in weights]
        if not torch.equal(_affine(kernel, x, *small), reference):
            return False
    return True


@lru_cache(maxsize=1)
def _kernel():
    if (
        not hasattr(torch.mps, "compile_shader")
        or getattr(torch.backends.mps, "get_name", lambda: "")() != "Apple M4 Max"
    ):
        return None
    try:
        source = Path(__file__).with_name("vae_affine.metal").read_text()
        kernel = torch.mps.compile_shader(source).vae_affine
        if _matches_pytorch(kernel):
            return kernel
        warnings.warn("Metal VAE output check failed, keeping Diffusers")
    except (OSError, RuntimeError, SyntaxError, ValueError) as error:
        warnings.warn(f"Metal VAE unavailable, keeping Diffusers: {error}")
    return None


def _supported_shape(f, zq):
    if f.ndim != 5 or zq.ndim != 5 or f.size(0) != 1 or zq.shape[:2] != (1, 16):
        return False
    _, _, frames, h, w = f.shape
    _, _, latent_frames, zh, zw = zq.shape
    # Limit indexing to the released model's temporal chunks and resolution.
    return (
        (latent_frames, frames) in ((2, 2), (2, 4), (2, 8), (3, 3), (3, 5), (3, 9))
        and 0 < h <= 480
        and 0 < w <= 720
        and f.numel() < 2**32
        and any((h, w) == (zh * k, zw * k) for k in (1, 2, 4, 8))
    )


class MPSDecoderNorm(CogVideoXSpatialNorm3D):
    def __init__(self, original):
        nn.Module.__init__(self)
        self.norm_layer = original.norm_layer
        self.conv_y = original.conv_y
        self.conv_b = original.conv_b
        self.training = original.training

    def forward(self, f, zq, conv_cache=None):
        if (
            torch.is_grad_enabled()
            or f.device.type != "mps"
            or zq.device != f.device
            or f.dtype != torch.bfloat16
            or zq.dtype != f.dtype
            or torch.is_autocast_enabled("mps")
            or not _supported_shape(f, zq)
            or any(
                hasattr(m, "_hf_hook") or m._forward_hooks or m._forward_pre_hooks
                for m in self.modules()
            )
        ):
            return super().forward(f, zq, conv_cache)

        # Pointwise convolutions commute with nearest-neighbor enlargement.
        # They have no temporal context to retain between decoder calls.
        scale = self.conv_y.conv(zq).contiguous()
        bias = self.conv_b.conv(zq).contiguous()
        x = self.norm_layer(f).contiguous()
        # Raw Metal buffers carry no shape or scalar type information.
        expected = (*f.shape[:2], *zq.shape[2:])
        if (
            scale.shape != expected
            or bias.shape != expected
            or x.shape != f.shape
            or any(t.dtype != f.dtype or t.device != f.device for t in (scale, bias, x))
        ):
            return super().forward(f, zq, conv_cache)
        return _affine(_kernel(), x, scale, bias), {}


def _release_tile_buffers(module, args, kwargs):
    # A new spatial tile starts with no history. Keep the allocator warm
    # between temporal chunks, but release workspaces before the next tile.
    sample = args[0] if args else kwargs.get("sample")
    cache = args[2] if len(args) > 2 else kwargs.get("conv_cache")
    if cache is None and sample is not None and sample.device.type == "mps":
        torch.mps.empty_cache()


def enable_mps_vae(vae):
    """Install before offload hooks. Only the decoder changes."""
    if os.environ.get("MAGICMOTION_MPS_VAE") == "0" or _kernel() is None:
        return
    count = 0
    for parent in vae.decoder.modules():
        for name, layer in parent.named_children():
            if (
                type(layer) is CogVideoXSpatialNorm3D
                and type(layer.norm_layer) is nn.GroupNorm
                and not hasattr(layer, "_hf_hook")
                and not layer._forward_hooks
                and not layer._forward_pre_hooks
                and all(
                    type(m) is CogVideoXCausalConv3d
                    and m.conv.kernel_size == m.conv.stride == (1, 1, 1)
                    and m.conv.padding == (0, 0, 0)
                    for m in (layer.conv_y, layer.conv_b)
                )
            ):
                setattr(parent, name, MPSDecoderNorm(layer))
                count += 1
    if count:
        vae.decoder.register_forward_pre_hook(_release_tile_buffers, with_kwargs=True)
        print(f"[ MagicMotion ] Metal VAE spatial normalization in {count} layers")
