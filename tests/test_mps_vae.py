"""CogVideoX decoder acceleration and fallback checks without model weights."""

import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "magicmotion"))
from models import mps_vae as vae


def make_norm():
    return vae.CogVideoXSpatialNorm3D(f_channels=128, zq_channels=16).eval()


class DecoderTests(unittest.TestCase):
    @patch.dict(os.environ, MAGICMOTION_MPS_VAE="0")
    @patch.object(vae, "_kernel")
    def test_opt_out_never_compiles(self, kernel):
        vae.enable_mps_vae(None)
        kernel.assert_not_called()

    @patch.object(torch.mps, "compile_shader", create=True)
    @patch.object(torch.backends.mps, "get_name", create=True, return_value="Other")
    def test_untested_gpu_keeps_diffusers(self, _, compile_shader):
        self.assertIsNone(vae._kernel.__wrapped__())
        compile_shader.assert_not_called()

    @patch.object(
        torch.backends.mps, "get_name", create=True, return_value="Apple M4 Max"
    )
    @patch.object(torch.mps, "compile_shader", create=True)
    @patch.object(vae, "_matches_pytorch", return_value=False)
    def test_shader_failure_or_mismatch_disables_fast_path(
        self, _, compile_shader, name
    ):
        with self.assertWarnsRegex(UserWarning, "output check failed"):
            self.assertIsNone(vae._kernel.__wrapped__())
        compile_shader.side_effect = RuntimeError("compiler unavailable")
        with self.assertWarnsRegex(UserWarning, "unavailable"):
            self.assertIsNone(vae._kernel.__wrapped__())

    @patch.dict(os.environ, MAGICMOTION_MPS_VAE="1")
    @patch.object(vae, "_kernel")
    def test_only_decoder_pointwise_norms_change(self, _):
        original, hooked, temporal = make_norm(), make_norm(), make_norm()
        hooked.register_forward_hook(lambda *args: None)
        temporal.conv_y = vae.CogVideoXCausalConv3d(16, 128, kernel_size=3)
        model = SimpleNamespace(
            encoder=make_norm(), decoder=nn.Sequential(original, hooked, temporal)
        )
        keys = list(model.decoder.state_dict())
        for _ in range(2):
            vae.enable_mps_vae(model)
        self.assertIs(type(model.encoder), vae.CogVideoXSpatialNorm3D)
        self.assertIsInstance(model.decoder[0], vae.MPSDecoderNorm)
        self.assertIs(model.decoder[0].conv_y, original.conv_y)
        self.assertIs(model.decoder[1], hooked)
        self.assertIs(model.decoder[2], temporal)
        self.assertEqual(keys, list(model.decoder.state_dict()))
        self.assertEqual(len(model.decoder._forward_pre_hooks), 1)

    @patch.object(torch.mps, "empty_cache")
    def test_cache_released_only_at_mps_tile_boundaries(self, empty):
        sample = SimpleNamespace(device=torch.device("mps"))
        vae._release_tile_buffers(None, (sample,), {"conv_cache": {"history": 1}})
        vae._release_tile_buffers(None, (sample, None, {}), {})
        vae._release_tile_buffers(None, (torch.ones(1),), {})
        empty.assert_not_called()
        vae._release_tile_buffers(None, (), {"sample": sample, "conv_cache": None})
        empty.assert_called_once()

    def test_invalid_shapes_stay_on_stock_path(self):
        z = torch.empty(1, 16, 3, 3, 7)
        for shape in [(2, 128, 5, 6, 14), (1, 128, 8, 6, 14), (1, 128, 5, 6, 13)]:
            self.assertFalse(vae._supported_shape(torch.empty(shape), z))

    def test_cpu_preserves_history_and_gradients(self):
        original = make_norm()
        x = torch.randn(1, 128, 5, 6, 14, requires_grad=True)
        z = torch.randn(1, 16, 3, 3, 7)
        result = vae.MPSDecoderNorm(original)(x, z)
        torch.testing.assert_close(result, original(x, z), rtol=0, atol=0)
        result[0].sum().backward()
        self.assertIsNotNone(x.grad)

    @unittest.skipUnless(
        torch.backends.mps.is_available()
        and getattr(torch.backends.mps, "get_name", lambda: "")() == "Apple M4 Max"
        and hasattr(torch.mps, "compile_shader"),
        "requires M4 Max",
    )
    @torch.no_grad()
    def test_metal_matches_initial_and_continuation_chunks(self):
        rng = torch.get_rng_state()
        self.assertIsNotNone(vae._kernel())
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        layer = make_norm().to("mps", dtype=torch.bfloat16)
        wrapped = vae.MPSDecoderNorm(layer)
        for latent, frames, scale in [
            (3, 3, 1),
            (3, 5, 2),
            (3, 9, 8),
            (2, 4, 2),
            (2, 8, 8),
        ]:
            z = torch.randn(
                1, latent, 16, 3, 7, device="mps", dtype=torch.bfloat16
            ).transpose(1, 2)
            x = torch.randn(
                1, 128, frames, 3 * scale, 7 * scale, device="mps", dtype=torch.bfloat16
            )
            ref, _ = layer(x, z)
            actual, cache = wrapped(x, z)
            self.assertEqual(cache, {})
            torch.testing.assert_close(actual, ref, rtol=0, atol=0)

        calls = []
        layer.conv_y.register_forward_hook(lambda *args: calls.append(1))
        out, cache = wrapped(x, z)
        self.assertEqual(calls, [1])
        self.assertIn("conv_y", cache)
        torch.testing.assert_close(out, ref, rtol=0, atol=0)
