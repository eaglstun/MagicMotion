"""Weight-only quantization checks that do not require checkpoints."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from accelerate import cpu_offload
from diffusers.models.attention import FeedForward
from diffusers.models.transformers.cogvideox_transformer_3d import CogVideoXBlock
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "magicmotion"))
from models import mps_feed_forward as ff
from models.mps_int8 import Int8Linear, quantize_denoisers


def tiny_model():
    block = (
        CogVideoXBlock(
            dim=64, num_attention_heads=4, attention_head_dim=16, time_embed_dim=32
        )
        .bfloat16()
        .eval()
    )
    return SimpleNamespace(transformer_blocks=[block])


class Int8Tests(unittest.TestCase):
    @torch.no_grad()
    def test_groups_round_independently_and_preserve_original(self):
        layer = nn.Linear(128, 2, dtype=torch.bfloat16).eval()
        layer.weight.zero_()
        layer.weight[0, :5] = torch.tensor([127, -127, -1.5, 0.5, 2.5])
        layer.weight[0, 64:66] = torch.tensor([0.127, -0.127])
        original = layer.weight.clone()
        packed = Int8Linear(layer)
        self.assertFalse(packed.training)
        self.assertIs(packed.bias, layer.bias)
        self.assertTrue(torch.equal(layer.weight, original))
        self.assertEqual(packed.weight.dtype, torch.int8)
        self.assertEqual(packed.weight[0, :5].tolist(), [127, -127, -2, 0, 2])
        self.assertEqual(packed.weight[0, 64:66].tolist(), [127, -127])
        self.assertEqual(packed.weight.nbytes + packed.scale.nbytes, 256 + 16)
        restored = packed.unpack()
        self.assertEqual(restored.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(restored[1], original[1]))
        self.assertTrue(torch.equal(restored[0, 64:], original[0, 64:]))
        x = torch.randn(2, 4, 128, dtype=torch.bfloat16)
        torch.testing.assert_close(
            packed(x), F.linear(x, restored, layer.bias), rtol=0, atol=0
        )

    @torch.no_grad()
    def test_pack_only_supported_projections_once(self):
        pipe = SimpleNamespace(controlnet=tiny_model(), transformer=tiny_model())
        block = pipe.transformer.transformer_blocks[0]
        block.attn1.to_k.register_forward_hook(lambda *args: None)
        block.attn1.to_v.float()
        block.attn1.to_q = nn.Linear(63, 64, dtype=torch.bfloat16)
        self.assertEqual(quantize_denoisers(pipe), 9)
        self.assertEqual(quantize_denoisers(pipe), 0)
        for layer in (
            block.attn1.to_q,
            block.attn1.to_k,
            block.attn1.to_v,
            block.norm1.linear,
        ):
            self.assertIs(type(layer), nn.Linear)
        self.assertIsInstance(block.ff.net[0].proj, Int8Linear)
        self.assertIsInstance(block.attn1.to_out[0], Int8Linear)
        self.assertIsInstance(
            pipe.controlnet.transformer_blocks[0].attn1.to_q, Int8Linear
        )

    @torch.no_grad()
    def test_sequential_offload_moves_scale_and_weights_together(self):
        layer = Int8Linear(nn.Linear(64, 4, bias=False, dtype=torch.bfloat16))
        x = torch.randn(3, 64, dtype=torch.bfloat16)
        expected = layer(x)
        cpu_offload(layer, torch.device("cpu"))
        for _ in range(2):
            torch.testing.assert_close(layer(x), expected, rtol=0, atol=0)
            self.assertTrue(layer.weight.is_meta and layer.scale.is_meta)

    @unittest.skipUnless(
        torch.backends.mps.is_available()
        and getattr(torch.backends.mps, "get_name", lambda: "")() == "Apple M4 Max"
        and hasattr(torch.mps, "compile_shader"),
        "requires M4 Max",
    )
    @torch.no_grad()
    def test_metal_receives_unpacked_bf16_and_matches_fallback(self):
        with torch.device("meta"):
            layer = FeedForward(
                3072, activation_fn="gelu-approximate", final_dropout=True
            )
        layer = layer.bfloat16().to_empty(device="cpu").eval()
        for param in layer.parameters():
            param.normal_(std=0.02)
        layer.net[0].proj = Int8Linear(layer.net[0].proj)
        layer.net[2] = Int8Linear(layer.net[2])
        layer.to("mps")
        x = torch.randn(2, 128, 3072, device="mps", dtype=torch.bfloat16)
        expected = layer(x)
        with patch.object(ff, "_project", wraps=ff._project) as project:
            result = ff.MPSFeedForward(layer)(x)
            self.assertEqual(project.call_count, 2)
            for call in project.call_args_list:
                self.assertEqual(call.args[2].dtype, torch.bfloat16)
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
