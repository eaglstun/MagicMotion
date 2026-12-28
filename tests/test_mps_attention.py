"""CogVideoX attention checks. The CPU tests need no checkpoints or Metal device."""

import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from diffusers.models.attention_processor import Attention, CogVideoXAttnProcessor2_0
from diffusers.models.embeddings import apply_rotary_emb

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "magicmotion"))
from models import mps_attention


def make_attention():
    return Attention(
        query_dim=128,
        heads=2,
        dim_head=64,
        qk_norm="layer_norm",
        eps=1e-6,
        bias=True,
        processor=CogVideoXAttnProcessor2_0(),
    ).eval()


class AttentionTests(unittest.TestCase):
    def setUp(self):
        self.attn = make_attention()
        self.other = make_attention()
        self.pipe = SimpleNamespace(
            transformer=SimpleNamespace(
                transformer_blocks=[SimpleNamespace(attn1=self.attn)]
            ),
            controlnet=SimpleNamespace(
                transformer_blocks=[SimpleNamespace(attn1=self.other)]
            ),
        )

    @patch.dict(os.environ, MAGICMOTION_MPS_ATTENTION="0")
    @patch.object(mps_attention, "_rotary_kernel")
    def test_opt_out_never_compiles(self, compile_kernel):
        mps_attention.enable_mps_attention(self.pipe)
        compile_kernel.assert_not_called()
        self.assertIs(type(self.attn.processor), CogVideoXAttnProcessor2_0)

    @patch.dict(os.environ, MAGICMOTION_MPS_ATTENTION="1")
    @patch.object(torch.mps, "compile_shader", create=True)
    @patch.object(mps_attention, "_rotary_kernel")
    def test_enables_both_denoisers_with_one_compile(self, compile_kernel, _):
        mps_attention.enable_mps_attention(self.pipe)
        compile_kernel.assert_called_once()
        for layer in (self.attn, self.other):
            self.assertIsInstance(
                layer.processor, mps_attention.MPSCogVideoXAttnProcessor
            )

    @patch.dict(os.environ, MAGICMOTION_MPS_ATTENTION="1")
    @patch.object(torch.mps, "compile_shader", create=True)
    @patch.object(mps_attention, "_rotary_kernel", side_effect=SyntaxError("no bfloat"))
    def test_unsupported_compiler_keeps_stock_processor(self, *_):
        with self.assertWarnsRegex(UserWarning, "keeping Diffusers"):
            mps_attention.enable_mps_attention(self.pipe)
        self.assertIs(type(self.attn.processor), CogVideoXAttnProcessor2_0)
        self.assertIs(type(self.other.processor), CogVideoXAttnProcessor2_0)

    @patch.dict(os.environ, MAGICMOTION_MPS_ATTENTION="1")
    @patch.object(torch.mps, "compile_shader", create=True)
    @patch.object(mps_attention, "_rotary_kernel")
    @torch.no_grad()
    def test_custom_processor_is_preserved_and_cpu_falls_back(self, kernel, _):
        custom = object()
        self.other.set_processor(custom)
        inputs = (torch.randn(1, 11, 128), torch.randn(1, 3, 128))
        expected = self.attn(*inputs)
        mps_attention.enable_mps_attention(self.pipe)
        self.assertIs(self.other.processor, custom)
        self.assertIsInstance(
            self.attn.processor, mps_attention.MPSCogVideoXAttnProcessor
        )
        torch.testing.assert_close(self.attn(*inputs), expected, rtol=0, atol=0)
        kernel.return_value.assert_not_called()

    @unittest.skipUnless(
        torch.backends.mps.is_available() and hasattr(torch.mps, "compile_shader"),
        "requires MPS shader support",
    )
    @torch.no_grad()
    def test_metal_rotary_preserves_text_and_matches_diffusers(self):
        torch.manual_seed(16)
        shape = (2, 3, 71, 64)
        q, k = [
            torch.randn(shape, dtype=torch.bfloat16, device="mps") for _ in range(2)
        ]
        c, s = [torch.randn(64, 64, device="mps") for _ in range(2)]
        expected = [x.clone() for x in (q, k)]
        for x in expected:
            x[:, :, 7:] = apply_rotary_emb(x[:, :, 7:], (c, s))
        mps_attention._rotary_kernel()(q, k, c, s, 7 * 32, threads=(64 * 32, 6))
        torch.testing.assert_close([q, k], expected, rtol=0, atol=0)

    @unittest.skipUnless(
        torch.backends.mps.is_available() and hasattr(torch.mps, "compile_shader"),
        "requires MPS shader support",
    )
    @torch.no_grad()
    def test_metal_layer_matches_video_and_text(self):
        attn = self.attn.to("mps", dtype=torch.bfloat16)
        video = torch.randn(2, 1350, 128, device="mps", dtype=torch.bfloat16)
        text = torch.randn(2, 226, 128, device="mps", dtype=torch.bfloat16)
        angles = torch.randn(1350, 64, device="mps")
        rope = (angles.cos(), angles.sin())
        expected = attn(video, text, image_rotary_emb=rope)
        attn.set_processor(mps_attention.MPSCogVideoXAttnProcessor())
        with patch.object(
            mps_attention, "_rotary_kernel", wraps=mps_attention._rotary_kernel
        ) as kernel:
            result = attn(video, text, image_rotary_emb=rope)
            kernel.assert_called_once()
        torch.testing.assert_close(result, expected, rtol=0, atol=0)

    @unittest.skipUnless(torch.backends.mps.is_available(), "requires MPS")
    @patch.object(mps_attention, "_rotary_kernel")
    def test_metal_with_gradients_keeps_diffusers(self, kernel):
        attn = self.attn.to("mps", dtype=torch.bfloat16)
        video = torch.randn(1, 32, 128, device="mps", dtype=torch.bfloat16)
        text = torch.randn(1, 7, 128, device="mps", dtype=torch.bfloat16)
        angles = torch.randn(32, 64, device="mps")
        attn.set_processor(mps_attention.MPSCogVideoXAttnProcessor())
        output, _ = attn(video, text, image_rotary_emb=(angles.cos(), angles.sin()))
        self.assertTrue(output.requires_grad)
        kernel.assert_not_called()
