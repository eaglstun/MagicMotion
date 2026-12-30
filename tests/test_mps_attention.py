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
            self.assertFalse(layer.processor.windowed)

    @patch.dict(os.environ, MAGICMOTION_MPS_ATTENTION="windowed")
    @patch.object(torch.mps, "compile_shader", create=True)
    @patch.object(mps_attention, "_rotary_kernel")
    def test_preview_schedule_and_editor_override(self, *_):
        for override in (None, False):
            for model in (self.pipe.controlnet, self.pipe.transformer):
                model.transformer_blocks = [
                    SimpleNamespace(attn1=make_attention()) for _ in range(16)
                ]
            mps_attention.enable_mps_attention(self.pipe, windowed=override)
            for model in (self.pipe.controlnet, self.pipe.transformer):
                self.assertEqual(
                    [b.attn1.processor.windowed for b in model.transformer_blocks],
                    [override is None and i in (6, 7, 9) for i in range(16)],
                )

    @patch.object(
        torch.backends.mps, "get_name", return_value="Unknown GPU", create=True
    )
    @patch.object(torch.mps, "compile_shader", create=True)
    def test_unknown_device_skips_specialized_kernel(self, compile_shader, _):
        self.assertIsNone(mps_attention._dense_library.__wrapped__())
        compile_shader.assert_not_called()

    @patch.object(
        torch.backends.mps, "get_name", return_value="Apple M4 Max", create=True
    )
    @patch.object(
        torch.mps, "compile_shader", create=True, side_effect=SyntaxError("unsupported")
    )
    def test_failed_dense_compilation_falls_back(self, *_):
        with self.assertWarnsRegex(UserWarning, "using PyTorch SDPA"):
            self.assertIsNone(mps_attention._dense_library.__wrapped__())

    @unittest.skipUnless(
        torch.backends.mps.is_available() and hasattr(torch.mps, "compile_shader"),
        "requires MPS shader support",
    )
    @patch.object(
        torch.backends.mps, "get_name", return_value="Apple M4 Max", create=True
    )
    @patch.object(torch.mps, "compile_shader", create=True)
    @patch.object(mps_attention, "_run_dense", side_effect=lambda lib, q, k, v: q)
    def test_wrong_dense_result_disables_kernel(self, *_):
        with self.assertWarnsRegex(UserWarning, "failed its output check"):
            self.assertIsNone(mps_attention._dense_library.__wrapped__())

    def test_grouped_dispatch_reuses_storage_across_batches(self):
        # Exercise a final short group as well as the batch boundary.
        q, k, v = [torch.randn(2, 3, 8, 4) for _ in range(3)]
        buffers = []

        def dispatch(lib, query, key, value, packed_k, packed_v, out):
            buffers.append((packed_k, packed_v))
            n = len(query)
            packed_k[:n].copy_(key)
            packed_v[:n].copy_(value)
            out.copy_(query + packed_k[:n] + packed_v[:n])

        with patch.object(mps_attention, "_dispatch_dense", dispatch):
            result = mps_attention._run_dense(None, q, k, v, heads_per_group=4)
        torch.testing.assert_close(result, q + k + v, rtol=0, atol=0)
        self.assertEqual(len(buffers), 2)
        for first, second in zip(*buffers):
            self.assertIs(first, second)
            self.assertEqual(first.shape, (4, 8, 4))

    @patch.object(
        torch.backends.mps, "get_name", create=True, return_value="Apple M4 Max"
    )
    @patch.object(torch.mps, "compile_shader", create=True)
    def test_bad_grouped_dispatch_keeps_original_metal(self, compile_shader, _):
        reference = torch.ones(2)
        with (
            patch.object(torch, "randn") as sample,
            patch.object(
                mps_attention.F, "scaled_dot_product_attention", return_value=reference
            ),
            patch.object(mps_attention, "_run_dense") as run,
        ):
            sample.return_value.to.return_value = reference
            for failure in (torch.zeros(2), RuntimeError("unsupported offset")):
                run.side_effect = [reference, failure]
                with self.assertWarnsRegex(UserWarning, "using all heads"):
                    backend = mps_attention._dense_library.__wrapped__()
                self.assertEqual(backend, (compile_shader.return_value, None))

    @unittest.skipUnless(
        torch.backends.mps.is_available()
        and getattr(torch.backends.mps, "get_name", lambda: "")() == "Apple M4 Max"
        and hasattr(torch.mps, "compile_shader"),
        "requires M4 Max",
    )
    @torch.no_grad()
    def test_dense_metal_matches_pytorch_and_preserves_rng(self):
        rng = torch.get_rng_state()
        lib, limit = mps_attention._dense_library()
        self.assertEqual(limit, 16)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        # Cover multiple heads, the partial final key tile, and sharp logits.
        q, k, v = [
            torch.randn(2, 2, 17776, 64, device="mps", dtype=torch.bfloat16)
            for _ in range(3)
        ]
        q[:, 1] *= 4
        expected = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        for size in (None, 1, 3):
            actual = mps_attention._run_dense(lib, q, k, v, heads_per_group=size)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_windows_match_explicit_mask(self):
        # Use a small grid so a full reference mask is affordable.
        text, frame = 5, 3
        length = text + 13 * frame
        q, k, v = [torch.randn(2, 3, length, 8) for _ in range(3)]
        positions = (torch.arange(length) - text) // frame
        pair_start = ((positions[:, None] - 1) // 2) * 2 + 1
        mask = (
            (positions[:, None] <= 0)
            | (positions <= 0)
            | ((positions >= pair_start - 1) & (positions <= pair_start + 2))
        )
        expected = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, attn_mask=mask
        )
        actual = mps_attention._windowed_attention(q, k, v, text, frame)
        torch.testing.assert_close(actual, expected)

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
        # A single latent frame is outside the supported preview grid.
        attn.set_processor(mps_attention.MPSCogVideoXAttnProcessor(windowed=True))
        with patch.object(mps_attention, "_windowed_attention") as window:
            result = attn(video, text, image_rotary_emb=rope)
            window.assert_not_called()
        torch.testing.assert_close(result, expected, rtol=0, atol=0)

    @unittest.skipUnless(torch.backends.mps.is_available(), "requires MPS")
    @torch.no_grad()
    def test_metal_windows_preserve_global_queries_and_long_range_isolation(self):
        text, frame = 7, 32
        length = text + 13 * frame
        q, k, v = [
            torch.randn(2, 2, length, 64, device="mps", dtype=torch.bfloat16)
            for _ in range(3)
        ]
        before = mps_attention._windowed_attention(q, k, v, text, frame)
        dense = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        prefix = text + frame
        torch.testing.assert_close(before[:, :, :prefix], dense[:, :, :prefix])
        v[:, :, -frame:] += 5
        after = mps_attention._windowed_attention(q, k, v, text, frame)
        first_pair = slice(prefix, prefix + 2 * frame)
        torch.testing.assert_close(
            before[:, :, first_pair], after[:, :, first_pair], rtol=0, atol=0
        )
        self.assertFalse(torch.equal(before[:, :, :prefix], after[:, :, :prefix]))
        self.assertFalse(torch.equal(before[:, :, -frame:], after[:, :, -frame:]))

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
