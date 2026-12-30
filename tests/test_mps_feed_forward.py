"""Feed-forward dispatch and parity checks, without downloaded model weights."""

import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from diffusers.models.attention import FeedForward

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "magicmotion"))
from models import mps_feed_forward as ff


def block(**kwargs):
    # Check installation on real CogVideoX dimensions without allocating the weights.
    with torch.device("meta"):
        layer = FeedForward(
            3072, activation_fn="gelu-approximate", final_dropout=True, **kwargs
        )
    return SimpleNamespace(ff=layer)


def pipeline(*blocks):
    return SimpleNamespace(
        transformer=SimpleNamespace(transformer_blocks=blocks),
        controlnet=SimpleNamespace(transformer_blocks=[block()]),
    )


class FeedForwardTests(unittest.TestCase):
    def test_supported_shapes_before_and_after_guidance_cutoff(self):
        for shape in [(2, 17776, 3072), (1, 17776, 3072), (1, 32, 3072)]:
            self.assertTrue(ff._supported_shape(torch.Size(shape)), shape)
        for shape in [
            (1, 0, 3072), (1, 16, 3072), (1, 17775, 3072), (2, 8888, 3072),
            (4, 17776, 3072), (1, 17776, 1024), (17776, 3072),
        ]:
            self.assertFalse(ff._supported_shape(torch.Size(shape)), shape)

    @patch.dict(os.environ, MAGICMOTION_MPS_FF="0")
    @patch.object(ff, "_library")
    def test_opt_out_never_compiles(self, library):
        pipe = pipeline(block())
        ff.enable_mps_feed_forward(pipe)
        library.assert_not_called()
        self.assertIs(type(pipe.controlnet.transformer_blocks[0].ff), FeedForward)

    @patch.object(torch.backends.mps, "get_name", create=True, return_value="Other GPU")
    @patch.object(torch.mps, "compile_shader", create=True)
    def test_untested_gpu_keeps_pytorch(self, compile_shader, _):
        self.assertIsNone(ff._library.__wrapped__())
        compile_shader.assert_not_called()

    @patch.object(
        torch.backends.mps, "get_name", create=True, return_value="Apple M4 Max"
    )
    @patch.object(torch.mps, "compile_shader", create=True)
    @patch.object(ff, "_matches_pytorch", return_value=False)
    def test_bad_shader_falls_back(self, check, compile_shader, _):
        with self.assertWarnsRegex(UserWarning, "output check failed"):
            self.assertIsNone(ff._library.__wrapped__())
        check.assert_called_once()
        compile_shader.side_effect = SyntaxError("no MPP")
        with self.assertWarnsRegex(UserWarning, "unavailable"):
            self.assertIsNone(ff._library.__wrapped__())

    @patch.dict(os.environ, MAGICMOTION_MPS_FF="1")
    @patch.object(ff, "_library")
    def test_install_preserves_modules_and_skips_incompatible_layers(self, _):
        standard = block()
        original = standard.ff.eval()
        hooked = block()
        hooked.ff.register_forward_hook(lambda *args: None)
        custom = block()
        custom.ff = torch.nn.Identity()
        others = [
            hooked,
            custom,
            block(bias=False),
            block(dropout=0.1),
            block(inner_dim=32),
        ]
        unchanged = [b.ff for b in others]
        pipe = pipeline(standard, *others)
        ff.enable_mps_feed_forward(pipe)
        self.assertIsInstance(standard.ff, ff.MPSFeedForward)
        self.assertIsInstance(
            pipe.controlnet.transformer_blocks[0].ff, ff.MPSFeedForward
        )
        self.assertIs(standard.ff.net, original.net)
        self.assertEqual(standard.ff.state_dict().keys(), original.state_dict().keys())
        self.assertFalse(standard.ff.training)
        self.assertEqual([b.ff for b in others], unchanged)

    @patch.object(ff, "_project")
    def test_cpu_and_autograd(self, project):
        layer = FeedForward(8, activation_fn="gelu-approximate", final_dropout=True)
        wrapped = ff.MPSFeedForward(layer)
        x = torch.randn(1, 32, 8, requires_grad=True)
        with torch.no_grad():
            torch.testing.assert_close(wrapped(x), layer(x), rtol=0, atol=0)
        wrapped(x).sum().backward()
        self.assertIsNotNone(x.grad)
        project.assert_not_called()

    @unittest.skipUnless(
        torch.backends.mps.is_available()
        and getattr(torch.backends.mps, "get_name", lambda: "")() == "Apple M4 Max"
        and hasattr(torch.mps, "compile_shader"),
        "requires M4 Max",
    )
    @torch.no_grad()
    def test_projections_match_and_ineligible_inputs_use_diffusers(self):
        rng = torch.get_rng_state()
        self.assertIsNotNone(ff._library())
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        layer = block().ff.to(dtype=torch.bfloat16).to_empty(device="mps").eval()
        for param in layer.parameters():
            param.normal_(std=0.02)
        wrapped = ff.MPSFeedForward(layer)
        x = torch.randn(2, 128, 3072, device="mps", dtype=torch.bfloat16)
        with patch.object(ff, "_project", wraps=ff._project) as project:
            for sample in (x, torch.randn(1, 17776, 3072, device="mps", dtype=x.dtype)):
                torch.testing.assert_close(wrapped(sample), layer(sample), rtol=0, atol=0)
                self.assertEqual(project.call_count, 2)
                project.reset_mock()
            for sample in (x[:, :-1].contiguous(), x[:, ::2]):
                torch.testing.assert_close(
                    wrapped(sample), layer(sample), rtol=0, atol=0
                )
            with torch.enable_grad():
                self.assertTrue(wrapped(x).requires_grad)
            calls = []
            layer.net[0].proj.register_forward_hook(lambda *args: calls.append(1))
            wrapped(x)
            self.assertEqual(calls, [1])
            project.assert_not_called()


if __name__ == "__main__":
    unittest.main()
