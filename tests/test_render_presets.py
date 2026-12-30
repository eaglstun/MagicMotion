"""Preset resolution without checkpoints or a GPU."""

import io
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "magicmotion"))
from args import get_args
from render_presets import RenderSettings, preset_name, render_settings


@patch.dict(os.environ, {}, clear=True)
class RenderPresetTests(unittest.TestCase):
    def test_help_lists_presets(self):
        with (
            patch.object(sys, "argv", ["inference.py", "--help"]),
            patch.object(sys, "stdout", new_callable=io.StringIO) as output,
            self.assertRaises(SystemExit) as result,
        ):
            get_args()
        self.assertEqual(result.exception.code, 0)
        self.assertIn("--preset {preview,balanced,quality}", output.getvalue())

    def test_cli_wins_over_environment(self):
        os.environ["MAGICMOTION_PRESET"] = "balanced"
        argv = ["inference.py", "--pretrained_model_name_or_path", "base"]
        with patch.object(sys, "argv", argv + ["--preset", "Quality"]):
            self.assertEqual(preset_name(get_args()), "quality")
        with patch.object(sys, "argv", argv):
            self.assertEqual(preset_name(get_args()), "balanced")

    def test_manual_defaults_and_overrides(self):
        device = torch.device("mps")
        self.assertIsNone(preset_name(None))
        self.assertEqual(render_settings(None, device), RenderSettings(50))
        os.environ.update(
            MAGICMOTION_STEPS="12",
            MAGICMOTION_DENOISING_CACHE="1",
            MAGICMOTION_CFG_CUTOFF="1",
            MAGICMOTION_MPS_INT8="1",
        )
        manual = render_settings(None, device)
        self.assertEqual(
            manual, RenderSettings(12, cache=True, cfg_cutoff=True, int8=True)
        )
        self.assertEqual(manual.suffix(), "_cached_cfg_cutoff_int8")
        self.assertEqual(render_settings("quality", device), RenderSettings(50))
        self.assertEqual(render_settings(None, device), manual)

    def test_device_and_guidance_limits(self):
        for device in ("cuda", "cpu"):
            preview = render_settings("preview", torch.device(device))
            self.assertEqual(
                preview, RenderSettings(10, cache="adaptive", cfg_cutoff=True)
            )
        os.environ["MAGICMOTION_MPS_ATTENTION"] = "0"
        mps = torch.device("mps")
        self.assertFalse(render_settings("preview", mps).windowed)
        self.assertEqual(
            render_settings("balanced", mps, dynamic_cfg=True), RenderSettings(20)
        )
        self.assertEqual(
            render_settings("balanced", mps, guidance_scale=1),
            RenderSettings(20, cache="adaptive"),
        )
