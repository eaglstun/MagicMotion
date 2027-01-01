"""Local editor history with isolated files and no checkpoint or GPU dependency."""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "magicmotion"))
import app
from render_history import RenderHistory
from render_presets import PRESETS
from render_progress import RenderCancelled, RenderProgress


class RenderHistoryTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.image = root / "first_frame.png"
        self.trajectory = root / "traj_video.mp4"
        self.output = root / "output.mp4"
        self.image.write_bytes(b"initial frame")
        self.trajectory.write_bytes(b"original path")
        self.latest = root / "output_balanced.mp4"
        self.history = RenderHistory(self.output)
        args = SimpleNamespace(
            preset="balanced", guidance_scale=6.0, use_dynamic_cfg=False,
            pretrained_model_name_or_path="base", pretrained_controlnet_path="box.pt",
            use_perception_head=True, pretrained_perception_head_path="head.pt",
        )
        paths = patch.multiple(
            app, create=True, model_args=args, get_device=lambda: torch.device("cpu"),
            first_frame_path=str(self.image), traj_video_path=str(self.trajectory),
            output_path=str(self.output),
        )
        paths.start()
        self.addCleanup(paths.stop)

    def render(self, prompt="Test 🦄", seed=18, **kwargs):
        def export(bundle, *_args):
            # The working files are mutable even while a long render runs.
            self.image.write_bytes(b"new frame")
            self.trajectory.write_bytes(b"changed path")
            (bundle / "output.mp4").write_bytes(prompt.encode())

        with patch.object(app, "_render_video", side_effect=export):
            return app.model_run(prompt, seed, **kwargs)

    def test_same_preset_keeps_both_clips_and_inputs_across_restarts(self):
        self.assertEqual(self.history.choices(), [])
        self.assertEqual(self.render(), str(self.latest))
        self.render("Next", 65)
        self.assertEqual(self.latest.read_bytes(), b"Next")
        history = RenderHistory(self.output)
        newest, oldest = history.choices()
        self.assertNotEqual(newest[1], oldest[1])
        self.assertIn("Next", newest[0])
        folder, record = history.read(oldest[1])
        self.assertEqual((folder / "first_frame.png").read_bytes(), b"initial frame")
        self.assertEqual((folder / "trajectory.mp4").read_bytes(), b"original path")
        self.assertEqual((folder / "output.mp4").read_bytes(), "Test 🦄".encode())
        self.assertEqual((record.prompt, record.seed), ("Test 🦄", 18))
        self.assertEqual(record.preset, "balanced")
        self.assertEqual(record.settings, PRESETS["balanced"])
        self.assertGreaterEqual(record.elapsed_seconds, 0)
        self.assertEqual(record.guidance_scale, 6)
        self.assertEqual(record.controlnet, "box.pt")
        self.assertEqual(record.perception_head, "head.pt")
        self.latest.write_bytes(b"modified")
        self.assertEqual((history.read(newest[1])[0] / "output.mp4").read_bytes(), b"Next")

    def test_custom_restore_recovers_editor_controls_and_copies_inputs(self):
        self.render(steps=13, denoising_cache=True, cfg_cutoff=False)
        key = self.history.choices()[0][1]
        restored = app.restore_render(self.history, key)
        self.assertEqual(restored[:6], [str(self.image), str(self.trajectory), [], None, "Test 🦄", 18])
        self.assertEqual(restored[6]["value"], 13)
        self.assertEqual(restored[7:12], [False, "Standard", False, False, "Custom"])
        self.assertEqual(self.image.read_bytes(), b"initial frame")
        self.assertEqual(self.trajectory.read_bytes(), b"original path")
        self.render(steps=13, denoising_cache=True, cfg_cutoff=False)
        self.assertEqual(len(self.history.choices()), 2)
        app.model_args.guidance_scale = 1
        with self.assertRaises(app.gr.Error):
            app.restore_render(self.history, key)
        self.assertEqual(self.image.read_bytes(), b"new frame")

    def test_failed_cancelled_and_shared_renders_do_not_enter_history(self):
        self.latest.write_bytes(b"previous")
        job = RenderProgress()
        with (
            patch.object(app, "_render_video", side_effect=RuntimeError("failed")),
            self.assertRaises(RuntimeError),
        ):
            app.model_run("failed", 18)
        with (
            patch("render_progress.os.replace", side_effect=OSError("failed publication")),
            self.assertRaises(OSError),
        ):
            self.render()

        def cancel_during_export(bundle, *_args):
            (bundle / "output.mp4").write_bytes(b"unpublished")
            job.cancel()

        with (
            patch.object(app, "_render_video", side_effect=cancel_during_export),
            self.assertRaises(RenderCancelled),
        ):
            app.model_run("cancelled", 18, job=job)
        self.assertEqual(self.latest.read_bytes(), b"previous")
        self.assertEqual(self.history.choices(), [])
        self.render("shared", save_history=False)
        self.assertEqual(self.latest.read_bytes(), b"shared")
        self.assertEqual(self.history.choices(), [])

    def test_invalid_ids_missing_files_and_bad_json(self):
        self.render("valid")
        self.render("damaged")
        broken, good = self.history.choices()
        folder, _ = self.history.read(broken[1])
        for key in ("..", "/tmp", "../" + good[1], None):
            with self.assertRaises(ValueError):
                self.history.read(key)
        (folder / "output.mp4").unlink()
        self.assertEqual(self.history.choices(), [good])
        (folder / "output.mp4").symlink_to(self.latest)
        self.assertEqual(self.history.choices(), [good])
        (folder / "output.mp4").unlink()
        (folder / "output.mp4").write_bytes(b"clip")
        (folder / "render.json").write_text("{", encoding="utf8")
        self.assertEqual(self.history.choices(), [good])
        with self.assertRaises(app.gr.Error):
            app.restore_render(self.history, broken[1])

    @patch.dict(os.environ, {"GRADIO_ANALYTICS_ENABLED": "False"})
    def test_history_is_local_and_render_api_is_unchanged(self):
        for host, share, enabled in [
            ("127.0.0.1", False, True),
            ("127.0.0.1", True, False),
            ("0.0.0.0", False, False),
        ]:
            with (
                self.subTest(host=host, share=share),
                patch.object(app.gr.Blocks, "launch", autospec=True) as launch,
            ):
                app.main({"server_name": host, "share": share})
                demo = launch.call_args.args[0]
                buttons = [
                    component["props"].get("value")
                    for component in demo.config["components"]
                    if component["type"] == "button"
                ]
                self.assertEqual("Regenerate" in buttons, enabled)
                api = demo.get_api_info()["named_endpoints"]["/model_run"]
                self.assertEqual(
                    [param["parameter_name"] for param in api["parameters"]],
                    ["prompt", "seed", "steps", "windowed", "denoising_cache", "cfg_cutoff", "int8_weights"],
                )
                self.assertEqual([item["component"] for item in api["returns"]], ["Video"])
