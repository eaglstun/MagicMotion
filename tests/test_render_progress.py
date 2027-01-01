"""Render monitoring without Gradio, model weights or a GPU."""

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "magicmotion"))
from render_progress import RenderCancelled, RenderProgress, gpu_memory


class RenderProgressTests(unittest.TestCase):
    @patch("render_progress.gpu_memory", return_value="MPS driver 30.0 GB")
    @patch("render_progress.time.monotonic")
    def test_estimate_switches_from_benchmark_to_observed_steps(self, clock, memory):
        job = RenderProgress()
        clock.return_value = 100
        job.start(torch.device("mps"), "balanced")
        self.assertIn("24 min 56 s", job.status())
        self.assertIn("MPS driver 30.0 GB", job.status())
        clock.return_value = 150
        job.update("Denoising", 1, 20)
        clock.return_value = 160
        job.update("Denoising", 2, 20)
        clock.return_value = 165
        status = job.status()
        self.assertIn("Step 2 of 20", status)
        self.assertIn("1 min 05 s elapsed", status)
        self.assertIn("3 min 05 s denoising left", status)
        self.assertNotIn("M4 Max", status)
        job.update("Decoding video")
        self.assertNotIn("left", job.status())
        self.assertNotIn("Step", job.status())
        job.finish("Complete")
        clock.return_value = 500
        self.assertEqual(job.status(), "Complete · 1 min 05 s elapsed")

    def test_other_devices_and_missing_memory_counters(self):
        job = RenderProgress()
        job.start(torch.device("cpu"), "preview")
        self.assertNotIn("M4 Max", job.status())
        self.assertIn("CPU", job.status())
        with patch("torch.cuda.memory_allocated", return_value=1_500_000_000):
            self.assertEqual(gpu_memory(torch.device("cuda")), "CUDA allocated 1.5 GB")
        with patch("torch.mps.driver_allocated_memory", side_effect=RuntimeError, create=True):
            self.assertIn("unavailable", gpu_memory(torch.device("mps")))

    def test_cancel_before_loading_is_scoped_to_one_job(self):
        job = RenderProgress()
        job.cancel()
        with self.assertRaises(RenderCancelled):
            job.start(torch.device("cpu"), None)
        job.finish("Cancelled")
        self.assertIn("Cancelled", job.status())
        RenderProgress().start(torch.device("cpu"), None)

    @patch("render_progress.gpu_memory", side_effect=["initial", "starting", "live", "next"])
    @patch("render_progress.time.monotonic")
    def test_long_step_advances_between_blocks_and_resets_on_cache_hit(self, clock, memory):
        clock.return_value = 0
        job = RenderProgress()
        job.start(torch.device("cpu"), None)
        control, transformer = torch.nn.Identity(), torch.nn.Identity()
        pipe = SimpleNamespace(
            controlnet=SimpleNamespace(transformer_blocks=[control]),
            transformer=SimpleNamespace(transformer_blocks=[transformer]),
        )
        with job.watch_blocks(pipe):
            job.update("Denoising", 1, 10)
            control(1)
            clock.return_value = 4
            transformer(1)
            self.assertIn('value="0.500"', job.status())
            self.assertIn("live", job.status())
            job.update("Denoising", 2, 10)
            self.assertIn('value="1.000"', job.status())
            self.assertIn("next", job.status())

    def test_cancel_between_blocks_removes_hooks_from_both_models(self):
        control = torch.nn.Identity()
        transformer = torch.nn.Identity()
        pipe = SimpleNamespace(
            controlnet=SimpleNamespace(transformer_blocks=[control]),
            transformer=SimpleNamespace(transformer_blocks=[transformer]),
        )
        for block in (control, transformer):
            job = RenderProgress()
            job.start(torch.device("cpu"), None)
            with self.assertRaises(RenderCancelled), job.watch_blocks(pipe):
                block(1)
                job.cancel()
                block(2)
            self.assertEqual(control(3), 3)
            self.assertEqual(transformer(4), 4)

    @patch("render_progress.gpu_memory", return_value="MPS")
    @patch("torch.mps.Event", create=True)
    def test_cancel_while_waiting_for_metal_stops_next_block(self, event, memory):
        job = RenderProgress()
        job.start(torch.device("mps"), "preview")
        blocks = [torch.nn.Identity() for _ in range(5)]
        pipe = SimpleNamespace(
            controlnet=SimpleNamespace(transformer_blocks=blocks[:2]),
            transformer=SimpleNamespace(transformer_blocks=blocks[2:]),
        )
        event.return_value.query.side_effect = lambda: job.cancel()
        with self.assertRaises(RenderCancelled), job.watch_blocks(pipe):
            job.update("Denoising", 1, 10)
            for block in blocks:
                block(1)
        event.return_value.record.assert_called_once()
        self.assertEqual(job.block_index, 4)

    def test_cancel_during_export_preserves_last_video_and_next_job_can_publish(self):
        with tempfile.TemporaryDirectory() as folder:
            old = Path(folder) / "output.mp4"
            new = Path(folder) / "pending.mp4"
            old.write_bytes(b"previous")
            new.write_bytes(b"new")
            job = RenderProgress()
            job.cancel()
            with self.assertRaises(RenderCancelled):
                job.publish(new, old)
            self.assertEqual(old.read_bytes(), b"previous")
            retry = RenderProgress()
            retry.start(torch.device("cpu"), None)
            retry.publish(new, old)
            retry.cancel()
            self.assertIn("Complete", retry.status())
            self.assertEqual(old.read_bytes(), b"new")
