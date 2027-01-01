"""Small CPU checks for inference. Run from the repo root with unittest discover."""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "magicmotion"))
import decode_saved_latents
import inference
from device_utils import place_pipeline
from models.magicmotion_transformer_3d import MagicMotionTransformer3DModel
from models.trajectory_controlnet import TrajectoryControlnet


class InferenceTests(unittest.TestCase):
    def setUp(self):
        self.config = dict(
            num_attention_heads=2,
            attention_head_dim=16,
            num_layers=2,
            in_channels=8,
            out_channels=4,
            text_embed_dim=16,
            time_embed_dim=32,
            sample_height=8,
            sample_width=8,
            sample_frames=5,
            max_text_seq_length=4,
            use_rotary_positional_embeddings=True,
        )

    @torch.no_grad()
    def test_skipping_auxiliary_mask_preserves_noise(self):
        model = MagicMotionTransformer3DModel(
            **self.config, use_perception_head=True
        ).eval()
        inputs = dict(
            hidden_states=torch.randn(1, 2, 8, 8, 8),
            encoder_hidden_states=torch.randn(1, 4, 16),
            controlnet_states=[torch.randn(1, 32, 32) for _ in range(2)],
            timestep=torch.tensor([10]),
        )
        reference = model(**inputs)
        result = model(**inputs, return_mask=False)
        self.assertIsNotNone(reference.mask_pred)
        self.assertIsNone(result.mask_pred)
        torch.testing.assert_close(result.sample, reference.sample, rtol=0, atol=0)

    @torch.no_grad()
    def test_streaming_interleaves_blocks_and_preserves_noise(self):
        control = TrajectoryControlnet(**self.config).eval()
        denoiser = MagicMotionTransformer3DModel(**self.config).eval()
        # Fresh ControlNets have zero projections. Make their contribution visible.
        for projection in control.out_projectors:
            torch.nn.init.normal_(projection.weight, std=0.1)
        inputs = dict(
            hidden_states=torch.randn(2, 2, 8, 8, 8),
            encoder_hidden_states=torch.randn(2, 4, 16),
            timestep=torch.tensor([10, 10]),
        )
        control_inputs = dict(
            inputs,
            hidden_states=inputs["hidden_states"][:, :, :4],
            trajectory_hidden_states=torch.randn(2, 2, 4, 8, 8),
            return_dict=False,
        )
        states = control(**control_inputs)[0]
        self.assertIsInstance(states, tuple)
        reference = denoiser(**inputs, controlnet_states=states).sample
        order = []
        for model, name in [(control, "control"), (denoiser, "denoise")]:
            for block in model.transformer_blocks:
                block.register_forward_hook(lambda *args, tag=name: order.append(tag))
        stream = control(**control_inputs, stream=True)[0]
        self.assertEqual(order, [])
        result = denoiser(**inputs, controlnet_states=stream).sample
        self.assertEqual(order, ["denoise", "control"] * 2)
        torch.testing.assert_close(result, reference, rtol=0, atol=0)

    @patch("device_utils.reclaim_memory")
    def test_streaming_respects_device_and_placement_overrides(self, _):
        for device, override, stream in [
            ("mps", {}, True),
            ("cpu", {}, False),
            ("cuda", {}, False),
            ("mps", {"MAGICMOTION_NO_OFFLOAD": "1"}, False),
            ("mps", {"MAGICMOTION_CPU_OFFLOAD": "1"}, False),
            ("mps", {"MAGICMOTION_STREAM_CONTROL": "0"}, False),
        ]:
            env = {"MAGICMOTION_STREAM_CONTROL": "1", **override}
            with (
                self.subTest(device=device, env=env),
                patch.dict(os.environ, env, clear=True),
            ):
                pipe = Mock(stream_controlnet=False)
                place_pipeline(pipe, torch.device(device))
                self.assertEqual(pipe.stream_controlnet, stream)
                if stream:
                    self.assertEqual(pipe.model_cpu_offload_seq, "text_encoder->vae")
                    pipe.enable_model_cpu_offload.assert_called_once()

    @patch("device_utils.reclaim_memory")
    def test_mps_auto_placement_uses_recommended_working_set(self, _):
        for gib, expected in [(32, False), (48, True), (52, True)]:
            with (
                self.subTest(gib=gib),
                patch.dict(os.environ, {}, clear=True),
                patch.object(
                    torch.mps,
                    "recommended_max_memory",
                    return_value=gib * 1024**3,
                    create=True,
                ),
            ):
                pipe = Mock(stream_controlnet=False)
                place_pipeline(pipe, torch.device("mps"))
                self.assertEqual(pipe.stream_controlnet, expected)

    @patch("decode_saved_latents.reclaim_memory")
    @patch("decode_saved_latents.decode_latents_file")
    def test_decode_retries_only_mps_memory_failures(self, decode, reclaim):
        mps = torch.device("mps")
        report = Mock()
        decode.side_effect = [RuntimeError("MPS backend out of memory"), "clip.mp4"]
        result = decode_saved_latents.decode_with_cpu_fallback(
            "in.pt", "clip.mp4", device=mps, report_progress=report
        )
        self.assertEqual(result, "clip.mp4")
        reclaim.assert_called_once_with(mps)
        self.assertEqual(
            [c.kwargs["device"].type for c in decode.call_args_list], ["mps", "cpu"]
        )
        for call in decode.call_args_list:
            self.assertIs(call.kwargs["report_progress"], report)
        for device, message in [
            (mps, "invalid tensor"),
            (torch.device("cpu"), "out of memory"),
        ]:
            decode.reset_mock()
            decode.side_effect = RuntimeError(message)
            with self.assertRaisesRegex(RuntimeError, message):
                decode_saved_latents.decode_with_cpu_fallback(
                    "in.pt", "clip.mp4", device=device
                )
            decode.assert_called_once()

    @staticmethod
    def make_render_args(root, rows=1):
        csv = root / "input.csv"
        video = root / "clip.mp4"
        video.touch()
        header = "validation_prompt,validation_images,validation_trajectory_maps,output_path,controlnet_weights,seed\n"
        row = f"demo,image.png,map.mp4,{video},1,42\n"
        csv.write_text(header + row * rows)
        return SimpleNamespace(
            validation_args_csv=str(csv),
            num_validation_videos=1,
            guidance_scale=6,
            use_dynamic_cfg=False,
            height=480,
            width=720,
        )

    def test_preview_options_use_separate_csv_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = self.make_render_args(root)
            with (
                patch.dict(os.environ, {}, clear=True),
                patch.object(inference, "load_pipeline") as load,
                patch.object(inference, "load_image"),
                patch.object(inference, "load_video"),
                patch.object(inference, "export_to_video") as export,
            ):
                pipe = load.return_value
                inference.main(args)
                pipe.assert_not_called()
                for cache, cutoff, int8, filename in [
                    (True, False, False, "clip_cached.mp4"),
                    (False, True, False, "clip_cfg_cutoff.mp4"),
                    (True, True, False, "clip_cached_cfg_cutoff.mp4"),
                    (False, False, True, "clip_int8.mp4"),
                    (True, True, True, "clip_cached_cfg_cutoff_int8.mp4"),
                    ("adaptive", False, False, "clip_adaptive.mp4"),
                    ("adaptive", True, True, "clip_adaptive_cfg_cutoff_int8.mp4"),
                ]:
                    pipe.reset_mock()
                    export.reset_mock()
                    os.environ["MAGICMOTION_DENOISING_CACHE"] = (
                        cache if isinstance(cache, str) else str(int(cache))
                    )
                    os.environ["MAGICMOTION_CFG_CUTOFF"] = "1" if cutoff else "0"
                    os.environ["MAGICMOTION_DEVICE"] = "mps"
                    os.environ["MAGICMOTION_MPS_INT8"] = "1" if int8 else "0"
                    inference.main(args)
                    self.assertEqual(pipe.call_args.kwargs["denoising_cache"], cache)
                    self.assertEqual(pipe.call_args.kwargs["cfg_cutoff"], cutoff)
                    preview = root / filename
                    self.assertEqual(export.call_args.args[1], str(preview))
                    preview.touch()
                    inference.main(args)
                    pipe.assert_called_once()
                    export.assert_called_once()

    def test_presets_configure_loading_denoising_and_output_paths(self):
        # Stale manual preview flags must not leak into a selected preset.
        env = {
            "MAGICMOTION_DEVICE": "mps",
            "MAGICMOTION_PRESET": "Preview",
            "MAGICMOTION_STEPS": "2",
            "MAGICMOTION_MPS_ATTENTION": "windowed",
            "MAGICMOTION_DENOISING_CACHE": "1",
            "MAGICMOTION_CFG_CUTOFF": "1",
            "MAGICMOTION_MPS_INT8": "1",
        }
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict(os.environ, env, clear=True),
            patch.object(torch.mps, "compile_shader", create=True),
            patch.object(inference, "load_pipeline") as load,
            patch.object(inference, "load_image"),
            patch.object(inference, "load_video"),
            patch.object(inference, "export_to_video") as export,
        ):
            root = Path(directory)
            args = self.make_render_args(root)
            for preset, steps, windowed, cache, cutoff, filename in [
                (None, 10, True, "adaptive", True, "clip_preview.mp4"),
                ("balanced", 20, False, "adaptive", True, "clip_balanced.mp4"),
                ("quality", 50, False, False, False, "clip_quality.mp4"),
            ]:
                args.preset = preset
                load.reset_mock()
                export.reset_mock()
                inference.main(args)
                load.assert_called_once_with(
                    args, windowed_attention=windowed, int8_weights=False
                )
                load.return_value.assert_called_once()
                options = load.return_value.call_args.kwargs
                self.assertEqual(options["num_inference_steps"], steps)
                self.assertEqual(options["denoising_cache"], cache)
                self.assertEqual(options["cfg_cutoff"], cutoff)
                self.assertEqual(options["generator"].initial_seed(), 42)
                self.assertEqual(export.call_args.args[1], str(root / filename))
                (root / filename).touch()

            load.reset_mock()
            args.preset = "typo"
            with self.assertRaisesRegex(ValueError, "Unknown render preset"):
                inference.main(args)
            load.assert_not_called()

    def test_latents_only_preserves_batch_and_rejects_multiple_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = self.make_render_args(root)
            output = root / "latents.pt"
            frames = torch.randn(1, 2, 4, 8, 8)
            with (
                patch.dict(os.environ, MAGICMOTION_LATENTS_ONLY=str(output)),
                patch.object(inference, "load_pipeline") as load,
                patch.object(inference, "load_image"),
                patch.object(inference, "load_video"),
                patch.object(inference, "export_to_video") as export,
            ):
                pipe = load.return_value
                pipe.stream_controlnet = True
                pipe.return_value.frames = frames
                inference.main(args)
                self.assertEqual(pipe.call_args.kwargs["output_type"], "latent")
                self.assertFalse(pipe.call_args.kwargs["offload_after_inference"])
                torch.testing.assert_close(
                    torch.load(output, weights_only=True), frames
                )
                args = self.make_render_args(root, rows=2)
                with self.assertRaisesRegex(ValueError, "exactly one CSV row"):
                    inference.main(args)
                load.assert_called_once()
                export.assert_not_called()
