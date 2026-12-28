"""Small CPU checks for inference. Run from the repo root with unittest discover."""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "magicmotion"))
import inference
from models.magicmotion_transformer_3d import MagicMotionTransformer3DModel


class InferenceTests(unittest.TestCase):
    @torch.no_grad()
    def test_skipping_auxiliary_mask_preserves_noise(self):
        model = MagicMotionTransformer3DModel(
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
            use_perception_head=True,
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

    def test_latents_only_preserves_batch_and_rejects_multiple_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            csv = root / "input.csv"
            video = root / "existing.mp4"
            video.touch()
            header = "validation_prompt,validation_images,validation_trajectory_maps,output_path,controlnet_weights,seed\n"
            row = f"demo,image.png,map.mp4,{video},1,42\n"
            csv.write_text(header + row)
            args = SimpleNamespace(
                validation_args_csv=str(csv),
                num_validation_videos=1,
                guidance_scale=6,
                use_dynamic_cfg=False,
                height=480,
                width=720,
            )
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
                pipe.return_value.frames = frames
                inference.main(args)
                self.assertEqual(pipe.call_args.kwargs["output_type"], "latent")
                torch.testing.assert_close(
                    torch.load(output, weights_only=True), frames
                )
                csv.write_text(header + row + row)
                with self.assertRaisesRegex(ValueError, "exactly one CSV row"):
                    inference.main(args)
                load.assert_called_once()
                export.assert_not_called()
