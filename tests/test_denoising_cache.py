"""CPU tests for clean-prediction reuse with the real CogVideoX DPM scheduler."""

import sys
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import torch
from diffusers.schedulers import CogVideoXDDIMScheduler, CogVideoXDPMScheduler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "magicmotion"))
from pipelines.denoising_cache import cached_velocity, can_reuse
from pipelines.pipeline_magicmotion import MagicMotionPipeline


def tiny_pipeline(scheduler_type=CogVideoXDPMScheduler):
    # Exercise the real pipeline loop and scheduler without loading checkpoints.
    scheduler = scheduler_type(
        prediction_type="v_prediction", timestep_spacing="trailing"
    )
    prompt = torch.ones(1, 1, 1)
    sample = torch.ones(1, 2, 1, 2, 2)

    def predict(hidden_states, timestep, **kwargs):
        x = hidden_states[:, :, :1]
        # A stable clean prediction with distinct CFG branches. The scheduler
        # should see the same guided prediction even when a step is reused.
        alpha = scheduler.alphas_cumprod[timestep[0]]
        clean = kwargs["encoder_hidden_states"].reshape(-1, 1, 1, 1, 1) * 0.1 + 0.5
        return ((alpha.sqrt() * x - clean) / (1 - alpha).sqrt(), None)

    transformer = Mock(side_effect=predict)
    transformer.config = SimpleNamespace(
        patch_size_t=None,
        in_channels=2,
        use_rotary_positional_embeddings=False,
        ofs_embed_dim=None,
    )
    transformer.dtype = torch.float32
    return SimpleNamespace(
        scheduler=scheduler,
        transformer=transformer,
        controlnet=Mock(return_value=((),)),
        stream_controlnet=True,
        interrupt=False,
        guidance_scale=6.0,
        _execution_device=torch.device("cpu"),
        vae_scale_factor_temporal=4,
        check_inputs=Mock(),
        encode_prompt=Mock(return_value=(prompt, torch.zeros_like(prompt))),
        video_processor=SimpleNamespace(preprocess=Mock(return_value=sample)),
        prepare_latents=Mock(return_value=(sample, sample)),
        prepare_trajectory_latents=Mock(return_value=sample),
        prepare_extra_step_kwargs=lambda generator, eta: {"generator": generator},
        progress_bar=lambda total: nullcontext(Mock()),
        maybe_free_model_hooks=Mock(),
    )


def render(pipe, steps=10, **options):
    generator = torch.Generator().manual_seed(18)
    result = MagicMotionPipeline.__call__(
        pipe,
        image=None,
        prompt="test",
        height=16,
        width=16,
        num_frames=5,
        num_inference_steps=steps,
        output_type="latent",
        generator=generator,
        **options,
    )
    return result.frames, generator.get_state()


class DenoisingCacheTests(unittest.TestCase):
    def test_reuse_requires_stability_across_the_batch(self):
        current = torch.ones(2, 10)
        self.assertTrue(can_reuse(current * 0.9, current, 4, 10))
        previous = current.clone()
        previous[1] *= 0.75
        self.assertFalse(can_reuse(previous, current, 4, 10))
        self.assertFalse(can_reuse(None, current, 4, 10))
        self.assertFalse(can_reuse(current, current * 0, 4, 10))
        self.assertFalse(can_reuse(current, current * float("nan"), 4, 10))
        for index in (0, 1, 2, 8, 9):
            self.assertFalse(can_reuse(current, current, index, 10))
        for index in (9, 40):
            self.assertFalse(can_reuse(current, current, index, 50))

    def test_velocity_tracks_the_current_noisy_sample(self):
        noisy = torch.randn(2, 3, 4, dtype=torch.bfloat16)
        clean = torch.randn_like(noisy, dtype=torch.float32)
        alpha = torch.tensor(0.35)
        velocity = cached_velocity(noisy, clean, alpha)
        reconstructed = alpha.sqrt() * noisy - (1 - alpha).sqrt() * velocity
        torch.testing.assert_close(reconstructed, clean)

    def test_skips_both_models_without_skipping_scheduler_or_leaking_state(self):
        pipe = tiny_pipeline()
        baseline, rng = render(pipe)
        self.assertEqual(pipe.transformer.call_count, 10)
        for _ in range(2):
            pipe.transformer.reset_mock()
            pipe.controlnet.reset_mock()
            frames, state = render(pipe, denoising_cache=True)
            self.assertTrue(torch.equal(state, rng))
            torch.testing.assert_close(frames, baseline)
            for model in (pipe.transformer, pipe.controlnet):
                calls = [
                    int(call.kwargs["timestep"][0]) for call in model.call_args_list
                ]
                self.assertEqual(calls, [999, 899, 799, 599, 399, 199, 99])

    def test_unstable_predictions_keep_both_networks_active(self):
        pipe = tiny_pipeline()
        # Zero velocity leaves the noisy sample in the clean estimate.
        pipe.transformer.side_effect = None
        pipe.transformer.return_value = (torch.zeros(2, 2, 1, 2, 2), None)
        render(pipe, denoising_cache=True)
        self.assertEqual(pipe.controlnet.call_count, 10)
        self.assertEqual(pipe.transformer.call_count, 10)

    def test_ineligible_runs_stay_fresh(self):
        callback = Mock(return_value={})
        for steps, options in [
            (7, {}),
            (10, {"callback_on_step_end": callback}),
            (10, {"use_dynamic_cfg": True}),
        ]:
            pipe = tiny_pipeline()
            render(pipe, steps, denoising_cache=True, **options)
            self.assertEqual(pipe.transformer.call_count, steps)
        self.assertEqual(callback.call_count, 10)
        pipe = tiny_pipeline()
        pipe.scheduler.register_to_config(prediction_type="sample")
        render(pipe, denoising_cache=True)
        self.assertEqual(pipe.controlnet.call_count, 10)
        pipe = tiny_pipeline(CogVideoXDDIMScheduler)
        render(pipe, denoising_cache=True)
        self.assertEqual(pipe.transformer.call_count, 10)
