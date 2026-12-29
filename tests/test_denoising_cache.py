"""CPU tests for preview options with the real CogVideoX DPM scheduler."""

import sys
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import torch
from diffusers.schedulers import CogVideoXDDIMScheduler, CogVideoXDPMScheduler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "magicmotion"))
from pipelines.denoising_cache import cached_velocity, can_end_guidance, can_reuse
from pipelines.pipeline_magicmotion import MagicMotionPipeline


def tiny_pipeline(scheduler_type=CogVideoXDPMScheduler, prompts=(1.0,)):
    # Exercise the real pipeline loop and scheduler without loading checkpoints.
    scheduler = scheduler_type(
        prediction_type="v_prediction", timestep_spacing="trailing"
    )
    prompt = torch.tensor(prompts).reshape(-1, 1, 1)
    sample = torch.ones(len(prompts), 2, 1, 2, 2)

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
        prompt=["test"] * pipe.encode_prompt.return_value[0].shape[0],
        height=16,
        width=16,
        num_frames=5,
        num_inference_steps=steps,
        output_type="latent",
        generator=generator,
        **options,
    )
    return result.frames, generator.get_state()


class GuidanceCutoffTests(unittest.TestCase):
    def test_decision_depends_on_clean_prediction_for_every_video(self):
        latents = torch.ones(2, 3, dtype=torch.bfloat16)
        guided = torch.zeros(2, 3)
        positive = torch.full_like(guided, 0.11)
        alpha = torch.tensor(0.5)
        self.assertTrue(can_end_guidance(latents, guided, positive, alpha))
        self.assertFalse(can_end_guidance(latents, guided, positive, alpha / 2))
        for value in (0.13, float("nan"), float("inf")):
            positive[1] = value
            self.assertFalse(can_end_guidance(latents, guided, positive, alpha))
        self.assertFalse(can_end_guidance(latents * 0, guided, guided, alpha))

    def test_cutoff_preserves_positive_batch_and_resets_between_renders(self):
        pipe = tiny_pipeline(prompts=(0.05, 0.1))
        for cache in (False, True):
            with self.subTest(cache=cache):
                for model in (pipe.controlnet, pipe.transformer):
                    model.reset_mock()
                frames, rng = render(pipe, 20, denoising_cache=cache, cfg_cutoff=True)
                # A constant clean estimate on each branch lets us verify
                # which one the solver received on the final step.
                expected = torch.tensor([0.505, 0.51]).view(2, 1, 1, 1, 1)
                torch.testing.assert_close(frames, expected.expand_as(frames))
                for model in (pipe.controlnet, pipe.transformer):
                    self.assertEqual(model.call_count, 14 if cache else 20)
                    for call in model.call_args_list:
                        self.check_batch(pipe, model, call.kwargs)
                pipe.transformer.reset_mock()
                baseline, baseline_rng = render(pipe, 20, denoising_cache=cache)
                self.assertTrue(torch.equal(rng, baseline_rng))
                self.assertFalse(torch.equal(frames, baseline))
                self.assertEqual(
                    pipe.transformer.call_args.kwargs["timestep"].size(0), 4
                )

    def check_batch(self, pipe, model, inputs):
        # Step 8 still uses CFG. From step 9 on, both networks must
        # receive just the positive rows in their original order.
        positive, negative = pipe.encode_prompt.return_value
        guided = inputs["timestep"][0] >= pipe.scheduler.timesteps[7]
        expected = torch.cat([negative, positive]) if guided else positive
        torch.testing.assert_close(inputs["encoder_hidden_states"], expected)
        for name in ("hidden_states", "timestep"):
            self.assertEqual(inputs[name].shape[0], len(expected))
        if model is pipe.controlnet:
            self.assertEqual(inputs["trajectory_hidden_states"].shape[0], len(expected))

    def test_short_runs_and_disabled_guidance_are_unchanged(self):
        for steps, scale in [(8, 6), (10, 1)]:
            pipe = tiny_pipeline(prompts=(0.05,))
            baseline, _ = render(pipe, steps, guidance_scale=scale)
            pipe.transformer.reset_mock()
            result, _ = render(pipe, steps, guidance_scale=scale, cfg_cutoff=True)
            self.assertTrue(torch.equal(result, baseline))
            self.assertEqual(pipe.transformer.call_count, steps)
            self.assertEqual(
                pipe.transformer.call_args.kwargs["timestep"].size(0),
                2 if scale > 1 else 1,
            )

    def test_cutoff_keeps_guidance_when_unsupported_or_still_needed(self):
        for scheduler, prompts, options in [
            (CogVideoXDPMScheduler, (0.05, 1.0), {}),
            (CogVideoXDPMScheduler, (0.05,), {"use_dynamic_cfg": True}),
            (
                CogVideoXDPMScheduler,
                (0.05,),
                {"callback_on_step_end": Mock(return_value={})},
            ),
            (CogVideoXDDIMScheduler, (0.05,), {}),
        ]:
            pipe = tiny_pipeline(scheduler, prompts)
            render(pipe, cfg_cutoff=True, **options)
            self.assertEqual(pipe.transformer.call_count, 10)
            self.assertTrue(
                all(
                    c.kwargs["hidden_states"].size(0) == len(prompts) * 2
                    for c in pipe.transformer.call_args_list
                )
            )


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
