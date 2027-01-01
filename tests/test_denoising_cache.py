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
from pipelines.denoising_cache import (
    cached_velocity,
    can_end_guidance,
    can_reuse,
    reuse_steps,
)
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
    def test_reporting_steps_preserves_both_preview_optimizations(self):
        pipe = tiny_pipeline(prompts=(0.05,))
        options = {"denoising_cache": "adaptive", "cfg_cutoff": True}
        baseline, rng = render(pipe, 20, **options)
        pipe.transformer.reset_mock()
        report = Mock()
        frames, next_rng = render(pipe, 20, report_progress=report, **options)
        self.assertTrue(torch.equal(frames, baseline))
        self.assertTrue(torch.equal(next_rng, rng))
        self.assertEqual(pipe.transformer.call_count, 13)
        self.assertEqual(pipe.transformer.call_args.kwargs["timestep"].size(0), 1)
        self.assertEqual(
            [call.args for call in report.call_args_list],
            [("Encoding prompt",), ("Encoding image",), ("Encoding trajectory",)]
            + [("Denoising", n, 20) for n in range(1, 21)],
        )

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
        for cache, evaluations in [(False, 20), (True, 14), ("adaptive", 13)]:
            with self.subTest(cache=cache):
                for model in (pipe.controlnet, pipe.transformer):
                    model.reset_mock()
                frames, rng = render(pipe, 20, denoising_cache=cache, cfg_cutoff=True)
                # A constant clean estimate on each branch lets us verify
                # which one the solver received on the final step.
                expected = torch.tensor([0.505, 0.51]).view(2, 1, 1, 1, 1)
                torch.testing.assert_close(frames, expected.expand_as(frames))
                for model in (pipe.controlnet, pipe.transformer):
                    self.assertEqual(model.call_count, evaluations)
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
        self.assertIs(can_reuse(current * 0.9, current, 4, 10), True)
        previous = current.clone()
        previous[1] *= 0.75
        for adaptive in (False, True):
            for old, new in [
                (previous, current),
                (None, current),
                (current, current * 0),
                (current, current * float("nan")),
                (current, current * float("inf")),
            ]:
                self.assertEqual(reuse_steps(old, new, 4, 10, adaptive=adaptive), 0)
            for steps, index in [
                (10, 0),
                (10, 1),
                (10, 2),
                (10, 8),
                (10, 9),
                (50, 9),
                (50, 40),
            ]:
                self.assertEqual(
                    reuse_steps(current, current, index, steps, adaptive=adaptive), 0
                )

    def test_adaptive_budget_uses_worst_video_and_respects_final_margin(self):
        current = torch.ones(2, 10)
        previous = current * 0.95

        def budget(index=10, elapsed=1):
            return reuse_steps(
                previous, current, index, 50, adaptive=True, elapsed=elapsed
            )

        self.assertEqual(budget(), 2)
        self.assertEqual(budget(38), 2)
        self.assertEqual(budget(39), 1)
        previous[1] = 0.85
        self.assertEqual(budget(), 1)
        self.assertEqual(budget(elapsed=2), 2)
        previous[1] = 0.75
        self.assertEqual(budget(elapsed=3), 0)

    def test_adaptive_forces_refresh_after_two_hits_and_resets_each_render(self):
        pipe = tiny_pipeline()
        baseline, rng = render(pipe, 50)
        expected = [*range(10), *range(12, 40, 3), *range(40, 50)]
        for _ in range(2):
            for model in (pipe.controlnet, pipe.transformer):
                model.reset_mock()
            frames, state = render(pipe, 50, denoising_cache="adaptive")
            self.assertTrue(torch.equal(state, rng))
            torch.testing.assert_close(frames, baseline)
            for model in (pipe.controlnet, pipe.transformer):
                calls = [int(c.kwargs["timestep"][0]) for c in model.call_args_list]
                self.assertEqual(calls, pipe.scheduler.timesteps[expected].tolist())

    def test_adaptive_preserves_cutoff_checks_while_guidance_is_needed(self):
        pipe = tiny_pipeline()
        expected, rng = render(pipe, 20, denoising_cache=True, cfg_cutoff=True)
        calls = [int(c.kwargs["timestep"][0]) for c in pipe.transformer.call_args_list]
        pipe.transformer.reset_mock()
        actual, state = render(pipe, 20, denoising_cache="adaptive", cfg_cutoff=True)
        self.assertTrue(torch.equal(state, rng))
        self.assertTrue(torch.equal(actual, expected))
        self.assertEqual(
            calls,
            [int(c.kwargs["timestep"][0]) for c in pipe.transformer.call_args_list],
        )

    def test_adaptive_refreshes_immediately_after_a_large_change(self):
        pipe = tiny_pipeline()
        predict = pipe.transformer.side_effect

        def change_prompt(**inputs):
            if inputs["timestep"][0] <= 699:
                inputs["encoder_hidden_states"] = inputs["encoder_hidden_states"] * 4
            return predict(**inputs)

        pipe.transformer.side_effect = change_prompt
        render(pipe, 20, denoising_cache="adaptive")
        # Steps 5 and 6 reused the stable prediction from step 4. Step 7
        # detects a jump, so step 8 must be fresh even after a long interval.
        calls = [int(c.kwargs["timestep"][0]) for c in pipe.transformer.call_args_list]
        self.assertEqual(calls[:7], [999, 949, 899, 849, 699, 649, 499])

    def test_invalid_mode_does_not_enable_approximate_render(self):
        pipe = tiny_pipeline()
        with self.assertRaisesRegex(ValueError, "denoising_cache"):
            render(pipe, denoising_cache="off")
        pipe.transformer.assert_not_called()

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
        for mode in (True, "adaptive"):
            callback.reset_mock()
            for steps, options in [
                (7, {}),
                (10, {"callback_on_step_end": callback}),
                (10, {"use_dynamic_cfg": True}),
            ]:
                pipe = tiny_pipeline()
                render(pipe, steps, denoising_cache=mode, **options)
                self.assertEqual(pipe.transformer.call_count, steps)
            self.assertEqual(callback.call_count, 10)
            pipe = tiny_pipeline()
            pipe.scheduler.register_to_config(prediction_type="sample")
            render(pipe, denoising_cache=mode)
            self.assertEqual(pipe.controlnet.call_count, 10)
            pipe = tiny_pipeline(CogVideoXDDIMScheduler)
            render(pipe, denoising_cache=mode)
            self.assertEqual(pipe.transformer.call_count, 10)
