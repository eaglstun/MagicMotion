"""Preview decisions based on CogVideoX DPM's predicted clean video."""

import math
import os

import torch


def cache_from_env():
    value = os.environ.get("MAGICMOTION_DENOISING_CACHE")
    return "adaptive" if value == "adaptive" else value == "1"


def cache_suffix(mode):
    if mode == "adaptive":
        return "_adaptive"
    return "_cached" if mode else ""


def can_end_guidance(latents, guided, positive, alpha):
    """Check how much dropping CFG would change each clean video estimate."""
    # For velocity prediction, x0 = sqrt(alpha) * x_t - sigma * v.
    # Only the velocity term changes when switching to the positive prompt.
    sigma = (1 - alpha).sqrt()
    clean = alpha.sqrt() * latents.float() - sigma * guided
    norm = torch.linalg.vector_norm(clean.flatten(1), dim=1)
    delta = sigma * torch.linalg.vector_norm((guided - positive).flatten(1), dim=1)
    return bool((torch.isfinite(norm) & (delta < 0.12 * norm)).all())


def reuse_steps(previous, current, next_index, steps, *, adaptive=False, elapsed=1):
    """Budget zero, one or two reuses using only fresh model predictions."""
    margin = math.ceil(steps / 5)
    if previous is None or next_index < max(3, margin) or next_index >= steps - margin:
        return 0

    # Measure the change in the scheduler's clean prediction, not the noisy
    # sample. A changing batch member must force a refresh for the whole batch.
    current = current.float().flatten(1)
    change = current - previous.float().flatten(1)
    relative = torch.linalg.vector_norm(change, dim=1) / torch.linalg.vector_norm(
        current, dim=1
    )
    # Keep the same total drift limit even if several steps have elapsed.
    # Zero-norm and non-finite predictions must force a fresh evaluation.
    worst = relative.amax().item()
    if not math.isfinite(worst) or worst >= 0.20:
        return 0
    # Project the observed per-step change over two more scheduler updates.
    # Never extend a run of hits by comparing a cached prediction to itself.
    if adaptive and next_index + 1 < steps - margin and worst / elapsed < 0.10:
        return 2
    return 1


def can_reuse(previous, current, next_index, steps):
    """Return the original single-step cache decision."""
    return bool(reuse_steps(previous, current, next_index, steps))


def cached_velocity(latents, clean, alpha):
    """Convert the previous clean prediction to a velocity at the current noise level."""
    # Invert the scheduler's x0 = sqrt(alpha) * x_t - sqrt(1 - alpha) * v.
    # This keeps its second-order history and random draws on the original schedule.
    return (alpha.sqrt() * latents - clean) / (1 - alpha).sqrt()
