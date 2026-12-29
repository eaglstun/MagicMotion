"""Optional one-step reuse of CogVideoX DPM's predicted clean video."""

import math

import torch


def can_reuse(previous, current, next_index, steps):
    """Check stability per video, keeping the start and end of the run fresh."""
    margin = math.ceil(steps / 5)
    if previous is None or next_index < max(3, margin) or next_index >= steps - margin:
        return False

    # Measure the change in the scheduler's clean prediction, not the noisy
    # sample. A changing batch member must force a refresh for the whole batch.
    current = current.float().flatten(1)
    change = current - previous.float().flatten(1)
    relative = torch.linalg.vector_norm(change, dim=1) / torch.linalg.vector_norm(
        current, dim=1
    )
    # Zero-norm and non-finite predictions fail the comparison too.
    return bool((relative < 0.20).all())


def cached_velocity(latents, clean, alpha):
    """Convert the previous clean prediction to a velocity at the current noise level."""
    # Invert the scheduler's x0 = sqrt(alpha) * x_t - sqrt(1 - alpha) * v.
    # This keeps its second-order history and random draws on the original schedule.
    return (alpha.sqrt() * latents - clean) / (1 - alpha).sqrt()
