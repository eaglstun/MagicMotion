"""Device selection helpers so MagicMotion runs on CUDA, Apple Silicon (MPS), or CPU.

Kept dependency-light (torch only) so it can be imported from the inference entry
points without pulling in the training stack (accelerate, cv2, ...).
"""

import gc
import os

import torch


def get_device(prefer: str | None = None) -> torch.device:
    """Return the best available torch device.

    Priority: explicit ``prefer`` arg > ``MAGICMOTION_DEVICE`` env var > CUDA > MPS > CPU.
    CUDA is preferred over MPS so behavior is unchanged on the NVIDIA machines the
    project was built for; only Macs (no CUDA) fall through to MPS.
    """
    override = prefer or os.environ.get("MAGICMOTION_DEVICE")
    if override:
        return torch.device(override)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def supports_bfloat16(device: torch.device) -> bool:
    """Whether bf16 is a safe compute dtype on this device.

    CUDA: only on Ampere+ (bf16-capable) GPUs. MPS: yes on recent PyTorch. CPU: yes.
    """
    if device.type == "cuda":
        return torch.cuda.is_bf16_supported()
    return True  # mps (torch>=2.4) and cpu handle bf16


def pick_dtype(model_name_or_path: str) -> torch.dtype:
    """Compute dtype for the models: bf16 for the 5b model, fp16 otherwise.

    Loading weights directly in this dtype (rather than fp32-then-cast) matters on MPS:
    the stranded fp32 copies otherwise pile up in the caching allocator and trigger
    spurious out-of-memory during the VAE encode.
    """
    return torch.bfloat16 if "5b" in model_name_or_path.lower() else torch.float16


def reclaim_memory(device: torch.device) -> None:
    """Run gc and drop the device allocator's freed-but-cached blocks.

    On MPS this is what keeps peak allocation under the unified-memory watermark
    (freed blocks are retained against it otherwise); harmless on CUDA/CPU.
    """
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()


def _stream_on_mps() -> bool:
    """Keep both denoisers resident on Macs with enough GPU working space."""
    override = os.environ.get("MAGICMOTION_STREAM_CONTROL")
    if override is not None:
        return override == "1"
    # The 5B stage 2 run used ~33 GB of driver memory on a 64 GB M4 Max.
    # Leave headroom and retain the original offload path on older PyTorch.
    recommended = getattr(torch.mps, "recommended_max_memory", None)
    return recommended is not None and recommended() >= 48 * 1024**3


def place_pipeline(pipe, device: torch.device) -> None:
    """Apply MagicMotion's per-environment memory strategy to a built pipeline.

    CogVideoX-5b is fixed at 480x720x49 and memory-marginal on a 64GB unified-memory Mac,
    so placement is chosen per environment:
      - ``MAGICMOTION_NO_OFFLOAD=1``: everything resident (``pipe.to``). Fastest, but the
        VAE encode + denoising step overflow 64GB unless little else is running.
      - CUDA or ``MAGICMOTION_CPU_OFFLOAD=1``: sequential (layer-by-layer) offload —
        lowest peak, the ~24GB-VRAM path; thrashes on MPS.
      - MPS: use model offload for text and VAE. With sufficient working space,
        keep both denoisers on MPS and stream one control residual at a time.
      - CPU and smaller Macs: original model-level offload chain.

    Then enables VAE slicing/tiling and reclaims leftover cache before the heavy VAE encode.
    ``pipe`` is duck-typed (any diffusers pipeline) so this module stays diffusers-free.
    """
    if os.environ.get("MAGICMOTION_NO_OFFLOAD") == "1":
        pipe.to(device)
    elif device.type == "cuda" or os.environ.get("MAGICMOTION_CPU_OFFLOAD") == "1":
        pipe.enable_sequential_cpu_offload(device=device)
    else:
        if device.type == "mps" and _stream_on_mps():
            # Diffusers gives models outside the sequence independent hooks.
            # Both denoisers load on first use and stay on MPS together.
            pipe.model_cpu_offload_seq = "text_encoder->vae"
            pipe.stream_controlnet = True
            print("[ MagicMotion ] Streaming ControlNet residuals on MPS")
        pipe.enable_model_cpu_offload(device=device)
    pipe.vae.enable_slicing()
    # Default tiles keep the 49-frame VAE encode within the resident-memory budget once
    # the fp32 checkpoints are freed. (Don't shrink these blindly — tiles small enough to
    # downsample below the 3x3 conv kernel crash the encoder.)
    pipe.vae.enable_tiling()
    reclaim_memory(device)
