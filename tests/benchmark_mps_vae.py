"""Time both CogVideoX decoder paths on saved latents without running denoising."""

import argparse
import statistics
import sys
import time
from pathlib import Path

import torch
from diffusers.models import AutoencoderKLCogVideoX

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "magicmotion"))
from device_utils import reclaim_memory
from models.mps_vae import MPSDecoderNorm, enable_mps_vae


@torch.no_grad()
def measure(latents, metal):
    device = torch.device("mps")
    reclaim_memory(device)
    vae = AutoencoderKLCogVideoX.from_pretrained(
        "THUDM/CogVideoX-5b-I2V", subfolder="vae", torch_dtype=torch.bfloat16
    ).to(device)
    vae.enable_slicing()
    vae.enable_tiling()
    if metal:
        enable_mps_vae(vae)
        if not any(
            isinstance(layer, MPSDecoderNorm) for layer in vae.decoder.modules()
        ):
            raise SystemExit("Metal VAE unavailable or disabled. Cannot compare paths.")
    z = latents.to(device, torch.bfloat16).permute(0, 2, 1, 3, 4)
    z = (1 / vae.config.scaling_factor) * z
    samples = []

    def sample(module, inputs, output):
        samples.append(torch.mps.driver_allocated_memory())

    vae.decoder.register_forward_hook(sample)
    torch.mps.synchronize()
    start = time.perf_counter()
    frames = vae.decode(z).sample
    torch.mps.synchronize()
    elapsed = time.perf_counter() - start
    samples.append(torch.mps.driver_allocated_memory())
    return frames.cpu(), elapsed, max(samples) / 1e9


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("latents", type=Path)
    parser.add_argument("--pairs", type=int, default=2)
    args = parser.parse_args()
    if args.pairs < 1 or not torch.backends.mps.is_available():
        parser.error("Use at least one pair on an MPS device.")
    latents = torch.load(args.latents, map_location="cpu", weights_only=True)
    if latents.shape != (1, 13, 16, 60, 90):
        parser.error("Expected one 49-frame 480x720 CogVideoX-5B latent tensor.")
    reference = None
    timings = {"Diffusers": [], "Metal": []}
    for i in range(args.pairs):
        for mode in timings if i % 2 == 0 else reversed(timings):
            frames, elapsed, peak = measure(latents, mode == "Metal")
            if reference is None:
                reference = frames
            if not torch.equal(frames.view(torch.uint8), reference.view(torch.uint8)):
                raise RuntimeError(f"{mode} raw output differs from the reference")
            timings[mode].append(elapsed)
            print(
                f"{mode} decode {elapsed:.2f} s, highest sampled driver allocation {peak:.3f} GB"
            )
    print("All raw frames matched byte for byte.")
    for mode, times in timings.items():
        print(f"{mode} median {statistics.median(times):.2f} s")


if __name__ == "__main__":
    main()
