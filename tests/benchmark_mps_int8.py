"""Compare BF16 and INT8 storage on a full stage 2 ControlNet block."""

import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch
from diffusers.models.embeddings import get_3d_rotary_pos_embed
from diffusers.models.transformers.cogvideox_transformer_3d import CogVideoXBlock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "magicmotion"))
from models.mps_attention import enable_mps_attention
from models.mps_feed_forward import enable_mps_feed_forward
from models.mps_int8 import quantize_denoisers


def load_block(int8):
    # Use independent modules so the unmodified block remains the reference.
    with torch.device("meta"):
        block = CogVideoXBlock(3072, 48, 64, 512, attention_bias=True)
    state = torch.load(
        "ckpts/stage2/box.pt", map_location="cpu", weights_only=True, mmap=True
    )["state_dict"]
    prefix = "transformer_blocks.16."
    block.load_state_dict(
        {k.removeprefix(prefix): v for k, v in state.items() if k.startswith(prefix)},
        assign=True,
    )
    block.bfloat16().eval()
    pipe = SimpleNamespace(
        controlnet=SimpleNamespace(transformer_blocks=[block]),
        transformer=SimpleNamespace(transformer_blocks=[]),
    )
    enable_mps_attention(pipe, windowed=False)
    enable_mps_feed_forward(pipe)
    if int8 and quantize_denoisers(pipe) != 6:
        raise RuntimeError("Expected all six projections to be quantized")
    return block.to("mps")


@torch.no_grad()
def main():
    if not torch.backends.mps.is_available():
        raise SystemExit("This benchmark needs an MPS device.")
    torch.manual_seed(15)
    blocks = {"BF16": load_block(False), "INT8": load_block(True)}
    opts = {"dtype": torch.bfloat16, "device": "mps"}
    inputs = (
        torch.randn(2, 13 * 30 * 45, 3072, **opts),
        torch.randn(2, 226, 3072, **opts),
        torch.randn(2, 512, **opts),
        get_3d_rotary_pos_embed(
            embed_dim=64,
            crops_coords=((0, 0), (30, 45)),
            grid_size=(30, 45),
            temporal_size=13,
            device=torch.device("mps"),
        ),
    )
    # Warm up and compare all video and text tokens before timing.
    reference, candidate = [block(*inputs) for block in blocks.values()]
    for name, x, y in zip(("video", "text"), reference, candidate):
        error = (x.float() - y.float()).norm() / x.float().norm()
        if not torch.isfinite(error):
            raise RuntimeError(f"Non-finite {name} error")
        print(f"{name} relative L2 error {error.item():.3%}")
    del reference, candidate, x, y

    times = {name: [] for name in blocks}
    for i in range(8):
        for name in blocks if i % 2 == 0 else reversed(blocks):
            torch.mps.synchronize()
            start = time.perf_counter()
            result = blocks[name](*inputs)
            torch.mps.synchronize()
            times[name].append((time.perf_counter() - start) * 1000)
            del result
    for name, block in blocks.items():
        size = sum(t.nbytes for t in block.state_dict().values())
        print(
            f"{name} block storage {size / 1e6:.1f} MB, median of 8 calls {statistics.median(times[name]):.1f} ms"
        )


if __name__ == "__main__":
    main()
