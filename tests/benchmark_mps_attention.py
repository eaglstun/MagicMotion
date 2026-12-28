"""Time one full-size stage 2 attention layer. Run from the repository root."""

import statistics
import sys
import time
from pathlib import Path
from unittest.mock import patch

import torch
from diffusers.models.attention_processor import Attention, CogVideoXAttnProcessor2_0
from diffusers.models.embeddings import get_3d_rotary_pos_embed

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "magicmotion"))
from models import mps_attention


@torch.no_grad()
def main():
    if not torch.backends.mps.is_available() or not hasattr(
        torch.mps, "compile_shader"
    ):
        raise SystemExit("This benchmark needs MPS with Metal shader support.")

    torch.manual_seed(100)
    layer = Attention(
        query_dim=3072,
        heads=48,
        dim_head=64,
        bias=True,
        qk_norm="layer_norm",
        eps=1e-6,
        processor=CogVideoXAttnProcessor2_0(),
    ).to(torch.bfloat16)
    state = torch.load(
        "ckpts/stage2/box.pt", map_location="cpu", weights_only=True, mmap=True
    )["state_dict"]
    prefix = "transformer_blocks.16.attn1."
    layer.load_state_dict(
        {k.removeprefix(prefix): v for k, v in state.items() if k.startswith(prefix)}
    )
    del state
    layer.to("mps").eval()

    # Classifier-free guidance doubles the batch. Each of the 13 latent
    # frames contributes a 30 x 45 grid of video tokens after the text.
    states = torch.randn(
        2, 226 + 13 * 30 * 45, 3072, device="mps", dtype=torch.bfloat16
    )
    rope = get_3d_rotary_pos_embed(
        embed_dim=64,
        crops_coords=((0, 0), (30, 45)),
        grid_size=(30, 45),
        temporal_size=13,
        device=torch.device("mps"),
    )

    def run(processor):
        layer.set_processor(processor)
        torch.mps.synchronize()
        start = time.perf_counter()
        result = layer(states[:, 226:], states[:, :226], image_rotary_emb=rope)
        torch.mps.synchronize()
        return result, (time.perf_counter() - start) * 1000

    stock, metal = layer.processor, mps_attention.MPSCogVideoXAttnProcessor()
    reference, _ = run(stock)
    # A silent fallback would time the same processor twice.
    with patch.object(
        mps_attention, "_rotary_kernel", wraps=mps_attention._rotary_kernel
    ) as kernel:
        candidate, _ = run(metal)
        kernel.assert_called_once()
    torch.testing.assert_close(candidate, reference, rtol=0, atol=0)
    print("Video and text outputs match exactly.")
    del reference, candidate

    timings = {stock: [], metal: []}
    for i in range(8):
        for processor in (stock, metal) if i % 2 == 0 else (metal, stock):
            result, elapsed = run(processor)
            timings[processor].append(elapsed)
            del result
    baseline, optimized = (statistics.median(timings[p]) for p in (stock, metal))
    print(f"Median of 8 calls: Diffusers {baseline:.1f} ms, Metal {optimized:.1f} ms")
    print(f"Change in layer time: {100 * (optimized / baseline - 1):+.1f}%")


if __name__ == "__main__":
    main()
