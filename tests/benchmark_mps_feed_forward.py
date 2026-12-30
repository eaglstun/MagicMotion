"""Benchmark a complete stage 2 feed-forward layer from the repository root."""

import statistics
import sys
import time
from pathlib import Path
from unittest.mock import patch

import torch
from diffusers.models.attention import FeedForward

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "magicmotion"))
from models import mps_feed_forward as ff


@torch.no_grad()
def main():
    if not torch.backends.mps.is_available() or ff._library() is None:
        raise SystemExit(
            "This benchmark needs an M4 Max with verified Metal feed-forward support."
        )

    with torch.device("meta"):
        original = FeedForward(
            3072, activation_fn="gelu-approximate", final_dropout=True
        )
    state = torch.load(
        "ckpts/stage2/box.pt", map_location="cpu", weights_only=True, mmap=True
    )["state_dict"]
    prefix = "transformer_blocks.16.ff."
    original.load_state_dict(
        {k.removeprefix(prefix): v for k, v in state.items() if k.startswith(prefix)},
        assign=True,
    )
    del state
    original.bfloat16().eval()
    for storage in ("BF16", "INT8"):
        if storage == "INT8":
            original.cpu()
            original.net[0].proj = ff.Int8Linear(original.net[0].proj)
            original.net[2] = ff.Int8Linear(original.net[2])
        original.to("mps")
        for batch in (1, 2):
            print(f"{storage} weights, batch {batch}")
            benchmark(original, batch)


def benchmark(original, batch):
    optimized = ff.MPSFeedForward(original)
    torch.manual_seed(14)
    x = torch.randn(batch, 226 + 13 * 30 * 45, 3072, device="mps", dtype=torch.bfloat16)

    # Warm up both paths. Ensure fallback cannot produce a spurious speedup.
    expected = original(x)
    with patch.object(ff, "_project", wraps=ff._project) as project:
        actual = optimized(x)
        if project.call_count != 2:
            raise RuntimeError("Both projections must run in Metal")
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    print("The full feed-forward output matches Diffusers exactly.")
    del actual, expected

    timings = {original: [], optimized: []}
    for i in range(8):
        for layer in timings if i % 2 == 0 else reversed(timings):
            torch.mps.synchronize()
            start = time.perf_counter()
            result = layer(x)
            torch.mps.synchronize()
            timings[layer].append((time.perf_counter() - start) * 1000)
            del result
    before, after = map(statistics.median, timings.values())
    print(f"Median of 8 calls: Diffusers {before:.1f} ms, Metal {after:.1f} ms")
    print(f"Change in layer time: {100 * (after / before - 1):+.1f}%")


if __name__ == "__main__":
    main()
