"""Time one full-size stage 2 attention layer. Run from the repository root."""

import argparse
import statistics
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import torch
from diffusers.models.attention_processor import Attention, CogVideoXAttnProcessor2_0
from diffusers.models.embeddings import get_3d_rotary_pos_embed

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "magicmotion"))
from models import mps_attention


def benchmark_dense(layer, states, rope, backend):
    if backend is None or backend[1] is None:
        raise SystemExit("This comparison needs verified grouped Metal attention.")
    lib, limit = backend
    stock = layer.processor
    for batch in (1, 2):
        inputs = (states[:batch, 226:], states[:batch, :226])
        layer.set_processor(stock)
        expected = layer(*inputs, image_rotary_emb=rope)
        layer.set_processor(mps_attention.MPSCogVideoXAttnProcessor())
        # Capture the actual post-rotary tensors for this layer. Check both
        # video and text outputs before timing the dense operation alone.
        with patch.object(
            mps_attention, "_run_dense", wraps=mps_attention._run_dense
        ) as dense:
            actual = layer(*inputs, image_rotary_emb=rope)
            dense.assert_called_once()
            if dense.call_args.kwargs["heads_per_group"] != limit:
                raise RuntimeError("Grouped dispatch did not run")
            _, q, k, v = dense.call_args.args
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        del expected, actual, dense
        reference = torch.nn.functional.scaled_dot_product_attention(q, k, v)

        def run(size):
            return mps_attention._run_dense(lib, q, k, v, heads_per_group=size)

        timings = {None: [], limit: []}
        for size in timings:
            torch.testing.assert_close(run(size), reference, rtol=0, atol=0)
        del reference
        print(f"Batch {batch}: dense, video and text outputs match exactly.")
        for i in range(8):
            for size in timings if i % 2 == 0 else reversed(timings):
                torch.mps.synchronize()
                start = time.perf_counter()
                result = run(size)
                torch.mps.synchronize()
                timings[size].append((time.perf_counter() - start) * 1000)
                del result
        for size, times in timings.items():
            heads = size or batch * k.size(1)
            scratch = heads * (k[0, 0].nbytes + v[0, 0].nbytes)
            print(
                f"{heads} heads per group: {scratch / 1e6:.1f} MB packed K/V, "
                f"median of 8 calls {statistics.median(times):.1f} ms"
            )
        del q, k, v


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dense", action="store_true", help="Compare all-head and grouped Metal dispatch"
    )
    args = parser.parse_args()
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

    if args.dense:
        return benchmark_dense(layer, states, rope, mps_attention._dense_library())

    stock = layer.processor
    previous = mps_attention.MPSCogVideoXAttnProcessor()
    metal = mps_attention.MPSCogVideoXAttnProcessor()
    preview = mps_attention.MPSCogVideoXAttnProcessor(windowed=True)

    def run(processor):
        layer.set_processor(processor)
        # Isolate the SDPA change from the earlier rotary optimization.
        context = (
            patch.object(
                mps_attention,
                "_full_attention",
                torch.nn.functional.scaled_dot_product_attention,
            )
            if processor is previous
            else nullcontext()
        )
        with context:
            torch.mps.synchronize()
            start = time.perf_counter()
            result = layer(states[:, 226:], states[:, :226], image_rotary_emb=rope)
            torch.mps.synchronize()
            return result, (time.perf_counter() - start) * 1000

    specialized = mps_attention._dense_library() is not None
    print("Full attention backend:", "packed Metal" if specialized else "PyTorch SDPA")
    reference, _ = run(stock)
    # A silent fallback would time the same processor twice.
    with (
        patch.object(
            mps_attention, "_run_dense", wraps=mps_attention._run_dense
        ) as dense,
        patch.object(
            mps_attention, "_rotary_kernel", wraps=mps_attention._rotary_kernel
        ) as kernel,
    ):
        candidate, _ = run(metal)
        kernel.assert_called_once()
        if specialized:
            dense.assert_called_once()
    torch.testing.assert_close(candidate, reference, rtol=0, atol=0)
    print("Video and text outputs match exactly.")
    del reference, candidate

    with patch.object(
        mps_attention, "_windowed_attention", wraps=mps_attention._windowed_attention
    ) as window:
        outputs, _ = run(preview)
        window.assert_called_once()
        if not all(torch.isfinite(t).all() for t in outputs):
            raise ValueError("Non-finite windowed output")
        del outputs

    timings = {stock: [], previous: [], metal: [], preview: []}
    for i in range(8):
        for processor in timings if i % 2 == 0 else reversed(timings):
            result, elapsed = run(processor)
            timings[processor].append(elapsed)
            del result
    baseline, rotary, optimized, local = map(statistics.median, timings.values())
    print(
        f"Median of 8 calls: Diffusers {baseline:.1f} ms, rotary only {rotary:.1f} ms, "
        f"full Metal {optimized:.1f} ms"
    )
    print(f"Full layer vs Diffusers: {100 * (optimized / baseline - 1):+.1f}%")
    if specialized:
        print(f"Full layer vs rotary only: {100 * (optimized / rotary - 1):+.1f}%")
    print(
        f"Windowed layer: {local:.1f} ms ({100 * (local / optimized - 1):+.1f}% vs full Metal)"
    )
    print("Preview mode also runs full layers. These timings cover one layer only.")


if __name__ == "__main__":
    main()
