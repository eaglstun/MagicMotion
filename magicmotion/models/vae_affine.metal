// CogVideoX decoder spatial normalization. x is the fresh, contiguous
// GroupNorm output in NCTHW order. Scale and bias are still at latent size.
#include <metal_stdlib>
using namespace metal;

kernel void vae_affine(device bfloat *x,
                       device const bfloat *scale,
                       device const bfloat *bias,
                       constant uint &spatial [[buffer(3)]],
                       constant uint &temporal [[buffer(4)]],
                       constant uint &latent_frames [[buffer(5)]],
                       constant uint &frames [[buffer(6)]],
                       uint3 pos [[thread_position_in_grid]],
                       uint3 size [[threads_per_grid]]) {
    uint frame = pos.z % frames;
    // The initial odd-length chunk keeps the first frame separate.
    uint source = frame / temporal;
    if ((frames & 1) && frame > 0)
        source = 1 + (frame - 1) / temporal;

    uint plane = pos.z / frames * latent_frames + source;
    uint row = plane * (size.y / spatial) + pos.y / spatial;
    uint p = row * (size.x / spatial) + pos.x / spatial;
    uint i = (pos.z * size.y + pos.y) * size.x + pos.x;

    // Round the product before adding the bias, as in the two PyTorch ops.
    bfloat product = bfloat(float(x[i]) * float(scale[p]));
    x[i] = bfloat(float(product) + float(bias[p]));
}
