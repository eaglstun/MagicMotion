// CogVideoX-5B BF16 feed-forward projections. Each group of 64 threads
// computes a 32 x 64 output tile.
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

inline bfloat gelu(bfloat input) {
    // Match PyTorch's tanh GELU, including rounding the linear result to
    // BF16 before applying the nonlinearity and clamping fast::tanh.
    float x = float(input);
    float inner = (M_SQRT2_F * M_2_SQRTPI_F * 0.5f) * (x + 0.044715f * x * x * x);
    return bfloat(0.5f * x * (1.0f + fast::tanh(clamp(inner, -10.f, 10.f))));
}

template<int inputs, int outputs, bool activate>
inline void project(device bfloat *x, device bfloat *weight, device bfloat *bias,
                    device bfloat *out, uint2 tile, uint rows) {
    // Weights are stored as [outputs, inputs]. Tensor extents list the
    // contiguous axis first. Transpose the right operand inside matmul.
    using Matrix = tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    auto X = Matrix(x, dextents<int, 2>(inputs, rows));
    auto W = Matrix(weight, dextents<int, 2>(inputs, outputs));

    // For the 12,288-wide output projection, MPS reduces two 6,144-wide
    // products independently. A single long reduction changes BF16 outputs.
    constexpr int depth = activate ? inputs : inputs / 2;
    constexpr auto desc = matmul2d_descriptor(32, 64, depth, false, true, true);
    matmul2d<desc, execution_simdgroups<2>> op;
    // For 17,776 rows, read the last full tile and only write its last
    // 16 rows. No out-of-bounds slices or duplicate stores between groups.
    uint first = tile.y * 32;
    int row = min(first, rows - 32u), col = tile.x * 64;
    auto A = X.slice<depth, 32>(0, row);
    auto B = W.slice<depth, 64>(0, col);
    auto acc = op.template get_destination_cooperative_tensor<decltype(A), decltype(B), float>();
    op.run(A, B, acc);

    if constexpr (!activate) {
        auto A2 = X.slice<depth, 32>(depth, row);
        auto B2 = W.slice<depth, 64>(depth, col);
        auto other = op.template get_destination_cooperative_tensor<decltype(A2), decltype(B2), float>();
        op.run(A2, B2, other);
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < acc.get_capacity(); ++i)
            if (acc.is_valid_element(i)) acc[i] += other[i];
    }

    #pragma clang loop unroll(full)
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto coord = acc.get_multidimensional_index(i);
        if (row + coord[1] < first) continue;
        int channel = col + coord[0];
        bfloat value = bfloat(acc[i] + float(bias[channel]));
        out[(row + coord[1]) * outputs + channel] = activate ? gelu(value) : value;
    }
}

kernel void expand_gelu(device bfloat *x, device bfloat *weight, device bfloat *bias,
                        device bfloat *out, constant uint &rows,
                        uint2 tile [[threadgroup_position_in_grid]]) {
    project<3072, 12288, true>(x, weight, bias, out, tile, rows);
}

kernel void contract(device bfloat *x, device bfloat *weight, device bfloat *bias,
                     device bfloat *out, constant uint &rows,
                     uint2 tile [[threadgroup_position_in_grid]]) {
    project<12288, 3072, false>(x, weight, bias, out, tile, rows);
}
