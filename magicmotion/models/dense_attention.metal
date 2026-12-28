// Dense BF16 attention for the 49-frame CogVideoX-5B grid on M4 Max.
// One SIMD group keeps 16 queries and their FP32 accumulators in registers.
// Only a 16 x 32 tile of logits is live at any point.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

constant uint tokens = 17776;  // 226 text + 13 * 30 * 45 video
#define UNROLL _Pragma("clang loop unroll(full)")

// The lane mapping of 8 x 8 fragments is GPU-specific. The host checks
// the GPU model and validates against PyTorch before enabling this kernel.
inline uint2 coordinates(uint lane) {
    return uint2(((lane >> 1) & 3) + ((lane >> 2) & 4),
                 ((lane & 1) * 2) + ((lane >> 1) & 4));
}

template <typename T>
inline thread vec<T, 2>& pair_of(thread simdgroup_matrix<T, 8, 8>& tile) {
    return reinterpret_cast<thread vec<T, 2>&>(tile.thread_elements());
}

// Transpose K within each fragment. Store four consecutive pairs for
// each lane so the inner loop can load them together for every query tile.
kernel void pack_kv(device const bfloat *k, device const bfloat *v,
                    device bfloat2 *packed_k, device bfloat2 *packed_v,
                    uint idx [[thread_position_in_grid]]) {
    uint lane = idx % 32;
    uint2 rc = coordinates(lane);
    uint offset = (idx / 256) * 512 + ((idx / 32) % 8) * 8;
    uint dest = (idx / 128) * 128 + lane * 4 + (idx / 32) % 4;
    packed_k[dest] = bfloat2(k[offset + rc.y * 64 + rc.x],
                             k[offset + (rc.y + 1) * 64 + rc.x]);
    packed_v[dest] = *(device const bfloat2 *)(v + offset + rc.x * 64 + rc.y);
}

kernel void dense(device const bfloat2 *q, device const bfloat2 *k,
                  device const bfloat2 *v, device bfloat2 *out,
                  uint2 group [[threadgroup_position_in_grid]],
                  uint simd [[simdgroup_index_in_threadgroup]],
                  uint lane [[thread_index_in_simdgroup]]) {
    uint first = (group.x * 4 + simd) * 16;
    if (first >= tokens) return;

    uint2 rc = coordinates(lane);
    uint base = group.y * tokens * 32;
    uint origin = base + (first + rc.x) * 32 + rc.y / 2;
    simdgroup_bfloat8x8 query[2][8];
    simdgroup_float8x8 acc[2][8];
    float peak[2], norm[2];

    UNROLL for (int i = 0; i < 2; i++) {
        peak[i] = -INFINITY;
        norm[i] = 0;
        UNROLL for (int d = 0; d < 8; d++) {
            pair_of(query[i][d]) = q[origin + i * 256 + d * 4];
            pair_of(acc[i][d]) = float2(0);
        }
    }

    for (uint start = 0; start < tokens; start += 32) {
        simdgroup_float8x8 score[2][4];
        UNROLL for (int i = 0; i < 2; i++)
            UNROLL for (int j = 0; j < 4; j++)
                pair_of(score[i][j]) = float2(0);

        // Clamp the last partial tile's loads and mask those logits below.
        UNROLL for (int j = 0; j < 4; j++) {
            uint pos = base + min(start + j * 8, tokens - 8) * 32 + lane * 4;
            UNROLL for (int d = 0; d < 8; d++) {
                simdgroup_bfloat8x8 key;
                pair_of(key) = k[pos + (d / 4) * 128 + d % 4];
                UNROLL for (int i = 0; i < 2; i++)
                    simdgroup_multiply_accumulate(score[i][j], query[i][d], key, score[i][j]);
            }
        }

        UNROLL for (int i = 0; i < 2; i++) {
            float2 maximum = float2(peak[i]);
            UNROLL for (int j = 0; j < 4; j++) {
                // Fold 1/sqrt(64) and conversion to log base two into one scale.
                float2 x = pair_of(score[i][j]) * (1.44269504089f / 8);
                if (start + j * 8 >= tokens) x = float2(-INFINITY);
                pair_of(score[i][j]) = x;
                maximum = max(maximum, x);
            }
            float next = max(maximum.x, maximum.y);
            next = max(next, simd_shuffle_xor(next, 1));
            next = max(next, simd_shuffle_xor(next, 8));

            // Online softmax. Rescale both running sums to the new peak.
            float factor = fast::exp2(peak[i] - next);
            peak[i] = next;
            float total = norm[i] * factor;
            UNROLL for (int j = 0; j < 4; j++)
                pair_of(score[i][j]) = fast::exp2(pair_of(score[i][j]) - next);

            // Match PyTorch's reduction order within each 16-key half tile.
            UNROLL for (int j = 0; j < 4; j += 2) {
                float2 a = pair_of(score[i][j]), b = pair_of(score[i][j+1]);
                float sum = (a.x + a.y) + (b.x + b.y);
                sum += simd_shuffle_xor(sum, 1);
                sum += simd_shuffle_xor(sum, 8);
                total += sum;
            }
            norm[i] = total;
            UNROLL for (int d = 0; d < 8; d++) pair_of(acc[i][d]) *= factor;
        }

        UNROLL for (int j = 0; j < 4; j++) {
            uint pos = base + min(start + j * 8, tokens - 8) * 32 + lane * 4;
            UNROLL for (int d = 0; d < 8; d++) {
                simdgroup_bfloat8x8 value;
                pair_of(value) = v[pos + (d / 4) * 128 + d % 4];
                UNROLL for (int i = 0; i < 2; i++)
                    simdgroup_multiply_accumulate(acc[i][d], score[i][j], value, acc[i][d]);
            }
        }
    }
    UNROLL for (int i = 0; i < 2; i++)
        UNROLL for (int d = 0; d < 8; d++)
            out[origin + i * 256 + d * 4] = bfloat2(pair_of(acc[i][d]) * (1.0f / norm[i]));
}
