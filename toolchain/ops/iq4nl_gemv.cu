/*
 * iq4nl_gemv.cu - y = W * x with W in ggml IQ4_NL blocks, row-major [N, K].
 * K must be a multiple of 32 (IQ4_NL is the one i-quant type whose block is
 * 32 weights, not a 256-weight super-block).  Blocks (18 B = 32 weights)
 * are dequantized on the fly into the dot product, no per-thread scratch.
 *
 * kv points at the uploaded 16-byte kvalues_iq4nl table (int8 values), the
 * same bytes iquant.c reads.  The low nibbles carry weights 0..15 and the
 * high nibbles weights 16..31, so the two nibble passes are separate loops
 * to keep the accumulation ascending in k.
 *
 * Portable scalar formulation: one thread per row, grid-stride, so any 1D
 * launch config works and the GPU and CPU-sim paths accumulate in the same
 * order.  Single source: nvcc -cubin (GPU) or cc -x c -DKUDA_SIM (sim).
 */
#ifdef KUDA_SIM
#include "kuda_sim_shim.h"
#endif
#include "iq_common.h"

#ifdef __cplusplus
extern "C" {
#endif

__device__ static inline float iq4nl_row_dot(const uint8_t *row,
                                             const float *x, int nb,
                                             const uint8_t *kv)
{
    const int8_t *val = (const int8_t *)kv;
    float acc = 0.0f;
    int k = 0;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + b * 18;
        float d = qk_h2f(qk_rd16(blk));
        const uint8_t *qs = blk + 2;
        for (int j = 0; j < 16; j++) {
            float w = d * (float)val[qs[j] & 0xf];
            acc += w * x[k++];
        }
        for (int j = 0; j < 16; j++) {
            float w = d * (float)val[qs[j] >> 4];
            acc += w * x[k++];
        }
    }
    return acc;
}

// v3d_grid_stride
__global__ void iq4nl_gemv(const uint8_t *W, const float *x, float *y,
                           int N, int K, const uint8_t *kv)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    int nb = K / 32;
    for (int r = i; r < N; r += stride)
        y[r] = iq4nl_row_dot(W + (size_t)r * nb * 18, x, nb, kv);
}

#ifdef KUDA_SIM
float iq4nl_row_dot_sim(const uint8_t *row, const float *x, int nb,
                        const uint8_t *kv)
{
    return iq4nl_row_dot(row, x, nb, kv);
}
#endif

#ifdef __cplusplus
}
#endif