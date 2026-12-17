/*
 * iq1s_gemv.cu - y = W * x with W in ggml IQ1_S blocks, row-major [N, K].
 * K must be a multiple of 256.  Super-blocks (50 B = 256 weights) are
 * dequantized on the fly into the dot product, no per-thread scratch.
 *
 * grid points at the uploaded 16384-byte iq1s_grid codebook (2048 uint64
 * entries) read as int8 values, the same bytes iquant.c reads.  Each weight
 * is dl * (grid_value + delta) with delta = +-IQ_DELTA.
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

__device__ static inline float iq1s_row_dot(const uint8_t *row, const float *x,
                                            int nb, const uint8_t *grid)
{
    float acc = 0.0f;
    int k = 0;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + b * 50;
        float d = qk_h2f(qk_rd16(blk));
        const uint8_t *qs = blk + 2;
        const uint8_t *qh = blk + 34;
        for (int ib32 = 0; ib32 < 8; ib32++) {
            uint16_t h = qk_rd16(qh + 2 * ib32);
            float dl = d * (float)(2 * ((h >> 12) & 7) + 1);
            float delta = (h & 0x8000) ? -IQ_DELTA : IQ_DELTA;
            for (int l = 0; l < 4; l++) {
                uint32_t idx = (uint32_t)qs[4 * ib32 + l] |
                               ((((uint32_t)h >> (3 * l)) & 7) << 8);
                const int8_t *g = (const int8_t *)(grid + idx * 8);
                for (int j = 0; j < 8; j++) {
                    float w = dl * ((float)g[j] + delta);
                    acc += w * x[k++];
                }
            }
        }
    }
    return acc;
}

// v3d_grid_stride
__global__ void iq1s_gemv(const uint8_t *W, const float *x, float *y,
                          int N, int K, const uint8_t *grid)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    int nb = K / 256;
    for (int r = i; r < N; r += stride)
        y[r] = iq1s_row_dot(W + (size_t)r * nb * 50, x, nb, grid);
}

#ifdef KUDA_SIM
float iq1s_row_dot_sim(const uint8_t *row, const float *x, int nb,
                       const uint8_t *grid)
{
    return iq1s_row_dot(row, x, nb, grid);
}
#endif

#ifdef __cplusplus
}
#endif