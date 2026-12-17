/*
 * iq2xxs_gemv.cu - y = W * x with W in ggml IQ2_XXS blocks, row-major [N, K].
 * K must be a multiple of 256.  Super-blocks (66 B = 256 weights) are
 * dequantized on the fly into the dot product, no per-thread scratch.
 *
 * grid points at the uploaded 2048-byte iq2xxs_grid codebook (256 uint64
 * entries); ksigns at the uploaded 128-byte ksigns_iq2xs table.  Same bytes
 * iquant.c reads.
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

__device__ static inline float iq2xxs_row_dot(const uint8_t *row,
                                              const float *x, int nb,
                                              const uint8_t *grid,
                                              const uint8_t *ksigns)
{
    float acc = 0.0f;
    int k = 0;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + b * 66;
        float d = qk_h2f(qk_rd16(blk));
        const uint8_t *qs = blk + 2;
        for (int ib32 = 0; ib32 < 8; ib32++) {
            uint32_t aux = iq_rd32(qs + 8 * ib32 + 4);
            float db = d * (0.5f + (float)(aux >> 28)) * 0.25f;
            for (int l = 0; l < 4; l++) {
                const uint8_t *g = grid + (uint32_t)qs[8 * ib32 + l] * 8;
                uint8_t signs = ksigns[(aux >> (7 * l)) & 127];
                for (int j = 0; j < 8; j++) {
                    float w = db * (float)g[j] * iq_sgn(signs, j);
                    acc += w * x[k++];
                }
            }
        }
    }
    return acc;
}

// v3d_grid_stride
__global__ void iq2xxs_gemv(const uint8_t *W, const float *x, float *y,
                            int N, int K, const uint8_t *grid,
                            const uint8_t *ksigns)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    int nb = K / 256;
    for (int r = i; r < N; r += stride)
        y[r] = iq2xxs_row_dot(W + (size_t)r * nb * 66, x, nb, grid, ksigns);
}

#ifdef KUDA_SIM
float iq2xxs_row_dot_sim(const uint8_t *row, const float *x, int nb,
                         const uint8_t *grid, const uint8_t *ksigns)
{
    return iq2xxs_row_dot(row, x, nb, grid, ksigns);
}
#endif

#ifdef __cplusplus
}
#endif