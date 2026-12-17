/*
 * iq2xs_gemv.cu - y = W * x with W in ggml IQ2_XS blocks, row-major [N, K].
 * K must be a multiple of 256.  Super-blocks (74 B = 256 weights) are
 * dequantized on the fly into the dot product, no per-thread scratch.
 *
 * grid points at the uploaded 4096-byte iq2xs_grid codebook (512 uint64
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

__device__ static inline float iq2xs_row_dot(const uint8_t *row,
                                             const float *x, int nb,
                                             const uint8_t *grid,
                                             const uint8_t *ksigns)
{
    float acc = 0.0f;
    int k = 0;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + b * 74;
        float d = qk_h2f(qk_rd16(blk));
        const uint8_t *qs = blk + 2;
        const uint8_t *sc = blk + 66;
        for (int ib32 = 0; ib32 < 8; ib32++) {
            float db[2];
            db[0] = d * (0.5f + (float)(sc[ib32] & 0xf)) * 0.25f;
            db[1] = d * (0.5f + (float)(sc[ib32] >> 4)) * 0.25f;
            for (int l = 0; l < 4; l++) {
                uint16_t v = qk_rd16(qs + 2 * (4 * ib32 + l));
                const uint8_t *g = grid + (uint32_t)(v & 511) * 8;
                uint8_t signs = ksigns[v >> 9];
                for (int j = 0; j < 8; j++) {
                    float w = db[l / 2] * (float)g[j] * iq_sgn(signs, j);
                    acc += w * x[k++];
                }
            }
        }
    }
    return acc;
}

// v3d_grid_stride
__global__ void iq2xs_gemv(const uint8_t *W, const float *x, float *y,
                           int N, int K, const uint8_t *grid,
                           const uint8_t *ksigns)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    int nb = K / 256;
    for (int r = i; r < N; r += stride)
        y[r] = iq2xs_row_dot(W + (size_t)r * nb * 74, x, nb, grid, ksigns);
}

#ifdef KUDA_SIM
float iq2xs_row_dot_sim(const uint8_t *row, const float *x, int nb,
                        const uint8_t *grid, const uint8_t *ksigns)
{
    return iq2xs_row_dot(row, x, nb, grid, ksigns);
}
#endif

#ifdef __cplusplus
}
#endif