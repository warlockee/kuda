/*
 * iq2s_gemv.cu - y = W * x with W in ggml IQ2_S blocks, row-major [N, K].
 * K must be a multiple of 256.  Super-blocks (82 B = 256 weights) are
 * dequantized on the fly into the dot product, no per-thread scratch.
 *
 * grid points at the uploaded 8192-byte iq2s_grid codebook (1024
 * little-endian uint64 entries), the same bytes iquant.c reads.
 *
 * Portable scalar formulation: one thread per row, grid-stride, so any 1D
 * launch config works and the GPU and CPU-sim paths accumulate in the same
 * order.  Single source: nvcc -cubin (GPU) or cc -x c -DKUDA_SIM (sim).
 * The sim twin is bit-identical to host dequant + sequential F32 dot.
 */
#ifdef KUDA_SIM
#include "kuda_sim_shim.h"
#endif
#include "iq_common.h"

#ifdef __cplusplus
extern "C" {
#endif

__device__ static inline float iq2s_row_dot(const uint8_t *row, const float *x,
                                            int nb, const uint8_t *grid)
{
    float acc = 0.0f;
    int k = 0;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + b * 82;
        float d = qk_h2f(qk_rd16(blk));
        const uint8_t *qs = blk + 2;
        const uint8_t *qh = blk + 66;
        const uint8_t *sc = blk + 74;
        for (int ib32 = 0; ib32 < 8; ib32++) {
            float db[2];
            db[0] = d * (0.5f + (float)(sc[ib32] & 0xf)) * 0.25f;
            db[1] = d * (0.5f + (float)(sc[ib32] >> 4)) * 0.25f;
            for (int l = 0; l < 4; l++) {
                uint32_t idx = (uint32_t)qs[4 * ib32 + l] |
                               (((uint32_t)qh[ib32] << (8 - 2 * l)) & 0x300u);
                const uint8_t *g = grid + idx * 8;
                uint8_t signs = qs[32 + 4 * ib32 + l];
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
__global__ void iq2s_gemv(const uint8_t *W, const float *x, float *y,
                          int N, int K, const uint8_t *grid)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    int nb = K / 256;
    for (int r = i; r < N; r += stride)
        y[r] = iq2s_row_dot(W + (size_t)r * nb * 82, x, nb, grid);
}

/* q4o matvec_group encapsulation: count [N,K] IQ2_S matrices live in one
 * buffer at byte offsets w_off[m]; member m reads x + x_off[m] BYTES and
 * writes y + m*N.  Reuses iq2s_row_dot verbatim, so every row is bit-exact
 * with the per-expert iq2s_gemv (the encapsulation gate). */
__global__ void iq2s_gemv_group(const uint8_t *W, const uint32_t *w_off,
                                const float *x, const uint32_t *x_off,
                                float *y, int N, int K, int count,
                                const uint8_t *grid)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    int nb = K / 256;
    for (int r = i; r < N; r += stride)
        for (int m = 0; m < count; m++) {
            const uint8_t *Wm = W + w_off[m];
            const float *xm =
                (const float *)((const uint8_t *)x + x_off[m]);
            y[(size_t)m * N + r] =
                iq2s_row_dot(Wm + (size_t)r * nb * 82, xm, nb, grid);
        }
}

#ifdef KUDA_SIM
float iq2s_row_dot_sim(const uint8_t *row, const float *x, int nb,
                       const uint8_t *grid)
{
    return iq2s_row_dot(row, x, nb, grid);
}
#endif

#ifdef __cplusplus
}
#endif