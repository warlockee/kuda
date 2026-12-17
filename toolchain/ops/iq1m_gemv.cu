/*
 * iq1m_gemv.cu - y = W * x with W in ggml IQ1_M blocks, row-major [N, K].
 * K must be a multiple of 256.  Super-blocks (56 B = 256 weights) are
 * dequantized on the fly into the dot product, no per-thread scratch.
 *
 * grid points at the uploaded 16384-byte iq1s_grid codebook (2048 uint64
 * entries) read as int8 values, the same bytes iquant.c reads.  IQ1_M has
 * no leading f16: the super-block scale is packed into the top nibbles of
 * the four 16-bit scale words.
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

__device__ static inline float iq1m_row_dot(const uint8_t *row, const float *x,
                                            int nb, const uint8_t *grid)
{
    float acc = 0.0f;
    int k = 0;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + b * 56;
        const uint8_t *qs = blk;
        const uint8_t *qh = blk + 32;
        uint16_t sc[4];
        for (int j = 0; j < 4; j++)
            sc[j] = qk_rd16(blk + 48 + 2 * j);
        uint16_t ds = (uint16_t)((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) |
                                 ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000));
        float d = qk_h2f(ds);
        for (int ib32 = 0; ib32 < 8; ib32++) {
            float dl[2];
            dl[0] = d * (float)(2 * ((sc[ib32 / 2] >> (6 * (ib32 % 2))) & 7) + 1);
            dl[1] = d * (float)(2 * ((sc[ib32 / 2] >> (6 * (ib32 % 2) + 3)) & 7) + 1);
            uint32_t idx[4];
            idx[0] = (uint32_t)qs[0] | (((uint32_t)qh[0] << 8) & 0x700u);
            idx[1] = (uint32_t)qs[1] | (((uint32_t)qh[0] << 4) & 0x700u);
            idx[2] = (uint32_t)qs[2] | (((uint32_t)qh[1] << 8) & 0x700u);
            idx[3] = (uint32_t)qs[3] | (((uint32_t)qh[1] << 4) & 0x700u);
            float delta[4];
            delta[0] = (qh[0] & 0x08) ? -IQ_DELTA : IQ_DELTA;
            delta[1] = (qh[0] & 0x80) ? -IQ_DELTA : IQ_DELTA;
            delta[2] = (qh[1] & 0x08) ? -IQ_DELTA : IQ_DELTA;
            delta[3] = (qh[1] & 0x80) ? -IQ_DELTA : IQ_DELTA;
            for (int l = 0; l < 4; l++) {
                const int8_t *g = (const int8_t *)(grid + idx[l] * 8);
                for (int j = 0; j < 8; j++) {
                    float w = dl[l / 2] * ((float)g[j] + delta[l]);
                    acc += w * x[k++];
                }
            }
            qs += 4;
            qh += 2;
        }
    }
    return acc;
}

// v3d_grid_stride
__global__ void iq1m_gemv(const uint8_t *W, const float *x, float *y,
                          int N, int K, const uint8_t *grid)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    int nb = K / 256;
    for (int r = i; r < N; r += stride)
        y[r] = iq1m_row_dot(W + (size_t)r * nb * 56, x, nb, grid);
}

#ifdef KUDA_SIM
float iq1m_row_dot_sim(const uint8_t *row, const float *x, int nb,
                       const uint8_t *grid)
{
    return iq1m_row_dot(row, x, nb, grid);
}
#endif

#ifdef __cplusplus
}
#endif