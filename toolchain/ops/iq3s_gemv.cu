/*
 * iq3s_gemv.cu - y = W * x with W in ggml IQ3_S blocks, row-major [N, K].
 * K must be a multiple of 256.  Super-blocks (110 B = 256 weights) are
 * dequantized on the fly into the dot product, no per-thread scratch.
 *
 * grid points at the uploaded 2048-byte iq3s_grid codebook (512 uint32
 * entries, 4 bytes each), the same bytes iquant.c reads.
 *
 * The qs/signs/qh walks advance exactly as the reference dequantizer does
 * (qs += 8 and signs += 4 per half of a 64-weight pair, qh += 2 per pair),
 * and each group of 8 weights takes the first four grid values then the
 * last four, so the accumulation stays ascending in k.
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

__device__ static inline float iq3s_row_dot(const uint8_t *row, const float *x,
                                            int nb, const uint8_t *grid)
{
    float acc = 0.0f;
    int k = 0;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + b * 110;
        float d = qk_h2f(qk_rd16(blk));
        const uint8_t *qs = blk + 2;
        const uint8_t *qh = blk + 66;
        const uint8_t *signs = blk + 74;
        const uint8_t *sc = blk + 106;
        for (int ib32 = 0; ib32 < 8; ib32 += 2) {
            float db[2];
            db[0] = d * (1 + 2 * (float)(sc[ib32 / 2] & 0xf));
            db[1] = d * (1 + 2 * (float)(sc[ib32 / 2] >> 4));
            for (int h = 0; h < 2; h++) {
                for (int l = 0; l < 4; l++) {
                    const uint8_t *g1 = grid +
                        (uint32_t)(qs[2 * l] |
                                   ((qh[h] << (8 - 2 * l)) & 256)) * 4;
                    const uint8_t *g2 = grid +
                        (uint32_t)(qs[2 * l + 1] |
                                   ((qh[h] << (7 - 2 * l)) & 256)) * 4;
                    for (int j = 0; j < 4; j++) {
                        float w = db[h] * (float)g1[j] * iq_sgn(signs[l], j);
                        acc += w * x[k++];
                    }
                    for (int j = 0; j < 4; j++) {
                        float w = db[h] * (float)g2[j] *
                                  iq_sgn(signs[l], j + 4);
                        acc += w * x[k++];
                    }
                }
                qs += 8;
                signs += 4;
            }
            qh += 2;
        }
    }
    return acc;
}

// v3d_grid_stride
__global__ void iq3s_gemv(const uint8_t *W, const float *x, float *y,
                          int N, int K, const uint8_t *grid)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    int nb = K / 256;
    for (int r = i; r < N; r += stride)
        y[r] = iq3s_row_dot(W + (size_t)r * nb * 110, x, nb, grid);
}

#ifdef KUDA_SIM
float iq3s_row_dot_sim(const uint8_t *row, const float *x, int nb,
                       const uint8_t *grid)
{
    return iq3s_row_dot(row, x, nb, grid);
}
#endif

#ifdef __cplusplus
}
#endif