/*
 * q4k_row.cu - dequantize one row of a Q4_K [K, N] tensor to fp32 y[K]
 * (embedding lookup).  One thread per 256-weight super-block.
 * Single source: nvcc -arch=sm_87 -cubin (GPU) or cc -x c -DKUDA_SIM (sim).
 */
#ifdef KUDA_SIM
#include "kuda_sim_shim.h"
#endif
#include "quant.h"

#ifdef __cplusplus
extern "C" {
#endif

__global__ void q4k_row(const uint8_t *W, float *y, int row, int K)
{
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    int nb = K / 256;
    if (b >= nb)
        return;
    const uint8_t *blk = W + ((size_t)row * nb + b) * 144;
    float d = qk_h2f(qk_rd16(blk));
    float dmin = qk_h2f(qk_rd16(blk + 2));
    const uint8_t *sc = blk + 4;
    const uint8_t *qs = blk + 16;
    float *yb = y + b * 256;
    for (int j = 0; j < 8; j++) {
        float s, m;
        qk_scale_min(sc, j, &s, &m);
        float ds = d * s, mm = dmin * m;
        const uint8_t *q = qs + (j / 2) * 32;
        if (j & 1) {
            for (int l = 0; l < 32; l++)
                yb[j * 32 + l] = ds * (float)(q[l] >> 4) - mm;
        } else {
            for (int l = 0; l < 32; l++)
                yb[j * 32 + l] = ds * (float)(q[l] & 0xF) - mm;
        }
    }
}

__global__ void q4k_rowr(const uint8_t *W, float *y, int row, int K)
{
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    int nb = K / 256;
    if (b >= nb)
        return;
    int rg = row >> 4, gr = row & 15, half = gr >> 3;
    const uint8_t *G = W + ((size_t)rg * nb + b) * 2304;
    const uint8_t *blk = G + gr * 16;
    float d = qk_h2f(qk_rd16(blk));
    float dmin = qk_h2f(qk_rd16(blk + 2));
    const uint8_t *sc = blk + 4;
    float *yb = y + b * 256;
    for (int j = 0; j < 8; j++) {
        float s, m;
        qk_scale_min(sc, j, &s, &m);
        float ds = d * s, mm = dmin * m;
        for (int l = 0; l < 32; l++) {
            int lane = (gr & 7) * 4 + l / 8;
            const uint8_t *q = G + 256 + (j / 2) * 512 + half * 256 +
                               lane * 8 + (l & 7);
            int v = (j & 1) ? (*q >> 4) : (*q & 0xF);
            yb[j * 32 + l] = ds * (float)v - mm;
        }
    }
}

#ifdef __cplusplus
}
#endif