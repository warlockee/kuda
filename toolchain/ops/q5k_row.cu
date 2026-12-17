/*
 * q5k_row.cu - dequantize one row of a Q5_K [K, N] tensor to fp32 y[K]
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

__global__ void q5k_row(const uint8_t *W, float *y, int row, int K)
{
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    int nb = K / 256;
    if (b >= nb)
        return;
    const uint8_t *blk = W + ((size_t)row * nb + b) * 176;
    float d = qk_h2f(qk_rd16(blk));
    float dmin = qk_h2f(qk_rd16(blk + 2));
    const uint8_t *sc = blk + 4;
    const uint8_t *qh = blk + 16;
    const uint8_t *ql = blk + 48;
    float *yb = y + b * 256;
    for (int j = 0; j < 8; j++) {
        float s, m;
        qk_scale_min(sc, j, &s, &m);
        float ds = d * s, mm = dmin * m;
        for (int l = 0; l < 32; l++) {
            uint8_t byte = ql[(j / 2) * 32 + l];
            uint32_t v = (j & 1) ? (byte >> 4) : (byte & 0xF);
            v |= ((qh[l] >> j) & 1) << 4;
            yb[j * 32 + l] = ds * (float)v - mm;
        }
    }
}

#ifdef __cplusplus
}
#endif