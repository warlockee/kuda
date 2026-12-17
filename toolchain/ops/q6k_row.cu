/*
 * q6k_row.cu - dequantize one row of a Q6_K [K, N] tensor to fp32 y[K]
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

__global__ void q6k_row(const uint8_t *W, float *y, int row, int K)
{
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    int nb = K / 256;
    if (b >= nb)
        return;
    const uint8_t *blk = W + ((size_t)row * nb + b) * 210;
    float d = qk_h2f(qk_rd16(blk + 208));
    float *yb = y + b * 256;
    for (int n = 0; n < 256; n += 128) {
        const uint8_t *ql = blk + n / 2;
        const uint8_t *qh = blk + 128 + n / 4;
        const int8_t *sc = (const int8_t *)(blk + 192) + n / 16;
        for (int l = 0; l < 32; l++) {
            int is = l / 16;
            yb[n + l]      = d * (float)sc[is]     * (float)qk_q6q(ql, qh, l, 0);
            yb[n + l + 32] = d * (float)sc[is + 2] * (float)qk_q6q(ql, qh, l, 1);
            yb[n + l + 64] = d * (float)sc[is + 4] * (float)qk_q6q(ql, qh, l, 2);
            yb[n + l + 96] = d * (float)sc[is + 6] * (float)qk_q6q(ql, qh, l, 3);
        }
    }
}

#if (defined(KUDACC_PORTABLE) && !defined(KUDACC_RV)) || defined(KUDA_SIM)
/* 212-byte padded layout (engine q6k_repack_pad): same byte-wise dequant,
 * block stride 212 keeps every block 4-byte aligned for the gemv twin */
__global__ void q6k_roww(const uint8_t *W, float *y, int row, int K)
{
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    int nb = K / 256;
    if (b >= nb)
        return;
    const uint8_t *blk = W + ((size_t)row * nb + b) * 212;
    float d = qk_h2f(qk_rd16(blk + 208));
    float *yb = y + b * 256;
    for (int n = 0; n < 256; n += 128) {
        const uint8_t *ql = blk + n / 2;
        const uint8_t *qh = blk + 128 + n / 4;
        const int8_t *sc = (const int8_t *)(blk + 192) + n / 16;
        for (int l = 0; l < 32; l++) {
            int is = l / 16;
            yb[n + l]      = d * (float)sc[is]     * (float)qk_q6q(ql, qh, l, 0);
            yb[n + l + 32] = d * (float)sc[is + 2] * (float)qk_q6q(ql, qh, l, 1);
            yb[n + l + 64] = d * (float)sc[is + 4] * (float)qk_q6q(ql, qh, l, 2);
            yb[n + l + 96] = d * (float)sc[is + 6] * (float)qk_q6q(ql, qh, l, 3);
        }
    }
}
#endif

__global__ void q6k_rowr(const uint8_t *W, float *y, int row, int K)
{
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    int nb = K / 256;
    if (b >= nb)
        return;
    int rg = row >> 4, gr = row & 15;
    const uint8_t *G = W + ((size_t)rg * nb + b) * 3360;
    float d = qk_h2f(qk_rd16(G + 256 + gr * 2));
    float *yb = y + b * 256;
    for (int n = 0; n < 256; n += 128) {
        int nh = n / 128;
        const int8_t *sc = (const int8_t *)(G + gr * 16) + nh * 8;
        for (int l = 0; l < 32; l++) {
            int is = l / 16;
            yb[n + l]      = d * (float)sc[is]     * (float)qk_q6qr(G, gr, nh, l, 0);
            yb[n + l + 32] = d * (float)sc[is + 2] * (float)qk_q6qr(G, gr, nh, l, 1);
            yb[n + l + 64] = d * (float)sc[is + 4] * (float)qk_q6qr(G, gr, nh, l, 2);
            yb[n + l + 96] = d * (float)sc[is + 6] * (float)qk_q6qr(G, gr, nh, l, 3);
        }
    }
}

#ifdef __cplusplus
}
#endif