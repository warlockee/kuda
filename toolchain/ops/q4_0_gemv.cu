/*
 * q4_0_gemv.cu - y = W * x with W in ggml Q4_0 blocks (18 B = 32 weights),
 * plus q4_0_row embedding row dequantization.
 * Compiled natively by kudacc (--target spacemit.k3) to RV64GCV + Zfh.
 */
#ifdef KUDA_SIM
#include "kuda_sim_shim.h"
#endif
#include "quant.h"

#ifdef __cplusplus
extern "C" {
#endif

__device__ static inline float q4_0_row_dot(const uint8_t *row, const float *x,
                                            int nb)
{
    float vsum0[16], vsum1[16];
    for (int l = 0; l < 16; l++) {
        vsum0[l] = 0.0f;
        vsum1[l] = 0.0f;
    }
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + (size_t)b * 18;
        float d = qk_h2f(qk_rd16(blk));
        const uint8_t *qs = blk + 2;
        const float *xb = x + (size_t)b * 32;
        for (int l = 0; l < 16; l++) {
            uint8_t q = qs[l];
            vsum0[l] += (d * (float)((int)(q & 0xFu) - 8)) * xb[l];
            vsum1[l] += (d * (float)((int)(q >> 4)   - 8)) * xb[l + 16];
        }
    }
    float acc = 0.0f;
    for (int l = 0; l < 16; l++)
        acc += vsum0[l] + vsum1[l];
    return acc;
}

// v3d_grid_stride
__global__ void q4_0_gemv(const uint8_t *W, const float *x, float *y,
                          int N, int K)
{
    int nb = K >> 5;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N;
         i += gridDim.x * blockDim.x)
        y[i] = q4_0_row_dot(W + (size_t)i * (size_t)nb * 18, x, nb);
}

__global__ void q4_0_row(const uint8_t *W, float *y, int row, int K)
{
    int nb = K >> 5;
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nb)
        return;
    const uint8_t *blk = W + ((size_t)row * (size_t)nb + (size_t)b) * 18;
    float d = qk_h2f(qk_rd16(blk));
    const uint8_t *qs = blk + 2;
    float *yb = y + (size_t)b * 32;
    for (int l = 0; l < 16; l++) {
        uint8_t q = qs[l];
        yb[l]      = d * (float)((int)(q & 0xFu) - 8);
        yb[l + 16] = d * (float)((int)(q >> 4)   - 8);
    }
}

#ifdef __cplusplus
}
#endif
