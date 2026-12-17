/*
 * GGUF Q5_K: 256 weights in 176 bytes, with eight scale/min groups.
 * CUDA assigns a warp to each row and one lane to each column of a group.
 * All eight groups share the same 32-byte high-bit plane.
 */
#include "quant.h"

#ifdef __cplusplus
extern "C" {
#endif

#ifdef KUDACC_RV
__device__ static inline float q5k_row_dot(const uint8_t *row, const float *x,
                                           int nb)
{
    float acc = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + (size_t)b * 176;
        float d = qk_h2f(qk_rd16(blk));
        float dmin = qk_h2f(qk_rd16(blk + 2));
        const uint8_t *sc = blk + 4;
        const uint8_t *qh = blk + 16;
        const uint8_t *qs = blk + 48;
        const float *xb = x + (size_t)b * 256;
        for (int p = 0; p < 4; p++) {
            float s0, m0, s1, m1;
            qk_scale_min(sc, 2 * p, &s0, &m0);
            qk_scale_min(sc, 2 * p + 1, &s1, &m1);
            float ds0 = d * s0, dm0 = dmin * m0;
            float ds1 = d * s1, dm1 = dmin * m1;
            const uint8_t *q = qs + p * 32;
            const float *x0 = xb + p * 64;
            const float *x1 = x0 + 32;
            int b0 = 2 * p;
            int b1 = 2 * p + 1;
            for (int l = 0; l < 32; l++) {
                uint8_t ql = q[l];
                uint8_t hi = qh[l];
                int q0 = (int)(ql & 0xFu) | (((int)(hi >> b0) & 1) << 4);
                int q1 = (int)(ql >> 4)   | (((int)(hi >> b1) & 1) << 4);
                acc += (ds0 * (float)q0 - dm0) * x0[l]
                     + (ds1 * (float)q1 - dm1) * x1[l];
            }
        }
    }
    return acc;
}
#endif

// v3d_grid_stride
__global__ void q5k_gemv(const uint8_t *W, const float *x, float *y,
                        int N, int K)
{
    if (K <= 0 || K % 256)
        return;
    int nb = K / 256;
#ifdef __NVCC__
    int lane = threadIdx.x & 31;
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (warp >= N)
        return;
    const uint8_t *row = W + (size_t)warp * nb * 176;
    float sum = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *block = row + (size_t)b * 176;
        /* The 176-byte blocks preserve the matrix's 16-byte alignment. */
        uint4 header = ((const uint4 *)block)[0];
        float d = qk_h2f_hw(header.x);
        float dmin = qk_h2f_hw(header.x >> 16);
        unsigned high = block[16 + lane];
        const float *v = x + b * 256 + lane;
        #pragma unroll
        for (int pair = 0; pair < 4; pair++) {
            unsigned low = block[48 + pair * 32 + lane];
            #pragma unroll
            for (int half = 0; half < 2; half++) {
                int group = pair * 2 + half;
                float s, m;
                qk_scale_min_w(header.y, header.z, header.w, group, &s, &m);
                unsigned q = ((low >> (half * 4)) & 15) |
                             (((high >> group) & 1) << 4);
                sum += ((d * s) * q - dmin * m) * v[group * 32];
            }
        }
    }
    for (int offset = 16; offset; offset /= 2)
        sum += __shfl_down_sync(0xffffffffu, sum, offset);
    if (lane == 0)
        y[warp] = sum;
#elif defined(KUDA_SIM)
    for (int r = 0; r < N; r++) {
        const uint8_t *row = W + (size_t)r * nb * 176;
        float sum = 0.0f;
        for (int b = 0; b < nb; b++) {
        const uint8_t *block = row + (size_t)b * 176;
            float d = qk_packed_h2f(qk_rd16(block));
            float dmin = qk_packed_h2f(qk_rd16(block + 2));
            for (int group = 0; group < 8; group++) {
                float s, m;
                qk_scale_min(block + 4, group, &s, &m);
                float ds = d * s, mm = dmin * m;
                const uint8_t *low = block + 48 + (group / 2) * 32;
                for (int lane = 0; lane < 32; lane++) {
                    unsigned q = ((low[lane] >> ((group & 1) * 4)) & 15) |
                                 (((block[16 + lane] >> group) & 1) << 4);
                    sum += (ds * q - mm) * x[b * 256 + group * 32 + lane];
                }
            }
        }
        y[r] = sum;
    }
#elif defined(KUDACC_RV)
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N;
         i += gridDim.x * blockDim.x)
        y[i] = q5k_row_dot(W + (size_t)i * nb * 176, x, nb);
#else
    /* Grid-stride warp-per-row path for kudacc, matching the N*32 launch
     * geometry in llm.c / packed_ops.c and gemv.cu's shuffle reduction. */
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int nw = (gridDim.x * blockDim.x) >> 5;
    for (int r = warp; r < N; r += nw) {
        const uint8_t *row = W + (size_t)r * nb * 176;
        float sum = 0.0f;
        for (int b = 0; b < nb; b++) {
            const uint8_t *block = row + (size_t)b * 176;
            float d = qk_packed_h2f(qk_rd16(block));
            float dmin = qk_packed_h2f(qk_rd16(block + 2));
            unsigned high = block[16 + lane];
            const float *v = x + b * 256 + lane;
            for (int pair = 0; pair < 4; pair++) {
                unsigned low = block[48 + pair * 32 + lane];
                for (int h = 0; h < 2; h++) {
                    int group = pair * 2 + h;
                    float s, m;
                    qk_scale_min(block + 4, group, &s, &m);
                    unsigned q = ((low >> (h * 4)) & 15u) |
                                 (((high >> group) & 1u) << 4);
                    sum += ((d * s) * (float)q - dmin * m) * v[group * 32];
                }
            }
        }
        for (int offset = 16; offset; offset >>= 1)
            sum += __shfl_down_sync(0xffffffffu, sum, offset);
        if (lane == 0)
            y[r] = sum;
    }
#endif
}

#ifdef __cplusplus
}
#endif
