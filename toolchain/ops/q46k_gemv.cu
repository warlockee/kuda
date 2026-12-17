/*
 * q46k_gemv.cu - packed Q4_K Q/K and Q6_K V against the same x in one launch.
 * Whole blocks are assigned to either existing implementation, preserving its
 * arithmetic and table layout while letting the two quant types overlap.
 * The nvcc aggregation TU includes this file after q4k_gemv.cu/q6k_gemv.cu.
 */
#ifdef KUDA_SIM
#include "kuda_sim_shim.h"
#include "kernels.h"
#endif

#ifdef __cplusplus
extern "C" {
#endif

__global__ void q4q6k_gemv3r(const uint8_t *W0, float *y0, int N0,
                             const uint8_t *W1, float *y1, int N1,
                             const uint8_t *W2, float *y2, int N2,
                             const float *x, int K)
{
#ifdef KUDA_SIM
    q4k_gemv3r(W0, y0, N0, W1, y1, N1, NULL, NULL, 0, x, K);
    q6k_gemvr(W2, x, y2, N2, K);
#else
    if ((blockDim.x & 31) != 0) {
        int tid = blockIdx.x * blockDim.x + threadIdx.x;
        int warp = tid >> 5, lane = tid & 31;
        int nw = (gridDim.x * blockDim.x) >> 5;
        int nb = K / 256;
        if (lane != 0)
            return;
        for (int i = warp; i < N0; i += nw)
            y0[i] = q4kr_row_dot(W0, x, i, nb);
        for (int i = warp; i < N1; i += nw)
            y1[i] = q4kr_row_dot(W1, x, i, nb);
        for (int i = warp; i < N2; i += nw)
            y2[i] = q6kr_row_dot(W2, x, i, nb);
        return;
    }
    int wpb = blockDim.x >> 5;
    int g4 = (N0 + 15) / 16 + (N1 + 15) / 16;
    int b4 = (g4 + wpb - 1) / wpb;
    if (blockIdx.x < b4) {
        t4_run<16, 1>(W0, y0, N0, W1, y1, N1, NULL, NULL, 0, x, K, 1, NULL, 0);
    } else {
        t6_run_at<8>(W2, y2, N2, NULL, NULL, 0, NULL, NULL, 0,
                  x, K, 1, b4 * wpb);
    }
#endif
}

/* Q4 Q/K are rotated after their complete dot products.  cs points at the
 * current position and contains interleaved (cos,sin) pairs for one head. */
__global__ void q4q6k_gemv3r_rope(const uint8_t *W0, float *y0, int N0,
                                  const uint8_t *W1, float *y1, int N1,
                                  const uint8_t *W2, float *y2, int N2,
                                  const float *x, int K,
                                  const float *cs, int hd)
{
#ifdef KUDA_SIM
    int nb = K / 256;
    for (int i = 0; i < N0; i++)
        y0[i] = q4kr_row_dot_sim(W0, x, i, nb);
    for (int i = 0; i < N1; i++)
        y1[i] = q4kr_row_dot_sim(W1, x, i, nb);
    if (cs) {
        for (int m = 0; m < 2; m++) {
            float *y = m ? y1 : y0;
            int N = m ? N1 : N0;
            for (int i = 0; i < N; i += 2) {
                float a = y[i], b = y[i + 1];
                int j = i % hd;
                float c = cs[j], s = cs[j + 1];
                y[i] = a * c - b * s;
                y[i + 1] = a * s + b * c;
            }
        }
    }
    for (int i = 0; i < N2; i++)
        y2[i] = q6kr_row_dot_sim(W2, x, i, nb);
#else
    if ((blockDim.x & 31) != 0) {
        int tid = blockIdx.x * blockDim.x + threadIdx.x;
        int warp = tid >> 5, lane = tid & 31;
        int nw = (gridDim.x * blockDim.x) >> 5;
        int nb = K / 256;
        if (lane != 0)
            return;
        for (int i = warp; i < N0; i += nw)
            y0[i] = q4kr_row_dot(W0, x, i, nb);
        for (int i = warp; i < N1; i += nw)
            y1[i] = q4kr_row_dot(W1, x, i, nb);
        for (int i = warp; i < N2; i += nw)
            y2[i] = q6kr_row_dot(W2, x, i, nb);
        q4k_rope_rows(y0, N0, cs, hd);
        q4k_rope_rows(y1, N1, cs, hd);
        return;
    }
    int wpb = blockDim.x >> 5;
    int g4 = (N0 + 15) / 16 + (N1 + 15) / 16;
    int b4 = (g4 + wpb - 1) / wpb;
    if (blockIdx.x < b4) {
        t4_run<16, 1>(W0, y0, N0, W1, y1, N1, NULL, NULL, 0, x, K, 1, cs, hd);
    } else {
        t6_run_at<8>(W2, y2, N2, NULL, NULL, 0, NULL, NULL, 0,
                  x, K, 1, b4 * wpb);
    }
#endif
}

#ifdef __cplusplus
}
#endif
