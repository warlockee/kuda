/*
 * ssm_conv.cu - input stage of a gated delta net layer (Qwen3.5 linear
 * attention): a causal depthwise convolution over the last K inputs of each
 * channel, then SiLU.  For channel c and token t of T:
 *   win     = state[c][0..K-2] ++ x[0..T-1][c]
 *   y[t][c] = silu(sum_k win[t + k] * w[c*K + k])
 * and afterwards state[c] = win[T .. T+K-2] (the last K-1 inputs).
 * snap (may be NULL) receives the state after each token t < T-1, laid out
 * snap[(t*C + c)*(K-1) + k], so a multi-token step can roll back to any
 * accepted prefix.  y may alias x.  One thread per channel; K <= 8, T <= 8.
 * Single source: nvcc -arch=sm_87 -cubin (GPU) or cc -x c -DKUDA_SIM (sim).
 */
#ifdef KUDA_SIM
#include "kuda_sim_shim.h"
#endif
#include <math.h>

#ifdef __cplusplus
extern "C" {
#endif

__global__ void ssm_conv_silu(const float *x, float *state, const float *w,
                              float *y, float *snap, int T, int C, int K)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C)
        return;
    int km = K - 1;
    float win[16];
    for (int k = 0; k < km; k++)
        win[k] = state[c * km + k];
    for (int t = 0; t < T; t++)
        win[km + t] = x[t * C + c];
    for (int t = 0; t < T; t++) {
        float s = 0.0f;
        for (int k = 0; k < K; k++)
            s += win[t + k] * w[c * K + k];
        float d = 1.0f + expf(-s);
        y[t * C + c] = d == INFINITY ? s * 0.0f : s / d;
        if (snap && t + 1 < T)
            for (int k = 0; k < km; k++)
                snap[(t * C + c) * km + k] = win[t + 1 + k];
    }
    for (int k = 0; k < km; k++)
        state[c * km + k] = win[T + k];
}

#ifdef __cplusplus
}
#endif
