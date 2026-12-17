// KUDA-Volta modification: use explicit fused operations for consistent rounding.
/*
 * gated_delta.cu - the gated delta rule of a Qwen3.5 linear attention layer,
 * T tokens in order.  qkv holds the convolved projections of each token,
 * C = (2*Hk + Hv)*S floats per token: q [Hk][S], k [Hk][S], v [Hv][S].
 * Value head h reads key head h % Hk (the GGUF stores V heads tiled).
 * The state of head h is an S x S matrix stored s[(h*S + j)*S + i] = S[i][j]
 * (column j contiguous).  Per token:
 *   q, k     = q / sqrt(|q|^2 + eps), k / sqrt(|k|^2 + eps)
 *   g        = softplus(alpha[t][h] + dt[h]) * a[h]      (a = -exp(A_log))
 *   b        = sigmoid(beta[t][h])
 *   S       *= exp(g)
 *   d[j]     = b * (v[j] - sum_i S[i][j] k[i])
 *   S[i][j] += k[i] d[j]
 *   out[t][h*S + j] = sum_i S[i][j] q[i] / sqrt(S)
 * snap (may be NULL) receives the state after each token t < T-1, laid out
 * snap[t*Hv*S*S + (h*S + j)*S + i], so a multi-token step can roll back.
 * One thread per (h, j), Hv*S threads: column j of the state depends only
 * on that column, q and k, so no thread reads another thread's state.
 * Single source: nvcc -arch=sm_87 -cubin (GPU) or cc -x c -DKUDA_SIM (sim).
 */
#ifdef KUDA_SIM
#include "kuda_sim_shim.h"
#endif
#include <stddef.h>
#include <math.h>

#ifdef __cplusplus
extern "C" {
#endif

static __device__ inline float kv_gdn_inv_sqrt(float x) {
#ifdef KUDA_SIM
    return 1.0f / sqrtf(x);
#else
    return __fdiv_rn(1.0f, __fsqrt_rn(x));
#endif
}

__global__ void gdn_step(const float *qkv, const float *alpha,
                         const float *beta, const float *dt, const float *a,
                         float *state, float *out, float *snap,
                         int T, int Hk, int Hv, int S, float eps)
{
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= Hv * S)
        return;
    int h = id / S, j = id % S, hk = h % Hk;
    int C = (2 * Hk + Hv) * S;
    float *col = state + (size_t)id * S;
    float scale = kv_gdn_inv_sqrt((float)S);
    for (int t = 0; t < T; t++) {
        const float *q = qkv + (size_t)t * C + hk * S;
        const float *k = q + Hk * S;
        float v = qkv[(size_t)t * C + 2 * Hk * S + h * S + j];
        float qq = 0.0f, kk = 0.0f;
        for (int i = 0; i < S; i++) {
            qq = fmaf(q[i], q[i], qq);
            kk = fmaf(k[i], k[i], kk);
        }
        float qn = kv_gdn_inv_sqrt(qq + eps), kn = kv_gdn_inv_sqrt(kk + eps);
        float x = alpha[t * Hv + h] + dt[h];
        float sp = x > 20.0f ? x : logf(1.0f + expf(x));
        float decay = expf(sp * a[h]);
        float den = 1.0f + expf(-beta[t * Hv + h]);
        float b = den == INFINITY ? 0.0f : 1.0f / den;
        float sk = 0.0f;
        for (int i = 0; i < S; i++) {
            float ci = col[i] * decay;
            col[i] = ci;
            sk = fmaf(ci,k[i],sk);
        }
        float kd = fmaf(-sk, kn, v) * b * kn;
        float o = 0.0f;
        for (int i = 0; i < S; i++) {
            float ci = fmaf(k[i], kd, col[i]);
            col[i] = ci;
            o = fmaf(ci,q[i],o);
        }
        out[(size_t)t * Hv * S + id] = o * (qn * scale);
        if (snap && t + 1 < T)
            for (int i = 0; i < S; i++)
                snap[((size_t)t * Hv * S + id) * S + i] = col[i];
    }
}

#ifdef __cplusplus
}
#endif
