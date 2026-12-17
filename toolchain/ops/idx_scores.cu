// KUDA-Volta modification: control GPU rounding of multiply-add, square root and division.
/*
 * idx_scores.cu - QSA lightning-indexer query norm + rope + block scoring
 * ON THE DEVICE (q4o attention.cpp scoring / kernels.metal idx_scores):
 * the projected indexer query q[IH*D] passes index_q_norm per head then
 * partial NeoX rope at the token position (written to qout for readback /
 * verification), and every pooled block is scored
 *   score[p] = sum_h relu(q_h . pooled_p) * w
 * with w pre-scaled 1/sqrt(idx_dim) by the caller.  The context-growing
 * cost of the indexer (n_pool * IH * D MACs per token per layer) runs here;
 * the host reads back only n_pool floats and keeps the small selection
 * (top blocks + tail + recency) unchanged.
 *
 * FP order is the host q4e_idx_attend scoring's EXACTLY (bit-exact scores
 * are the gate): per-head DOUBLE sum of squares in ascending index order,
 * float inv = 1/sqrtf((float)(sum/D) + eps), y = x*inv*w; rope theta
 * accumulates by theta_scale = powf(base, -2/rot) (NOT powf per pair);
 * per block the float dot accumulates in ascending i, relu, *w, and the
 * float acc accumulates in ascending head order.
 *
 * GPU: one block of 32 threads (one warp).  Lane 0 runs the norm + rope
 * sequentially in host order into shared memory (and qout); each lane then
 * scores blocks p = tid, tid+32, ... with the identical per-block serial
 * order.  IH*D <= IDX_SCORES_MAX_Q (the caller falls back to host scoring
 * outside that range).
 * Sim: a single-thread sequential twin that is literally the host algorithm
 * (the route_topk precedent), bit-exact by construction.
 * Single source: nvcc -arch=sm_87 -cubin (GPU) or cc -x c -DKUDA_SIM (sim).
 */
#ifdef KUDA_SIM
#include "kuda_sim_shim.h"
#endif
#include <stddef.h>
#include <stdint.h>
#include <math.h>

#ifdef __cplusplus
extern "C" {
#endif

#define IDX_SCORES_MAX_Q 2048   /* IH*D ceiling; caller falls back to host */

#ifdef KUDA_SIM
__global__ void idx_scores(const float *q, const float *qn, float *qout,
                           const float *pooled, float *scores,
                           int D, int IH, int rot, int pos, int n_pool,
                           float base, float eps, float w)
{
    if (blockIdx.x != 0 || threadIdx.x != 0)
        return;
    if (D < 1 || IH < 1 || D * IH > IDX_SCORES_MAX_Q)
        return;
    float qb[IDX_SCORES_MAX_Q];
    /* per-head index_q_norm: double sum of squares, float inv, x*inv*w */
    for (int h = 0; h < IH; h++) {
        const float *x = q + (size_t)h * D;
        float *y = qb + (size_t)h * D;
        double sum = 0.0;
        for (int i = 0; i < D; i++)
            sum += (double)x[i] * x[i];
        float inv = 1.0f / sqrtf((float)(sum / D) + eps);
        for (int i = 0; i < D; i++)
            y[i] = x[i] * inv * qn[i];
    }
    /* partial NeoX rope at the token position: theta accumulates */
    int half = rot / 2;
    float theta_scale = powf(base, -2.0f / (float)rot);
    float theta = 1.0f;
    for (int j = 0; j < half; j++) {
        float c = cosf(theta * (float)pos), s = sinf(theta * (float)pos);
        for (int h = 0; h < IH; h++) {
            float *v = qb + (size_t)h * D;
            float x0 = v[j], x1 = v[j + half];
            v[j] = x0 * c - x1 * s;
            v[j + half] = x0 * s + x1 * c;
        }
        theta *= theta_scale;
    }
    for (int i = 0; i < IH * D; i++)
        qout[i] = qb[i];
    /* score[p] = sum_h relu(q_h . pooled_p) * w (host FP order) */
    for (int p = 0; p < n_pool; p++) {
        const float *kp = pooled + (size_t)p * D;
        float acc = 0.0f;
        for (int h = 0; h < IH; h++) {
            const float *qh = qb + (size_t)h * D;
            float dot = 0.0f;
            for (int i = 0; i < D; i++)
                dot += kp[i] * qh[i];
            acc += (dot > 0.0f ? dot : 0.0f) * w;
        }
        scores[p] = acc;
    }
}
#else
__global__ void idx_scores(const float *q, const float *qn, float *qout,
                           const float *pooled, float *scores,
                           int D, int IH, int rot, int pos, int n_pool,
                           float base, float eps, float w)
{
    if (D < 1 || IH < 1 || D * IH > IDX_SCORES_MAX_Q)
        return;
    __shared__ float qb[IDX_SCORES_MAX_Q];
    int tid = threadIdx.x;
    /* lane 0: norm + rope sequentially in host FP order */
    if (tid == 0) {
        for (int h = 0; h < IH; h++) {
            const float *x = q + (size_t)h * D;
            float *y = qb + (size_t)h * D;
            double sum = 0.0;
            for (int i = 0; i < D; i++)
                sum += (double)x[i] * x[i];
            float inv = __fdiv_rn(1.0f, __fsqrt_rn((float)(sum / D) + eps));
            for (int i = 0; i < D; i++)
                y[i] = x[i] * inv * qn[i];
        }
        int half = rot / 2;
        float theta_scale = powf(base, -2.0f / (float)rot);
        float theta = 1.0f;
        for (int j = 0; j < half; j++) {
            float c = cosf(theta * (float)pos), s = sinf(theta * (float)pos);
            for (int h = 0; h < IH; h++) {
                float *v = qb + (size_t)h * D;
                float x0 = v[j], x1 = v[j + half];
                v[j] = fmaf(x0, c, -(x1 * s));
                v[j + half] = fmaf(x0, s, x1 * c);
            }
            theta *= theta_scale;
        }
        for (int i = 0; i < IH * D; i++)
            qout[i] = qb[i];
    }
    __syncwarp();
    /* one block per lane round; the per-block dot/acc stay serial in host
     * order (ascending i, ascending h), so every score is bit-exact */
    for (int p = tid; p < n_pool; p += 32) {
        const float *kp = pooled + (size_t)p * D;
        float acc = 0.0f;
        for (int h = 0; h < IH; h++) {
            const float *qh = qb + (size_t)h * D;
            float dot = 0.0f;
            for (int i = 0; i < D; i++)
                dot = fmaf(kp[i],qh[i],dot);
            acc = fmaf(dot > 0.0f ? dot : 0.0f, w, acc);
        }
        scores[p] = acc;
    }
}
#endif

#ifdef __cplusplus
}
#endif
