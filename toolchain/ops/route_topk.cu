/*
 * route_topk.cu - MoE router selection ON THE DEVICE (q4o moe.cpp route_topk
 * / kernels.metal route_topk): softmax over the expert logits -> top-k ->
 * weight renormalization, emitting only the k selected expert ids and their
 * k normalized weights.  A decode step then reads back 2*k*4 bytes instead of
 * n_expert logits (the per-layer router readback was the biggest decode cost).
 *
 * FP order is the host q4e_route_topk's EXACTLY (bit-exact selection is the
 * gate): float probs = expf(logit - max), their sum accumulated in DOUBLE in
 * ascending index order, float inv = 1/(float)sum, probs *= inv; top-k by k
 * repeated max passes with strict '>' so the LOWEST index wins ties; renorm
 * by a float wsum summed in selection order, clamped to the llama.cpp
 * weight-sum floor 6.103515625e-5 (smallest positive F16), then divided.
 *
 * GPU: one block of 32 threads (one warp).  expf runs per element exactly as
 * the host; the double sum runs in ascending index order on lane 0 so the FP
 * order matches; each top-k round is a warp argmax whose tie resolves to the
 * lowest index (== the host's strict-> scan).  Shared planes cap n_expert at
 * 256 and k at 16 (the q4o metal ceiling); outside that range the caller
 * falls back to host selection.  The floor is unreachable for n_expert<=256
 * (top-k sum >= k/n_expert) but is kept for exact algorithm parity.
 *
 * Sim: a single-thread sequential twin that is literally the host algorithm,
 * so it is bit-exact to q4e_route_topk by construction.
 * Single source: nvcc -arch=sm_87 -cubin (GPU) or cc -x c -DKUDA_SIM (sim).
 */
#ifdef KUDA_SIM
#include "kuda_sim_shim.h"
#endif
#include <stdint.h>
#include <math.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ROUTE_MAX_EXPERT 256
#define ROUTE_MAX_K      16
#define ROUTE_WSUM_FLOOR 6.103515625e-5f

#ifdef KUDA_SIM
__global__ void route_topk(const float *logits, int n_expert, int k,
                           int *ids, float *weights)
{
    if (blockIdx.x != 0 || threadIdx.x != 0)
        return;
    if (n_expert < 1 || n_expert > ROUTE_MAX_EXPERT ||
        k < 1 || k > ROUTE_MAX_K || k > n_expert)
        return;
    float probs[ROUTE_MAX_EXPERT];
    unsigned char taken[ROUTE_MAX_EXPERT];
    float max = logits[0];
    for (int i = 1; i < n_expert; i++)
        if (logits[i] > max)
            max = logits[i];
    double sum = 0.0;
    for (int i = 0; i < n_expert; i++) {
        probs[i] = expf(logits[i] - max);
        sum += probs[i];
    }
    float inv = 1.0f / (float)sum;
    for (int i = 0; i < n_expert; i++)
        probs[i] *= inv;
    for (int i = 0; i < n_expert; i++)
        taken[i] = 0;
    int sids[ROUTE_MAX_K];
    float sw[ROUTE_MAX_K];
    for (int j = 0; j < k; j++) {
        int best = n_expert;
        for (int i = 0; i < n_expert; i++) {
            if (taken[i])
                continue;
            if (best == n_expert || probs[i] > probs[best])
                best = i;
        }
        taken[best] = 1;
        sids[j] = best;
        sw[j] = probs[best];
    }
    float wsum = 0.0f;
    for (int j = 0; j < k; j++)
        wsum += sw[j];
    if (wsum < ROUTE_WSUM_FLOOR)
        wsum = ROUTE_WSUM_FLOOR;
    for (int j = 0; j < k; j++) {
        ids[j] = sids[j];
        weights[j] = sw[j] / wsum;
    }
}
#else
__global__ void route_topk(const float *logits, int n_expert, int k,
                           int *ids, float *weights)
{
    if (n_expert < 1 || n_expert > ROUTE_MAX_EXPERT ||
        k < 1 || k > ROUTE_MAX_K || k > n_expert)
        return;
    __shared__ float sp[ROUTE_MAX_EXPERT];
    __shared__ unsigned char taken[ROUTE_MAX_EXPERT];
    __shared__ int sids[ROUTE_MAX_K];
    __shared__ float sw[ROUTE_MAX_K];
    int tid = threadIdx.x;
    /* max: exact and order-free (fmaxf ignores NaN like the host strict >) */
    float m = -INFINITY;
    for (int i = tid; i < n_expert; i += 32)
        m = fmaxf(m, logits[i]);
    for (int o = 16; o; o >>= 1)
        m = fmaxf(m, __shfl_down_sync(0xffffffffu, m, o));
    m = __shfl_sync(0xffffffffu, m, 0);
    /* per-element expf identical to the host; clear the taken flags */
    for (int i = tid; i < n_expert; i += 32) {
        sp[i] = expf(logits[i] - m);
        taken[i] = 0;
    }
    __syncwarp();
    /* DOUBLE sum in ASCENDING index order on lane 0 (host FP order), then
     * the float inv broadcast to the warp */
    float inv = 0.0f;
    if (tid == 0) {
        double sum = 0.0;
        for (int i = 0; i < n_expert; i++)
            sum += sp[i];
        inv = 1.0f / (float)sum;
    }
    inv = __shfl_sync(0xffffffffu, inv, 0);
    for (int i = tid; i < n_expert; i += 32)
        sp[i] *= inv;
    __syncwarp();
    /* k rounds of warp argmax; tie -> lowest index == the host strict-> scan */
    for (int j = 0; j < k; j++) {
        int bi = -1;
        for (int i = tid; i < n_expert; i += 32) {
            if (taken[i])
                continue;
            if (bi < 0 || sp[i] > sp[bi])
                bi = i;
        }
        float bv = bi < 0 ? -INFINITY : sp[bi];
        for (int o = 16; o; o >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, bv, o);
            int oi = __shfl_down_sync(0xffffffffu, bi, o);
            if (ov > bv ||
                (ov == bv && oi >= 0 && (bi < 0 || oi < bi))) {
                bv = ov;
                bi = oi;
            }
        }
        if (tid == 0) {
            taken[bi] = 1;
            sids[j] = bi;
            sw[j] = sp[bi];
        }
        __syncwarp();
    }
    /* renorm: float wsum in selection order, the floor, then divide */
    if (tid == 0) {
        float wsum = 0.0f;
        for (int j = 0; j < k; j++)
            wsum += sw[j];
        if (wsum < ROUTE_WSUM_FLOOR)
            wsum = ROUTE_WSUM_FLOOR;
        for (int j = 0; j < k; j++) {
            ids[j] = sids[j];
            weights[j] = sw[j] / wsum;
        }
    }
}
#endif

#ifdef __cplusplus
}
#endif