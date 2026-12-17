/*
 * attention_decode.cu - single-query multi-head attention over a KV cache.
 * q/out: [heads, hd]; K/V cache: [maxpos, heads, hd] (position-major), plen
 * valid positions.  scores = (K . q) * scale, softmax over positions,
 * out = sum_p softmax[p] * V[p].
 *
 * GPU: gridDim.x == heads with blockDim 128 selects a block-per-head
 * parallel path (positions spread across threads, smem scores, block
 * max/sum reductions, output accumulated over hd lanes); requires
 * plen <= 1024, hd <= 64, 128 % hd == 0.  Any other config runs the legacy
 * one-thread-per-head path (three recomputed passes, no scratch).
 * Single source: nvcc -arch=sm_87 -cubin or cc -x c -DKUDA_SIM (sim twin).
 */
#ifdef KUDA_SIM
#include "kuda_sim_shim.h"
#endif
#include <math.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifdef KUDA_SIM
__global__ void attention_decode(const float *q, const float *K, const float *V,
                                 float *out, int heads, int hd, int plen,
                                 int maxpos, float scale)
{
    int h = blockIdx.x * blockDim.x + threadIdx.x;
    if (h >= heads)
        return;
    (void)maxpos;
    const float *qh = q + h * hd;

    float m = -3.402823466e38f;
    for (int p = 0; p < plen; p++) {
        const float *kp = K + ((size_t)p * heads + h) * hd;
        float s = 0.0f;
        for (int d = 0; d < hd; d++)
            s += kp[d] * qh[d];
        s *= scale;
        if (s > m)
            m = s;
    }

    float sum = 0.0f;
    for (int p = 0; p < plen; p++) {
        const float *kp = K + ((size_t)p * heads + h) * hd;
        float s = 0.0f;
        for (int d = 0; d < hd; d++)
            s += kp[d] * qh[d];
        sum += expf(s * scale - m);
    }

    float *oh = out + h * hd;
    for (int d = 0; d < hd; d++)
        oh[d] = 0.0f;
    for (int p = 0; p < plen; p++) {
        const float *kp = K + ((size_t)p * heads + h) * hd;
        float s = 0.0f;
        for (int d = 0; d < hd; d++)
            s += kp[d] * qh[d];
        float w = expf(s * scale - m) / sum;
        const float *vp = V + ((size_t)p * heads + h) * hd;
        for (int d = 0; d < hd; d++)
            oh[d] += w * vp[d];
    }
}
#else
__device__ __forceinline__ float att_block_reduce(float v, float *red, int is_max)
{
    __syncthreads();
    for (int o = 16; o; o >>= 1) {
        float w = __shfl_down_sync(0xffffffffu, v, o);
        v = is_max ? fmaxf(v, w) : v + w;
    }
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0)
        red[wid] = v;
    __syncthreads();
    int nw = (blockDim.x + 31) >> 5;
    if (wid == 0) {
        v = (lane < nw) ? red[lane] : (is_max ? -INFINITY : 0.0f);
        for (int o = 16; o; o >>= 1) {
            float w = __shfl_down_sync(0xffffffffu, v, o);
            v = is_max ? fmaxf(v, w) : v + w;
        }
        if (lane == 0)
            red[0] = v;
    }
    __syncthreads();
    return red[0];
}

__global__ void attention_decode(const float *q, const float *K, const float *V,
                                 float *out, int heads, int hd, int plen,
                                 int maxpos, float scale)
{
    if (gridDim.x == heads && (blockDim.x == 128 || blockDim.x == 256) &&
        blockDim.y == 1 && plen <= 1024 && hd <= 64 && (blockDim.x % hd) == 0) {
        __shared__ float sc[1024];
        __shared__ float qh[64];
        __shared__ float partial[32 * 64];
        __shared__ float red[32];
        int h = blockIdx.x;
        int tid = threadIdx.x;
        (void)maxpos;
        for (int d = tid; d < hd; d += blockDim.x)
            qh[d] = q[h * hd + d];
        __syncthreads();
        /* scores: one thread per position strided */
        int vec = (hd & 3) == 0 && (((uintptr_t)K | (uintptr_t)q) & 15) == 0;
        for (int p = tid; p < plen; p += blockDim.x) {
            const float *kp = K + ((size_t)p * heads + h) * hd;
            float s = 0.0f;
            if (vec) {
                const float4 *kp4 = (const float4 *)kp;
                const float4 *qh4 = (const float4 *)qh;
                for (int d = 0; d < hd >> 2; d++) {
                    float4 a = kp4[d], b = qh4[d];
                    s += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
                }
            } else {
                for (int d = 0; d < hd; d++)
                    s += kp[d] * qh[d];
            }
            sc[p] = s * scale;
        }
        __syncthreads();
        float m = -INFINITY;
        for (int p = tid; p < plen; p += blockDim.x)
            m = fmaxf(m, sc[p]);
        m = att_block_reduce(m, red, 1);
        float sum = 0.0f;
        for (int p = tid; p < plen; p += blockDim.x) {
            float e = expf(sc[p] - m);
            sc[p] = e;
            sum += e;
        }
        sum = att_block_reduce(sum, red, 0);
        float inv = 1.0f / sum;
        for (int p = tid; p < plen; p += blockDim.x)
            sc[p] *= inv;
        __syncthreads();
        /* output: groups of hd lanes, each group sums a position subset */
        int groups = blockDim.x / hd;
        int g = tid / hd, d = tid % hd;
        float acc = 0.0f;
        for (int p = g; p < plen; p += groups)
            acc += sc[p] * V[((size_t)p * heads + h) * hd + d];
        partial[g * hd + d] = acc;
        __syncthreads();
        if (tid < hd) {
            float o = 0.0f;
            for (int gg = 0; gg < groups; gg++)
                o += partial[gg * hd + tid];
            out[h * hd + tid] = o;
        }
        return;
    }
    int h = blockIdx.x * blockDim.x + threadIdx.x;
    if (h >= heads)
        return;
    (void)maxpos;
    const float *qh = q + h * hd;
    float m = -3.402823466e38f;
    for (int p = 0; p < plen; p++) {
        const float *kp = K + ((size_t)p * heads + h) * hd;
        float s = 0.0f;
        for (int d = 0; d < hd; d++)
            s += kp[d] * qh[d];
        s *= scale;
        if (s > m)
            m = s;
    }
    float sum = 0.0f;
    for (int p = 0; p < plen; p++) {
        const float *kp = K + ((size_t)p * heads + h) * hd;
        float s = 0.0f;
        for (int d = 0; d < hd; d++)
            s += kp[d] * qh[d];
        sum += expf(s * scale - m);
    }
    float *oh = out + h * hd;
    for (int d = 0; d < hd; d++)
        oh[d] = 0.0f;
    for (int p = 0; p < plen; p++) {
        const float *kp = K + ((size_t)p * heads + h) * hd;
        float s = 0.0f;
        for (int d = 0; d < hd; d++)
            s += kp[d] * qh[d];
        float w = expf(s * scale - m) / sum;
        const float *vp = V + ((size_t)p * heads + h) * hd;
        for (int d = 0; d < hd; d++)
            oh[d] += w * vp[d];
    }
}
#endif

#ifdef __cplusplus
}
#endif