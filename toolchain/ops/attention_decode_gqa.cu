// KUDA-Volta modification: use explicit fused operations for consistent rounding.
/*
 * attention_decode_gqa.cu - single-query grouped-query attention over a KV
 * cache.  Like attention_decode.cu but q/out have `heads` heads while the
 * K/V cache has `kv_heads` (heads must be a multiple of kv_heads); query
 * head h attends with kv head h * kv_heads / heads.
 *
 * Launch gridDim.x == heads with blockDim.x in {128, 256} for the
 * block-per-head path (GPU: warp per position for the scores with float4
 * lanes over hd, smem softmax with block reductions, output accumulated by
 * groups of hd lanes; requires plen <= 2048, hd <= 128, blockDim % hd == 0).
 * Any other config runs the legacy one-thread-per-head path (three
 * recomputed passes, no scratch).  The sim twin accepts both configs and
 * computes each head scalar-wise on thread 0 of its block.
 *
 * attention_decode_gqa_sc adds Gemma-2 style attention logit softcapping:
 * score = cap * tanh(score / cap) after scaling (cap <= 0 disables, which
 * is exactly the plain attention_decode_gqa path).
 * Single source: nvcc -arch=sm_87 -cubin (GPU) or cc -x c -DKUDA_SIM (sim).
 */
#ifdef KUDA_SIM
#include "kuda_sim_shim.h"
typedef struct { float x, y, z, w; } float4;
static float4 make_float4(float a, float b, float c, float d)
{
    float4 r = { a, b, c, d };
    return r;
}
#endif
#include <math.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GQA_MAX_PLEN 2048
#define GQA_MAX_HD 128

__device__ static inline int gqa_block_per_head(int heads, int hd, int plen)
{
    return gridDim.x == (unsigned)heads &&
           (blockDim.x == 128 || blockDim.x == 256) && blockDim.y == 1 &&
           plen <= GQA_MAX_PLEN && hd <= GQA_MAX_HD && (blockDim.x % hd) == 0;
}

__device__ static inline float gqa_cap(float s, float cap)
{
    return cap > 0.0f ? cap * tanhf(s / cap) : s;
}

__device__ static void gqa_head_scalar(const float *q, const float *K,
                                       const float *V, float *out, int h,
                                       int heads, int kv_heads, int hd,
                                       int plen, float scale, float cap)
{
    int kvh = h * kv_heads / heads;
    const float *qh = q + h * hd;

    float m = -3.402823466e38f;
    for (int p = 0; p < plen; p++) {
        const float *kp = K + ((size_t)p * kv_heads + kvh) * hd;
        float s = 0.0f;
        for (int d = 0; d < hd; d++)
            s += kp[d] * qh[d];
        s = gqa_cap(s * scale, cap);
        if (s > m)
            m = s;
    }

    float sum = 0.0f;
    for (int p = 0; p < plen; p++) {
        const float *kp = K + ((size_t)p * kv_heads + kvh) * hd;
        float s = 0.0f;
        for (int d = 0; d < hd; d++)
            s += kp[d] * qh[d];
        sum += expf(gqa_cap(s * scale, cap) - m);
    }

    float *oh = out + h * hd;
    for (int d = 0; d < hd; d++)
        oh[d] = 0.0f;
    for (int p = 0; p < plen; p++) {
        const float *kp = K + ((size_t)p * kv_heads + kvh) * hd;
        float s = 0.0f;
        for (int d = 0; d < hd; d++)
            s += kp[d] * qh[d];
        float w = expf(gqa_cap(s * scale, cap) - m) / sum;
        const float *vp = V + ((size_t)p * kv_heads + kvh) * hd;
        for (int d = 0; d < hd; d++)
            oh[d] += w * vp[d];
    }
}

#ifdef KUDA_SIM
__device__ static void gqa_body(const float *q, const float *K,
                                const float *V, float *out, int heads,
                                int kv_heads, int hd, int plen,
                                float scale, float cap)
{
    int h;
    if (gqa_block_per_head(heads, hd, plen)) {
        if (threadIdx.x != 0)
            return;
        h = blockIdx.x;
    } else {
        h = blockIdx.x * blockDim.x + threadIdx.x;
        if (h >= heads)
            return;
    }
    gqa_head_scalar(q, K, V, out, h, heads, kv_heads, hd, plen, scale, cap);
}
__device__ static void gqa_rows_body(const float *q, const float *K,
                                     const float *V, float *out, int heads,
                                     int kv_heads, int hd, int plen,
                                     float scale, float cap)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    /* the engine launches T*heads*64 threads in blocks of 64, so the grid is
     * T*heads blocks and one row per block */
    int rows = gridDim.x / heads;
    if (rows < 1)
        rows = 1;
    if (idx >= rows * heads)
        return;
    int row = idx / heads, h = idx % heads;
    gqa_head_scalar(q + (size_t)row * heads * hd, K, V,
                    out + (size_t)row * heads * hd, h, heads, kv_heads, hd,
                    plen + row, scale, cap);
}
#else
__device__ __forceinline__ float gqa_warp_reduce(float v, int is_max)
{
    for (int o = 16; o; o >>= 1) {
        float w = __shfl_down_sync(0xffffffffu, v, o);
        v = is_max ? fmaxf(v, w) : v + w;
    }
    return v;
}

__device__ __forceinline__ float gqa_block_reduce(float v, float *red, int is_max)
{
    __syncthreads();
    v = gqa_warp_reduce(v, is_max);
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0)
        red[wid] = v;
    __syncthreads();
    int nw = (blockDim.x + 31) >> 5;
    if (wid == 0) {
        v = (lane < nw) ? red[lane] : (is_max ? -INFINITY : 0.0f);
        v = gqa_warp_reduce(v, is_max);
        if (lane == 0)
            red[0] = v;
    }
    __syncthreads();
    return red[0];
}

__device__ static void gqa_body(const float *q, const float *K,
                                const float *V, float *out, int heads,
                                int kv_heads, int hd, int plen,
                                float scale, float cap)
{
#if defined(KUDACC_PORTABLE) && !defined(KUDACC_RV)
    /* V3D / portable: no shared memory on the CSD CL route, so one thread
     * per query head runs the three-pass scalar softmax.  Grid-stride over
     * heads: any 1D launch covers every head and the launcher may collapse
     * the dispatch grid. */
    int stride = gridDim.x * blockDim.x;
    for (int h = blockIdx.x * blockDim.x + threadIdx.x; h < heads;
         h += stride)
        gqa_head_scalar(q, K, V, out, h, heads, kv_heads, hd, plen,
                        scale, cap);
#else
    if (gqa_block_per_head(heads, hd, plen)) {
        __shared__ float sc[GQA_MAX_PLEN];
        __shared__ __align__(16) float qh[GQA_MAX_HD];
        __shared__ float partial[256];
        __shared__ float red[32];
        int h = blockIdx.x;
        int kvh = h * kv_heads / heads;
        int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
        int nwarp = blockDim.x >> 5;
        for (int d = tid; d < hd; d += blockDim.x)
            qh[d] = q[h * hd + d];
        __syncthreads();
        /* scores: warp per position, lanes stride over hd */
        int vec = (hd & 3) == 0 && ((uintptr_t)K & 15) == 0;
        for (int p = wid; p < plen; p += nwarp) {
            const float *kp = K + ((size_t)p * kv_heads + kvh) * hd;
            float s = 0.0f;
            if (vec) {
                const float4 *kp4 = (const float4 *)kp;
                const float4 *qh4 = (const float4 *)qh;
                for (int d = lane; d < hd >> 2; d += 32) {
                    float4 a = kp4[d], b = qh4[d];
                    s += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
                }
            } else {
                for (int d = lane; d < hd; d += 32)
                    s += kp[d] * qh[d];
            }
            s = gqa_warp_reduce(s, 0);
            if (lane == 0)
                sc[p] = gqa_cap(s * scale, cap);
        }
        __syncthreads();
        float m = -INFINITY;
        for (int p = tid; p < plen; p += blockDim.x)
            m = fmaxf(m, sc[p]);
        m = gqa_block_reduce(m, red, 1);
        float sum = 0.0f;
        for (int p = tid; p < plen; p += blockDim.x) {
            float e = expf(sc[p] - m);
            sc[p] = e;
            sum += e;
        }
        sum = gqa_block_reduce(sum, red, 0);
        float inv = 1.0f / sum;
        __syncthreads();
        /* output: groups of hd lanes, each group sums a position subset */
        int groups = blockDim.x / hd;
        int g = tid / hd, d = tid % hd;
        float acc = 0.0f;
        for (int p = g; p < plen; p += groups)
            acc += sc[p] * V[((size_t)p * kv_heads + kvh) * hd + d];
        partial[tid] = acc * inv;
        __syncthreads();
        if (tid < hd) {
            float o = 0.0f;
            for (int gg = 0; gg < groups; gg++)
                o += partial[gg * hd + tid];
            out[h * hd + tid] = o;
        }
        return;
    }
    if (gridDim.x == (unsigned)heads && plen <= GQA_MAX_PLEN) {
        /* large-hd path (gemma4 hd 256/512): block per head, lanes split
         * POSITIONS (each lane dots the full hd serially), then lanes split
         * hd for the output accumulation.  No hd upper bound. */
        __shared__ float sc[GQA_MAX_PLEN];
        __shared__ float red[32];
        int h = blockIdx.x;
        int kvh = h * kv_heads / heads;
        const float *qh = q + (size_t)h * hd;
        int tid = threadIdx.x;
        float lmax = -INFINITY;
        for (int p = tid; p < plen; p += blockDim.x) {
            const float *kp = K + ((size_t)p * kv_heads + kvh) * hd;
            float s = 0.0f;
#ifdef KUDACC_PORTABLE
            for (int d = 0; d < hd; d++)
                s += kp[d] * qh[d];
#else
            int d = 0;
            for (; d + 8 <= hd; d += 8)
                s += (((kp[d] * qh[d] + kp[d + 1] * qh[d + 1]) +
                       (kp[d + 2] * qh[d + 2] + kp[d + 3] * qh[d + 3])) +
                      ((kp[d + 4] * qh[d + 4] + kp[d + 5] * qh[d + 5]) +
                       (kp[d + 6] * qh[d + 6] + kp[d + 7] * qh[d + 7])));
            for (; d < hd; d++)
                s += kp[d] * qh[d];
#endif
            s = gqa_cap(s * scale, cap);
            sc[p] = s;
            lmax = fmaxf(lmax, s);
        }
        float m = gqa_block_reduce(lmax, red, 1);
        float lsum = 0.0f;
        for (int p = tid; p < plen; p += blockDim.x) {
            float e = expf(sc[p] - m);
            sc[p] = e;
            lsum += e;
        }
        float sum = gqa_block_reduce(lsum, red, 0);
        float inv = 1.0f / sum;
        __syncthreads();
#ifdef KUDACC_PORTABLE
        float *oh = out + (size_t)h * hd;
        for (int d = tid; d < hd; d += blockDim.x)
            oh[d] = 0.0f;
        for (int p = 0; p < plen; p++) {
            float w = sc[p] * inv;
            const float *vp = V + ((size_t)p * kv_heads + kvh) * hd;
            for (int d = tid; d < hd; d += blockDim.x)
                oh[d] += w * vp[d];
        }
#else
        int vs = kv_heads * hd;
        for (int d = tid; d < hd; d += blockDim.x) {
            float acc = 0.0f;
            int vb = kvh * hd + d;
            int p = 0;
            for (; p + 4 <= plen; p += 4) {
                acc += ((sc[p] * V[vb] + sc[p + 1] * V[vb + vs]) +
                        (sc[p + 2] * V[vb + 2 * vs] + sc[p + 3] * V[vb + 3 * vs]));
                vb += 4 * vs;
            }
            for (; p < plen; p++) {
                acc += sc[p] * V[vb];
                vb += vs;
            }
            out[(size_t)h * hd + d] = acc * inv;
        }
#endif
        return;
    }
    int h = blockIdx.x * blockDim.x + threadIdx.x;
    if (h >= heads)
        return;
    gqa_head_scalar(q, K, V, out, h, heads, kv_heads, hd, plen, scale, cap);
#endif /* KUDACC_PORTABLE */
}

/* T rows in one launch: blockIdx.x is (row * heads + head).  Same shape as the
 * large-hd path (lanes split positions, then hd), with a per-row causal
 * length plen + row. */
__device__ static void gqa_rows_body(const float *q, const float *K,
                                     const float *V, float *out, int heads,
                                     int kv_heads, int hd, int plen,
                                     float scale, float cap)
{
    __shared__ float sc[GQA_MAX_PLEN];
    __shared__ float red[32];
    int row = blockIdx.x / heads, h = blockIdx.x % heads;
    int pr = plen + row;
    if (pr > GQA_MAX_PLEN)
        return;
    int kvh = h * kv_heads / heads;
    const float *qh = q + (size_t)row * heads * hd + (size_t)h * hd;
    float *op = out + (size_t)row * heads * hd + (size_t)h * hd;
    int tid = threadIdx.x;
    float lmax = -INFINITY;
    for (int p = tid; p < pr; p += blockDim.x) {
        const float *kp = K + ((size_t)p * kv_heads + kvh) * hd;
        float s = 0.0f;
#ifdef KUDACC_PORTABLE
        for (int d = 0; d < hd; d++)
            s += kp[d] * qh[d];
#else
        int d = 0;
        for (; d + 8 <= hd; d += 8)
            s += (((kp[d] * qh[d] + kp[d + 1] * qh[d + 1]) +
                   (kp[d + 2] * qh[d + 2] + kp[d + 3] * qh[d + 3])) +
                  ((kp[d + 4] * qh[d + 4] + kp[d + 5] * qh[d + 5]) +
                   (kp[d + 6] * qh[d + 6] + kp[d + 7] * qh[d + 7])));
        for (; d < hd; d++)
            s += kp[d] * qh[d];
#endif
        s = gqa_cap(s * scale, cap);
        sc[p] = s;
        lmax = fmaxf(lmax, s);
    }
    float m = gqa_block_reduce(lmax, red, 1);
    float lsum = 0.0f;
    for (int p = tid; p < pr; p += blockDim.x) {
        float e = expf(sc[p] - m);
        sc[p] = e;
        lsum += e;
    }
    float sum = gqa_block_reduce(lsum, red, 0);
    float inv = 1.0f / sum;
    __syncthreads();
#ifdef KUDACC_PORTABLE
    for (int d = tid; d < hd; d += blockDim.x)
        op[d] = 0.0f;
    for (int p = 0; p < pr; p++) {
        float w = sc[p] * inv;
        const float *vp = V + ((size_t)p * kv_heads + kvh) * hd;
        for (int d = tid; d < hd; d += blockDim.x)
            op[d] += w * vp[d];
    }
#else
    int vs = kv_heads * hd;
    for (int d = tid; d < hd; d += blockDim.x) {
        float acc = 0.0f;
        int vb = kvh * hd + d;
        int p = 0;
        for (; p + 4 <= pr; p += 4) {
            acc += ((sc[p] * V[vb] + sc[p + 1] * V[vb + vs]) +
                    (sc[p + 2] * V[vb + 2 * vs] + sc[p + 3] * V[vb + 3 * vs]));
            vb += 4 * vs;
        }
        for (; p < pr; p++) {
            acc += sc[p] * V[vb];
            vb += vs;
        }
        op[d] = acc * inv;
    }
#endif
}
#endif

// v3d_grid_stride
__global__ void attention_decode_gqa(const float *q, const float *K,
                                     const float *V, float *out, int heads,
                                     int kv_heads, int hd, int plen,
                                     int maxpos, float scale)
{
    (void)maxpos;
    gqa_body(q, K, V, out, heads, kv_heads, hd, plen, scale, 0.0f);
}

/* T rows, one launch: gridDim.x == T * heads.  plen is the causal length of
 * row 0; row r attends to plen + r positions. */
__global__ void attention_decode_gqa_rows(const float *q, const float *K,
                                          const float *V, float *out, int heads,
                                          int kv_heads, int hd, int plen,
                                          int maxpos, float scale)
{
    (void)maxpos;
    gqa_rows_body(q, K, V, out, heads, kv_heads, hd, plen, scale, 0.0f);
}

/* Block-per-head online softmax: warps split the positions, one pass over
 * K/V, partial (m, l, acc) merged through shared memory.  4.6 KB of smem
 * (the three-pass path above needs 9 KB, and the carve-out squeezes L1).
 * Launch gridDim.x == heads, blockDim.x a multiple of 32; hd <= 128, %4 == 0. */
#ifndef KUDA_SIM
__device__ __forceinline__ float gqa2_wsum(float v)
{
    for (int o = 16; o; o >>= 1)
        v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ static void gqa2_body(const float *q, const float *K,
                                 const float *V, float *out, int heads,
                                 int kv_heads, int hd, int plen,
                                 float scale, float cap)
{
    __shared__ __align__(16) float qh[GQA_MAX_HD];
    __shared__ float pm[8], pl[8];
    __shared__ float pa[8][GQA_MAX_HD];
    int h = blockIdx.x;
    if (h >= heads)
        return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int nwarp = blockDim.x >> 5;
    int kvh = h * kv_heads / heads;
    if (hd > 128 || (hd & 3) != 0) {
        if (tid == 0)
            gqa_head_scalar(q, K, V, out, h, heads, kv_heads, hd, plen,
                            scale, cap);
        return;
    }
    int nd = hd >> 2;
    for (int d = tid; d < hd; d += blockDim.x)
        qh[d] = q[h * hd + d];
    __syncthreads();
    const float4 *qh4 = (const float4 *)qh;
    float4 q0 = qh4[lane < nd ? lane : 0];
    float m = -INFINITY, l = 0.0f;
    float a0x = 0, a0y = 0, a0z = 0, a0w = 0;
    for (int p = wid; p < plen; p += nwarp) {
        const float4 *kp = (const float4 *)(K + ((size_t)p * kv_heads + kvh) * hd);
        float4 k0 = lane < nd ? kp[lane] : make_float4(0, 0, 0, 0);
        float s = k0.x * q0.x + k0.y * q0.y + k0.z * q0.z + k0.w * q0.w;
        s = gqa_cap(gqa2_wsum(s) * scale, cap);
        float mn = fmaxf(m, s);
        float r = expf(m - mn), e = expf(s - mn);
        l = l * r + e;
        const float4 *vp = (const float4 *)(V + ((size_t)p * kv_heads + kvh) * hd);
        float4 v0 = lane < nd ? vp[lane] : make_float4(0, 0, 0, 0);
        a0x = a0x * r + e * v0.x; a0y = a0y * r + e * v0.y;
        a0z = a0z * r + e * v0.z; a0w = a0w * r + e * v0.w;
        m = mn;
    }
    if (lane == 0) {
        pm[wid] = m;
        pl[wid] = l;
    }
    if (lane < nd) {
        pa[wid][lane * 4 + 0] = a0x;
        pa[wid][lane * 4 + 1] = a0y;
        pa[wid][lane * 4 + 2] = a0z;
        pa[wid][lane * 4 + 3] = a0w;
    }
    __syncthreads();
    if (tid < hd) {
        float M = pm[0];
        for (int w = 1; w < nwarp; w++)
            M = fmaxf(M, pm[w]);
        float acc = 0.0f, L = 0.0f;
        for (int w = 0; w < nwarp; w++) {
            float r = expf(pm[w] - M);
            acc += r * pa[w][tid];
            L += r * pl[w];
        }
        out[h * hd + tid] = acc / L;
    }
}
#endif

__global__ void attention_decode_gqa2(const float *q, const float *K,
                                      const float *V, float *out, int heads,
                                      int kv_heads, int hd, int plen,
                                      int maxpos, float scale)
{
    (void)maxpos;
#ifdef KUDA_SIM
    /* lane-parallel twin of the GPU block-per-head online-softmax path:
     * same float4 lane mapping, butterfly sum order, position split and
     * partial merge as gqa2_body */
    {
        int h = blockIdx.x;
        if (h >= heads)
            return;
        if (hd > 128 || (hd & 3) != 0 || plen > GQA_MAX_PLEN) {
            if (threadIdx.x == 0)
                gqa_head_scalar(q, K, V, out, h, heads, kv_heads, hd, plen,
                                scale, 0.0f);
            return;
        }
        int kvh = h * kv_heads / heads, nd = hd >> 2;
        int nwarp = blockDim.x >> 5;
        float qh[GQA_MAX_HD];
        for (int d = 0; d < hd; d++)
            qh[d] = q[h * hd + d];
        const float4 *qh4 = (const float4 *)qh;
        float pm[8], pl[8], pa[8][GQA_MAX_HD];
        for (int w = 0; w < nwarp; w++) {
            pm[w] = -INFINITY;
            pl[w] = 0.0f;
            for (int d = 0; d < hd; d++)
                pa[w][d] = 0.0f;
        }
        for (int p = 0; p < plen; p++) {
            int w = p % nwarp;
            const float4 *kp = (const float4 *)(K + ((size_t)p * kv_heads + kvh) * hd);
            const float4 *vp = (const float4 *)(V + ((size_t)p * kv_heads + kvh) * hd);
            float sv[32];
            for (int lane = 0; lane < 32; lane++) {
                float4 q0 = qh4[lane < nd ? lane : 0];
                float4 k0 = lane < nd ? kp[lane] : make_float4(0, 0, 0, 0);
                sv[lane] = k0.x * q0.x + k0.y * q0.y + k0.z * q0.z + k0.w * q0.w;
            }
            for (int o = 16; o; o >>= 1) {
                float tv[32];
                for (int lane = 0; lane < 32; lane++)
                    tv[lane] = sv[lane] + sv[lane ^ o];
                for (int lane = 0; lane < 32; lane++)
                    sv[lane] = tv[lane];
            }
            float s = gqa_cap(sv[0] * scale, 0.0f);
            float mn = fmaxf(pm[w], s);
            float r = expf(pm[w] - mn), e = expf(s - mn);
            pl[w] = pl[w] * r + e;
            for (int lane = 0; lane < nd; lane++) {
                float4 v0 = vp[lane];
                pa[w][lane * 4 + 0] = pa[w][lane * 4 + 0] * r + e * v0.x;
                pa[w][lane * 4 + 1] = pa[w][lane * 4 + 1] * r + e * v0.y;
                pa[w][lane * 4 + 2] = pa[w][lane * 4 + 2] * r + e * v0.z;
                pa[w][lane * 4 + 3] = pa[w][lane * 4 + 3] * r + e * v0.w;
            }
            pm[w] = mn;
        }
        float M = pm[0];
        for (int w = 1; w < nwarp; w++)
            M = fmaxf(M, pm[w]);
        for (int d = 0; d < hd; d++) {
            float acc = 0.0f, L = 0.0f;
            for (int w = 0; w < nwarp; w++) {
                float r = expf(pm[w] - M);
                acc += r * pa[w][d];
                L += r * pl[w];
            }
            out[h * hd + d] = acc / L;
        }
    }
#else
    if (hd > 128 || (hd & 3) != 0 || plen > GQA_MAX_PLEN) {
        gqa_body(q, K, V, out, heads, kv_heads, hd, plen, scale, 0.0f);
        return;
    }
    gqa2_body(q, K, V, out, heads, kv_heads, hd, plen, scale, 0.0f);
#endif
}

__global__ void attention_decode_gqa_sc(const float *q, const float *K,
                                        const float *V, float *out, int heads,
                                        int kv_heads, int hd, int plen,
                                        int maxpos, float scale, float softcap)
{
    (void)maxpos;
    gqa_body(q, K, V, out, heads, kv_heads, hd, plen, scale, softcap);
}

/* Block-per-KV-head online softmax: a block serves its whole group of
 * G = heads / kv_heads query heads in one pass, so every K/V row is fetched
 * once (the block-per-query-head kernels above fetch it G times).  A row of
 * hd <= 64 floats fills half a warp of float4 lanes and each warp then runs
 * two position streams; stream partials (m, l, acc) merge by shuffle inside
 * the warp and through shared memory across warps.
 * Launch gridDim.x == kv_heads, blockDim.x = 32 * W with
 * W * G * (hd + 3) + 3 <= GQA3_SMEM; G in {1, 2, 4}, hd <= 128, hd % 4 == 0,
 * q/K/V 16-byte aligned.  Any other config runs one thread per query head. */
#define GQA3_SMEM 8192
#define GQA3_NEG (-3.0e38f)

__device__ static inline int gqa3_fast(const float *q, const float *K,
                                       const float *V, int heads,
                                       int kv_heads, int hd)
{
    int G = kv_heads > 0 ? heads / kv_heads : 0;
    int W = blockDim.x >> 5;
    return gridDim.x == (unsigned)kv_heads && G * kv_heads == heads &&
           (G == 1 || G == 2 || G == 4) && hd <= GQA_MAX_HD && (hd & 3) == 0 &&
           (blockDim.x & 31) == 0 && W >= 1 && blockDim.y == 1 &&
           W * G * (hd + 3) + 3 <= GQA3_SMEM &&
           (((uintptr_t)q | (uintptr_t)K | (uintptr_t)V) & 15) == 0;
}

#ifndef KUDA_SIM
}   /* templates need C++ linkage */

template<int G>
__device__ __forceinline__ void gqa3_run(const float *q, const float *K,
                                         const float *V, float *out,
                                         int kv_heads, int hd, int plen,
                                         float scale, float *sm)
{
    int kvh = blockIdx.x;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int W = blockDim.x >> 5;
    int nd = hd >> 2;
    int hs = nd <= 16 ? 2 : 1;          /* position streams per warp */
    int lw = 32 / hs;
    int li = lane & (lw - 1), half = hs == 2 ? lane >> 4 : 0;
    int act = li < nd;
    int S = W * hs;
    float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 qv[G], a[G];
    float m[G], l[G];
    for (int g = 0; g < G; g++) {
        qv[g] = act ? ((const float4 *)(q + (size_t)(kvh * G + g) * hd))[li] : z4;
        a[g] = z4;
        m[g] = GQA3_NEG;
        l[g] = 0.0f;
    }
    size_t row = (size_t)kv_heads * hd;
    const float *Kh = K + (size_t)kvh * hd, *Vh = V + (size_t)kvh * hd;
    /* the trip count depends on the warp only: both halves stay converged
     * for the shuffles, a half past the end idles on a neutral update */
    for (int p0 = wid * hs; p0 < plen; p0 += S) {
        int p = p0 + half;
        int ok = p < plen;
        float4 k0 = z4, v0 = z4;
        if (act && ok) {
            k0 = ((const float4 *)(Kh + (size_t)p * row))[li];
            v0 = ((const float4 *)(Vh + (size_t)p * row))[li];
        }
        float s[G];
        for (int g = 0; g < G; g++)
            s[g] = fmaf(k0.w,qv[g].w, fmaf(k0.z,qv[g].z,
                        fmaf(k0.y,qv[g].y,k0.x*qv[g].x)));
        for (int o = lw >> 1; o; o >>= 1)
            for (int g = 0; g < G; g++)
                s[g] += __shfl_xor_sync(0xffffffffu, s[g], o);
        for (int g = 0; g < G; g++) {
            /* one of exp(m - max), exp(s - max) is exp(0) */
            float sg = __fmul_rn(s[g],scale);
            float d = sg - m[g];
            float t = expf(-fabsf(d));
            float r = d > 0.0f ? t : 1.0f, e = d > 0.0f ? 1.0f : t;
            if (!ok) {
                r = 1.0f;
                e = 0.0f;
                sg = m[g];
            }
            l[g] = l[g] * r + e;
            a[g].x = fmaf(a[g].x,r,e*v0.x);
            a[g].y = fmaf(a[g].y,r,e*v0.y);
            a[g].z = fmaf(a[g].z,r,e*v0.z);
            a[g].w = fmaf(a[g].w,r,e*v0.w);
            m[g] = fmaxf(m[g], sg);
        }
    }
    if (hs == 2) {
        for (int g = 0; g < G; g++) {
            float mo = __shfl_xor_sync(0xffffffffu, m[g], 16);
            float lo = __shfl_xor_sync(0xffffffffu, l[g], 16);
            float ox = __shfl_xor_sync(0xffffffffu, a[g].x, 16);
            float oy = __shfl_xor_sync(0xffffffffu, a[g].y, 16);
            float oz = __shfl_xor_sync(0xffffffffu, a[g].z, 16);
            float ow = __shfl_xor_sync(0xffffffffu, a[g].w, 16);
            float M = fmaxf(m[g], mo);
            float r1 = expf(m[g] - M), r2 = expf(mo - M);
            l[g] = fmaf(l[g],r1,lo*r2);
            a[g].x = fmaf(a[g].x,r1,ox*r2);
            a[g].y = fmaf(a[g].y,r1,oy*r2);
            a[g].z = fmaf(a[g].z,r1,oz*r2);
            a[g].w = fmaf(a[g].w,r1,ow*r2);
            m[g] = M;
        }
    }
    int WG = W * G;
    float *pm = sm, *pl = sm + WG, *rr = sm + 2 * WG;
    float *pa = sm + ((3 * WG + 3) & ~3);
    for (int g = 0; g < G; g++) {
        if (lane == 0) {
            pm[wid * G + g] = m[g];
            pl[wid * G + g] = l[g];
        }
        if (half == 0 && act)
            *(float4 *)(pa + (size_t)(wid * G + g) * hd + li * 4) = a[g];
    }
    __syncthreads();
    if (tid < WG) {
        int g = tid % G;
        float M = pm[g];
        for (int w = 1; w < W; w++)
            M = fmaxf(M, pm[w * G + g]);
        rr[tid] = expf(pm[tid] - M);
    }
    __syncthreads();
    for (int i = tid; i < G * hd; i += blockDim.x) {
        int g = i / hd, d = i - g * hd;
        float acc = 0.0f, L = 0.0f;
        for (int w = 0; w < W; w++) {
            float r = rr[w * G + g];
            acc += r * pa[(size_t)(w * G + g) * hd + d];
            L += r * pl[w * G + g];
        }
        out[(size_t)(kvh * G + g) * hd + d] = acc / L;
    }
}

extern "C" {
#endif

__global__ void attention_decode_gqa3(const float *q, const float *K,
                                      const float *V, float *out, int heads,
                                      int kv_heads, int hd, int plen,
                                      int maxpos, float scale)
{
    (void)maxpos;
#ifndef KUDA_SIM
    __shared__ __align__(16) float sm[GQA3_SMEM];
#endif
    if (!gqa3_fast(q, K, V, heads, kv_heads, hd)) {
        int h = blockIdx.x * blockDim.x + threadIdx.x;
        if (h < heads)
            gqa_head_scalar(q, K, V, out, h, heads, kv_heads, hd, plen,
                            scale, 0.0f);
        return;
    }
#ifdef KUDA_SIM
    /* scalar twin of gqa3_run: same lane mapping, butterfly sum order,
     * stream split, half merge and warp merge */
    {
        if (threadIdx.x != 0)
            return;
        int kvh = blockIdx.x, G = heads / kv_heads;
        int W = blockDim.x >> 5, nd = hd >> 2;
        int hs = nd <= 16 ? 2 : 1, lw = 32 / hs, S = W * hs;
        size_t row = (size_t)kv_heads * hd;
        for (int g = 0; g < G; g++) {
            const float *qh = q + (size_t)(kvh * G + g) * hd;
            float wm[32], wl[32], wa[32][GQA_MAX_HD];
            for (int w = 0; w < W; w++) {
                float hm[2], hl[2], ha[2][GQA_MAX_HD];
                for (int half = 0; half < hs; half++) {
                    float m = GQA3_NEG, l = 0.0f;
                    float *a = ha[half];
                    for (int d = 0; d < hd; d++)
                        a[d] = 0.0f;
                    for (int p = w * hs + half; p < plen; p += S) {
                        const float *kp = K + (size_t)p * row + (size_t)kvh * hd;
                        const float *vp = V + (size_t)p * row + (size_t)kvh * hd;
                        float sv[32], tv[32];
                        for (int i = 0; i < lw; i++)
                            sv[i] = i < nd ?
                                kp[4 * i] * qh[4 * i] +
                                kp[4 * i + 1] * qh[4 * i + 1] +
                                kp[4 * i + 2] * qh[4 * i + 2] +
                                kp[4 * i + 3] * qh[4 * i + 3] : 0.0f;
                        for (int o = lw >> 1; o; o >>= 1) {
                            for (int i = 0; i < lw; i++)
                                tv[i] = sv[i] + sv[i ^ o];
                            for (int i = 0; i < lw; i++)
                                sv[i] = tv[i];
                        }
                        float sg = sv[0] * scale;
                        float dd = sg - m;
                        float t = expf(-fabsf(dd));
                        float r = dd > 0.0f ? t : 1.0f;
                        float e = dd > 0.0f ? 1.0f : t;
                        l = l * r + e;
                        for (int d = 0; d < hd; d++)
                            a[d] = a[d] * r + e * vp[d];
                        m = fmaxf(m, sg);
                    }
                    hm[half] = m;
                    hl[half] = l;
                }
                if (hs == 2) {
                    float M = fmaxf(hm[0], hm[1]);
                    float r1 = expf(hm[0] - M), r2 = expf(hm[1] - M);
                    wm[w] = M;
                    wl[w] = hl[0] * r1 + hl[1] * r2;
                    for (int d = 0; d < hd; d++)
                        wa[w][d] = ha[0][d] * r1 + ha[1][d] * r2;
                } else {
                    wm[w] = hm[0];
                    wl[w] = hl[0];
                    for (int d = 0; d < hd; d++)
                        wa[w][d] = ha[0][d];
                }
            }
            float M = wm[0], rw[32];
            for (int w = 1; w < W; w++)
                M = fmaxf(M, wm[w]);
            for (int w = 0; w < W; w++)
                rw[w] = expf(wm[w] - M);
            for (int d = 0; d < hd; d++) {
                float acc = 0.0f, L = 0.0f;
                for (int w = 0; w < W; w++) {
                    acc += rw[w] * wa[w][d];
                    L += rw[w] * wl[w];
                }
                out[(size_t)(kvh * G + g) * hd + d] = acc / L;
            }
        }
    }
#else
    switch (heads / kv_heads) {
    case 1:
        gqa3_run<1>(q, K, V, out, kv_heads, hd, plen, scale, sm);
        break;
    case 2:
        gqa3_run<2>(q, K, V, out, kv_heads, hd, plen, scale, sm);
        break;
    default:
        gqa3_run<4>(q, K, V, out, kv_heads, hd, plen, scale, sm);
        break;
    }
#endif
}

#ifdef __cplusplus
}
#endif
