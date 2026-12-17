/*
 * gemv_an.cu - packed quantized GEMVs that also do the residual add + RMS
 * norm producing their x:  s = a + b;  x = gamma * s / sqrt(mean(s^2) + eps).
 * Every block rebuilds x in shared memory with add_rmsnorm's arithmetic for a
 * 256-thread launch; block 0 stores s.  Needs K <= KMAX (a no-op beyond it),
 * K % 256 == 0, 16-byte aligned a/b/s/gamma, blocks of >= 256 threads, s not
 * aliasing a/b.  cs == NULL skips the rope (qk_norm models rope after norm).
 * Two shared-memory sizes are instantiated: 2048 (llama-class E) and 2560
 * (qwen3-4b-class E); the 2048 kernels keep their original codegen.
 * The nvcc aggregation TU includes this file after q4k/q6k/q46k_gemv.cu.
 */
#ifdef KUDA_SIM
#include "kuda_sim_shim.h"
#include "kernels.h"
#endif
#include <stdint.h>
#include <math.h>

#define GEMV_AN_KMAX 2048
#define GEMV_AN_KMAX2 2560

#ifdef KUDA_SIM

static float an_xn[GEMV_AN_KMAX2];

static void an_sim(const float *res, const float *add, float *s,
                   const float *gamma, int K, float eps)
{
    float ss = 0.0f;
    for (int j = 0; j < K; j++) {
        s[j] = res[j] + add[j];
        ss += s[j] * s[j];
    }
    float inv = 1.0f / sqrtf(ss / (float)K + eps);
    for (int j = 0; j < K; j++)
        an_xn[j] = gamma[j] * s[j] * inv;
}

#define SIM_ROPE_AN(fn, base, kmax) \
void fn(const uint8_t *W0, float *y0, int N0, \
        const uint8_t *W1, float *y1, int N1, \
        const uint8_t *W2, float *y2, int N2, \
        const float *res, const float *add, float *s, \
        const float *gamma, int K, float eps, \
        const float *cs, int hd) \
{ \
    if (K > kmax) \
        return; \
    an_sim(res, add, s, gamma, K, eps); \
    base(W0, y0, N0, W1, y1, N1, W2, y2, N2, an_xn, K, cs, hd); \
}

SIM_ROPE_AN(q4k_gemv3r_rope_an, q4k_gemv3r_rope, GEMV_AN_KMAX)
SIM_ROPE_AN(q4k_gemv3r_rope_an_2560, q4k_gemv3r_rope, GEMV_AN_KMAX2)
SIM_ROPE_AN(q4q6k_gemv3r_rope_an, q4q6k_gemv3r_rope, GEMV_AN_KMAX)
SIM_ROPE_AN(q4q6k_gemv3r_rope_an_2560, q4q6k_gemv3r_rope, GEMV_AN_KMAX2)

#define SIM_FFN_AN(fn, kmax) \
void fn(const uint8_t *Wg, const uint8_t *Wu, float *h, int N, \
        const float *res, const float *add, float *s, \
        const float *gamma, int K, float eps) \
{ \
    int nb = K / 256; \
    if (K > kmax) \
        return; \
    an_sim(res, add, s, gamma, K, eps); \
    for (int i = 0; i < N; i++) { \
        float v = q4kr_row_dot_sim(Wg, an_xn, i, nb); \
        float u = q4kr_row_dot_sim(Wu, an_xn, i, nb); \
        h[i] = v / (1.0f + expf(-v)) * u; \
    } \
}

SIM_FFN_AN(q4k_ffn_an, GEMV_AN_KMAX)
SIM_FFN_AN(q4k_ffn_an_2560, GEMV_AN_KMAX2)

#else

template<bool FFN>
__device__ __forceinline__ void an_build(const float *res, const float *add,
                                         float *s, const float *gamma, int K,
                                         float eps, float *xn, float *red,
                                         float *xsum, float *xmax)
{
    int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const float4 *a4 = (const float4 *)res, *b4 = (const float4 *)add;
    const float4 *g4 = (const float4 *)gamma;
    float4 *s4 = (float4 *)s, *x4 = (float4 *)xn;
    float ss = 0.0f;
    if (tid < 256) {
        for (int j = tid; j < K >> 2; j += 256) {
            float4 u = a4[j], v = b4[j];
            float4 w = make_float4(u.x + v.x, u.y + v.y, u.z + v.z, u.w + v.w);
            x4[j] = w;
            if (blockIdx.x == 0)
                s4[j] = w;
            ss += w.x * w.x + w.y * w.y + w.z * w.z + w.w * w.w;
        }
    }
    for (int o = 16; o; o >>= 1)
        ss += __shfl_down_sync(0xffffffffu, ss, o);
    if (lane == 0 && wid < 8)
        red[wid] = ss;
    __syncthreads();
    float tot = 0.0f;
    for (int w = 0; w < 8; w++)
        tot += red[w];
    float inv = rsqrtf(tot / (float)K + eps);
    if (tid < 256) {
        if (FFN) {
            for (int k = tid; k < K >> 2; k += 256) {
                float4 w = x4[k], g = g4[k];
                float4 v = make_float4(w.x * inv * g.x, w.y * inv * g.y,
                                       w.z * inv * g.z, w.w * inv * g.w);
                x4[k] = v;
                float sm = (v.x + v.y) + (v.z + v.w);
                float m = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)),
                                fmaxf(fabsf(v.z), fabsf(v.w)));
                int base = lane & ~7;
                for (int i = 1; i < 8; i++) {
                    float os = __shfl_sync(0xffffffffu, sm, base + i);
                    float om = __shfl_sync(0xffffffffu, m, base + i);
                    if (lane == base) {
                        sm += os;
                        m = fmaxf(m, om);
                    }
                }
                if (lane == base) {
                    xsum[k >> 3] = sm;
                    xmax[k >> 3] = m;
                }
            }
        } else {
            for (int j = tid; j < K >> 2; j += 256) {
                float4 w = x4[j], g = g4[j];
                x4[j] = make_float4(w.x * inv * g.x, w.y * inv * g.y,
                                    w.z * inv * g.z, w.w * inv * g.w);
            }
        }
    }
    __syncthreads();
}

#define ROPE_AN_PARAMS \
    const uint8_t *W0, float *y0, int N0, \
    const uint8_t *W1, float *y1, int N1, \
    const uint8_t *W2, float *y2, int N2, \
    const float *res, const float *add, float *s, \
    const float *gamma, int K, float eps, \
    const float *cs, int hd

#define ROPE_AN_ARGS W0, y0, N0, W1, y1, N1, W2, y2, N2, res, add, s, \
                     gamma, K, eps, cs, hd

template<int KMAX>
__device__ __forceinline__ void q4k_rope_an_body(ROPE_AN_PARAMS)
{
    __shared__ __align__(16) float XN[KMAX];
    __shared__ float red[8];
    if (K > KMAX)
        return;
    an_build<false>(res, add, s, gamma, K, eps, XN, red, NULL, NULL);
    t4_run<8, 1>(W0, y0, N0, W1, y1, N1, W2, y2, N2, XN, K, 1, cs, hd);
}

template<int KMAX>
__device__ __forceinline__ void q4q6_rope_an_body(ROPE_AN_PARAMS)
{
    __shared__ __align__(16) float XN[KMAX];
    __shared__ float red[8];
    if (K > KMAX)
        return;
    an_build<false>(res, add, s, gamma, K, eps, XN, red, NULL, NULL);
    int wpb = blockDim.x >> 5;
    int g4 = (N0 + 15) / 16 + (N1 + 15) / 16;
    int b4 = (g4 + wpb - 1) / wpb;
    if (blockIdx.x < b4) {
        t4_run<8, 1>(W0, y0, N0, W1, y1, N1, NULL, NULL, 0, XN, K, 1, cs, hd);
    } else {
        t6_run_at<8>(W2, y2, N2, NULL, NULL, 0, NULL, NULL, 0,
                     XN, K, 1, b4 * wpb);
    }
}

/* gate and up rows of a 16-row group share a warp: h = silu(gate) * up */
template<int KMAX>
__device__ __forceinline__ void q4k_ffn_an_body(const uint8_t *Wg,
                                                const uint8_t *Wu, float *h,
                                                int N, const float *res,
                                                const float *add, float *s,
                                                const float *gamma, int K,
                                                float eps)
{
    __shared__ __align__(16) float XN[KMAX];
    __shared__ float red[8];
    __shared__ uint2 BT[KMAX / 256 * 4 * 32];
    __shared__ float X[KMAX / 256 * 8];
    __shared__ float M[KMAX / 256 * 8];
    __shared__ float XS[KMAX / 256];
    if (K > KMAX)
        return;
    an_build<true>(res, add, s, gamma, K, eps, XN, red, X, M);
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    int nw = (gridDim.x * blockDim.x) >> 5;
    int nb = K / 256;
    int groups = (N + 15) / 16;
    if ((int)(blockIdx.x * (blockDim.x >> 5)) >= groups)
        return;
    float pw = t == 0 ? 1.0f : t == 1 ? 256.0f : t == 2 ? 65536.0f : 16777216.0f;
    int zero = 0;
    const int packed = 1;
    for (int b = threadIdx.x; b < nb; b += blockDim.x) {
        float m = 0.0f;
        for (int i = 0; i < 8; i++)
            m = fmaxf(m, M[b * 8 + i]);
        XS[b] = m / T4_LIM;
    }
    for (int e = threadIdx.x; e < nb * 16; e += blockDim.x) {
        int b = e >> 4, p = (e >> 2) & 3, tt = e & 3;
        float m = M[b * 8 + (e & 7)];
        unsigned qmask = 0xffu << (threadIdx.x & 24);
        for (int o = 1; o < 8; o <<= 1)
            m = fmaxf(m, __shfl_xor_sync(qmask, m, o));
        float qs = m > 0.0f ? T4_LIM / m : 0.0f;
        const float *xl = XN + b * 256 + (2 * p) * 32 + 8 * tt;
        const float *xh = xl + 32;
        uint32_t ev[8], od[8];
        for (int i = 0; i < 8; i++) {
            uint32_t l = ((uint32_t)__float2int_rn(xl[i] * qs) + 0x88888888u) ^ 0x88888888u;
            uint32_t hh = ((uint32_t)__float2int_rn(xh[i] * qs) + 0x88888888u) ^ 0x88888888u;
            ev[i] = (l & 0x0f0f0f0fu) | ((hh << 4) & 0xf0f0f0f0u);
            od[i] = ((l >> 4) & 0x0f0f0f0fu) | (hh & 0xf0f0f0f0u);
        }
        for (int n = 0; n < 8; n++) {
            const uint32_t *v = (n & 1) ? od : ev;
            uint32_t sel = (uint32_t)(n >> 1) | ((uint32_t)(4 + (n >> 1)) << 4);
            uint32_t b0 = __byte_perm(__byte_perm(v[0], v[1], sel),
                                      __byte_perm(v[2], v[3], sel), 0x5410u);
            uint32_t b1 = __byte_perm(__byte_perm(v[4], v[5], sel),
                                      __byte_perm(v[6], v[7], sel), 0x5410u);
            BT[(b * 4 + p) * 32 + n * 4 + tt] = make_uint2(b0, b1);
        }
    }
    __syncthreads();
    for (int lg = warp; lg < groups; lg += nw) {
        float r0[2], r1[2];
        for (int m = 0; m < 2; m++) {
            const uint8_t *W = m ? Wu : Wg;
            float ra0 = 0.0f, ra1 = 0.0f;
            for (int b = 0; b < nb; b++) {
                const uint8_t *G = W + ((size_t)lg * nb + b) * 2304;
                uint4 h0 = *((const uint4 *)G + g);
                uint4 h1 = *((const uint4 *)G + g + 8);
                const uint8_t *B0 = G + 256 + lane * 8;
                const uint8_t *B1 = B0 + 256;
                int acc0 = 0, acc1 = 0;
                T4_PAIR(0);
                T4_PAIR(1);
                T4_PAIR(2);
                T4_PAIR(3);
                float xa = X[b * 8 + 2 * t], xb = X[b * 8 + 2 * t + 1];
                float mt0 = t4_min(h0, t, 0) * xa + t4_min(h0, t, 1) * xb;
                float mt1 = t4_min(h1, t, 0) * xa + t4_min(h1, t, 1) * xb;
                float sc = XS[b] * pw;
                ra0 += qk_h2f_hw(h0.x & 0xffffu) * (sc * (float)acc0) -
                       qk_h2f_hw(h0.x >> 16) * mt0;
                ra1 += qk_h2f_hw(h1.x & 0xffffu) * (sc * (float)acc1) -
                       qk_h2f_hw(h1.x >> 16) * mt1;
            }
            ra0 += __shfl_xor_sync(0xffffffffu, ra0, 1);
            ra0 += __shfl_xor_sync(0xffffffffu, ra0, 2);
            ra1 += __shfl_xor_sync(0xffffffffu, ra1, 1);
            ra1 += __shfl_xor_sync(0xffffffffu, ra1, 2);
            r0[m] = ra0;
            r1[m] = ra1;
        }
        if (t == 0) {
            int i0 = lg * 16 + g, i1 = i0 + 8;
            if (i0 < N) {
                float d = 1.0f + expf(-r0[0]);
                h[i0] = (d == INFINITY ? r0[0] * 0.0f : r0[0] / d) * r0[1];
            }
            if (i1 < N) {
                float d = 1.0f + expf(-r1[0]);
                h[i1] = (d == INFINITY ? r1[0] * 0.0f : r1[0] / d) * r1[1];
            }
        }
    }
}

extern "C" {

__global__ void q4k_gemv3r_rope_an(ROPE_AN_PARAMS)
{
    q4k_rope_an_body<GEMV_AN_KMAX>(ROPE_AN_ARGS);
}

__global__ void q4k_gemv3r_rope_an_2560(ROPE_AN_PARAMS)
{
    q4k_rope_an_body<GEMV_AN_KMAX2>(ROPE_AN_ARGS);
}

__global__ void q4q6k_gemv3r_rope_an(ROPE_AN_PARAMS)
{
    q4q6_rope_an_body<GEMV_AN_KMAX>(ROPE_AN_ARGS);
}

__global__ void q4q6k_gemv3r_rope_an_2560(ROPE_AN_PARAMS)
{
    q4q6_rope_an_body<GEMV_AN_KMAX2>(ROPE_AN_ARGS);
}

__global__ void q4k_ffn_an(const uint8_t *Wg, const uint8_t *Wu, float *h, int N,
                           const float *res, const float *add, float *s,
                           const float *gamma, int K, float eps)
{
    q4k_ffn_an_body<GEMV_AN_KMAX>(Wg, Wu, h, N, res, add, s, gamma, K, eps);
}

__global__ void q4k_ffn_an_2560(const uint8_t *Wg, const uint8_t *Wu, float *h,
                                int N, const float *res, const float *add,
                                float *s, const float *gamma, int K, float eps)
{
    q4k_ffn_an_body<GEMV_AN_KMAX2>(Wg, Wu, h, N, res, add, s, gamma, K, eps);
}

}
#endif