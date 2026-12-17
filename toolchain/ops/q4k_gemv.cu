// KUDA-Volta modification: use explicit fused operations for consistent rounding.
// Modified in KUDA-Volta: use warp shuffles and DP4A for pre-Ampere GPUs.
/*
 * q4k_gemv.cu - y = W * x with W in ggml Q4_K blocks, row-major [N, K].
 * K must be a multiple of 256.  Super-blocks (144 B = 256 weights) are
 * dequantized on the fly into the dot product, no per-thread scratch.
 *
 * GPU: the 4-bit integer tensor-core op (IMMA.16864.u4.s4).  A warp owns 16
 * rows and the raw quant words ARE the A operand, so a weight costs no
 * conversion at all (logic and shift ops issue at a quarter of the FMA rate
 * on GA10B and were the whole cost of a float formulation).  x is quantized
 * per super-block to 32-bit fixed point (exact to 2^-31 of the largest
 * element) and split into 8 balanced radix-16 digits, one per B column; the
 * low-nibble weights of a 32-byte quant pair sit in the even nibbles and the
 * high-nibble ones in the odd nibbles, so masking A picks the sub-block.
 * The 16 x 8 products come back as integers and are scaled per sub-block in
 * integer arithmetic; only the row total is converted to float.  The digit
 * table depends on x only: every block of threads builds it once per
 * segment of super-blocks into shared memory (a larger table costs L1 cache).
 *
 * Any 1D launch works (grid-stride over 16-row groups, one warp each);
 * about 16 blocks of 256 threads saturate the memory bus.  The sim twin is
 * the scalar float reference on lane 0 of each warp (one warp per row).
 * Single source: nvcc -arch=sm_87 -cubin (GPU) or cc -x c -DKUDA_SIM (sim).
 */
#ifdef KUDA_SIM
#include "kuda_sim_shim.h"
#endif
#include "quant.h"

#ifdef __cplusplus
extern "C" {
#endif

#if defined(KUDACC_PORTABLE) && !defined(KUDACC_RV)
/* one 16-byte quad = 4 words = 16 low-nibble weights (x0) + 16 high-nibble
 * weights (x1).  The 16-step loop is past the compiler's unroll cap, so it
 * stays rolled with one word live at a time (unrolled word-dot bodies spill
 * to TMU scratch on V3D). */
__device__ static inline float q4k_quad_dot(uint32_t w0, uint32_t w1,
                                            uint32_t w2, uint32_t w3,
                                            float ds0, float dm0,
                                            float ds1, float dm1,
                                            const float *x0, const float *x1)
{
    /* Affine factoring: ds0/dm0/ds1/dm1 are constant across the quad, so
     * accumulate the raw nibble-dot and the x-sum separately and apply the
     * scale/min once at the end:
     *   sum (ds*q - dm)*x  ==  ds*sum(q*x) - dm*sum(x).
     * Per weight pair this drops the two scale multiplies and two min
     * subtracts of the expanded form, leaving one mul (q*x) plus cheap adds
     * -- the ALU lever on compute-bound V3D dequant.  The loop stays rolled
     * with one word live at a time (unrolled bodies spill to TMU scratch). */
    float dot0 = 0.0f, dot1 = 0.0f, sx0 = 0.0f, sx1 = 0.0f;
    for (int k = 0; k < 16; k++) {
        uint32_t v = k < 4 ? w0 : k < 8 ? w1 : k < 12 ? w2 : w3;
        uint32_t qb8 = (v >> (8 * (k & 3))) & 0xffu;
        float x0k = x0[k], x1k = x1[k];
        dot0 += (float)(qb8 & 0xFu) * x0k;
        dot1 += (float)(qb8 >> 4) * x1k;
        sx0 += x0k;
        sx1 += x1k;
    }
    return ds0 * dot0 - dm0 * sx0 + ds1 * dot1 - dm1 * sx1;
}

/* Word/vector-load twin of the byte-wise dequant-dot below: the 144-byte
 * super-block is 4-byte aligned whenever the row base is (144 = 4*36), so
 * the header loads as one uint4 and the 128 quant bytes as eight uint4.
 * On SSBO byte buffers kudacc lowers those to whole-word loads (36 per
 * block instead of ~150 byte extracts), the throughput lever on TMU-bound
 * targets like V3D 7.1.  One runtime-bound loop walks every 16-byte quad
 * of the row so it stays rolled: only one uint4 is live at a time.  Math
 * is identical: quad byte k is quant byte 16g+k, its low nibble feeds
 * x[16g+k], its high nibble x[16g+k+32]. */
__device__ static inline float q4k_row_dot_w(const uint8_t *row, const float *x,
                                             int nb)
{
    float acc = 0.0f;
    float d = 0.0f, dmin = 0.0f;
    uint32_t sy = 0, sz = 0, sw = 0;
    for (int g = 0; g < nb * 8; g++) {
        int b = g >> 3, q = g & 7;
        const uint8_t *blk = row + (size_t)b * 144;
        if (q == 0) {
            uint4 h = *(const uint4 *)blk;
            d = qk_h2f((uint16_t)(h.x & 0xffffu));
            dmin = qk_h2f((uint16_t)(h.x >> 16));
            sy = h.y; sz = h.z; sw = h.w;
        }
        int p = q >> 1;                 /* 32-byte pair of sub-blocks */
        float s0, m0, s1, m1;
        qk_scale_min_w(sy, sz, sw, 2 * p, &s0, &m0);
        qk_scale_min_w(sy, sz, sw, 2 * p + 1, &s1, &m1);
        float ds0 = d * s0, dm0 = dmin * m0;
        float ds1 = d * s1, dm1 = dmin * m1;
        uint4 qv = *(const uint4 *)(blk + 16 + q * 16);
        /* chunk p = q>>1 owns x[p*64 .. p*64+64): its low nibbles fill the
         * first 32 slots, high nibbles the second; quad q is half a chunk */
        const float *x0 = x + (size_t)b * 256 + (q >> 1) * 64 + (q & 1) * 16;
        const float *x1 = x0 + 32;
        acc += q4k_quad_dot(qv.x, qv.y, qv.z, qv.w,
                            ds0, dm0, ds1, dm1, x0, x1);
    }
    return acc;
}
#endif

__device__ static inline float q4k_row_dot(const uint8_t *row, const float *x,
                                           int nb)
{
#ifdef KUDACC_PORTABLE
#ifndef KUDACC_RV
    /* alignment probe: kudacc emits the real low byte-offset bits for &1/&2
     * over SSBO pointers; unaligned rows keep the byte-wise path */
    if ((((uintptr_t)row & 1u) | ((uintptr_t)row & 2u)) == 0u)
        return q4k_row_dot_w(row, x, nb);
#endif
    float acc = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + (size_t)b * 144;
        float d = qk_h2f(qk_rd16(blk));
        float dmin = qk_h2f(qk_rd16(blk + 2));
        const uint8_t *sc = blk + 4;
        const uint8_t *qs = blk + 16;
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
            for (int l = 0; l < 32; l++) {
                uint8_t ql = q[l];
                acc += (ds0 * (float)(ql & 0xFu) - dm0) * x0[l]
                     + (ds1 * (float)(ql >> 4)   - dm1) * x1[l];
            }
        }
    }
    return acc;
#else
    float acc = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + b * 144;
        float d = qk_h2f(qk_rd16(blk));
        float dmin = qk_h2f(qk_rd16(blk + 2));
        const uint8_t *sc = blk + 4;
        const uint8_t *qs = blk + 16;
        const float *xb = x + b * 256;
        for (int j = 0; j < 8; j++) {
            float s, m;
            qk_scale_min(sc, j, &s, &m);
            float ds = d * s, mm = dmin * m;
            const uint8_t *q = qs + (j / 2) * 32;
            const float *xj = xb + j * 32;
            if (j & 1) {
                for (int l = 0; l < 32; l++)
                    acc += (ds * (float)(q[l] >> 4) - mm) * xj[l];
            } else {
                for (int l = 0; l < 32; l++)
                    acc += (ds * (float)(q[l] & 0xF) - mm) * xj[l];
            }
        }
    }
    return acc;
#endif
}

__device__ static inline float q4kr_row_dot(const uint8_t *W, const float *x,
                                            int row, int nb)
{
    int rg = row >> 4, gr = row & 15, half = gr >> 3;
    float acc = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *G = W + ((size_t)rg * nb + b) * 2304;
        const uint8_t *blk = G + gr * 16;
        float d = qk_h2f(qk_rd16(blk));
        float dmin = qk_h2f(qk_rd16(blk + 2));
        const uint8_t *sc = blk + 4;
        const float *xb = x + b * 256;
        for (int j = 0; j < 8; j++) {
            float s, m;
            qk_scale_min(sc, j, &s, &m);
            float ds = d * s, mm = dmin * m;
            for (int l = 0; l < 32; l++) {
                int lane = (gr & 7) * 4 + l / 8;
                const uint8_t *q = G + 256 + (j / 2) * 512 + half * 256 +
                                   lane * 8 + (l & 7);
                int v = (j & 1) ? (*q >> 4) : (*q & 0xF);
                acc += (ds * (float)v - mm) * xb[j * 32 + l];
            }
        }
    }
    return acc;
}

#ifndef KUDA_SIM
__device__ static inline void q4k_rope_rows(float *y, int N,
                                            const float *cs, int hd)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int nw = (gridDim.x * blockDim.x) >> 5;
    for (int i = (tid >> 5) * 2; i < N; i += nw * 2) {
        int j = (i % hd) >> 1;
        float a = y[i], b = y[i + 1];
        float c = cs[2 * j], s = cs[2 * j + 1];
        y[i] = fmaf(a, c, -(b * s));
        y[i + 1] = fmaf(a, s, b * c);
    }
}
#endif

#ifdef KUDA_SIM
__global__ void q4k_gemv(const uint8_t *W, const float *x, float *y,
                         int N, int K)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int warp = tid >> 5, lane = tid & 31;
    int nw = (gridDim.x * blockDim.x) >> 5;
    int nb = K / 256;
    if (lane != 0)
        return;
    for (int i = warp; i < N; i += nw)
        y[i] = q4k_row_dot(W + (size_t)i * nb * 144, x, nb);
}

__global__ void q4k_gemv3(const uint8_t *W0, float *y0, int N0,
                          const uint8_t *W1, float *y1, int N1,
                          const uint8_t *W2, float *y2, int N2,
                          const float *x, int K)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int warp = tid >> 5, lane = tid & 31;
    int nw = (gridDim.x * blockDim.x) >> 5;
    int nb = K / 256;
    if (lane != 0)
        return;
    for (int i = warp; i < N0; i += nw)
        y0[i] = q4k_row_dot(W0 + (size_t)i * nb * 144, x, nb);
    for (int i = warp; i < N1; i += nw)
        y1[i] = q4k_row_dot(W1 + (size_t)i * nb * 144, x, nb);
    for (int i = warp; i < N2; i += nw)
        y2[i] = q4k_row_dot(W2 + (size_t)i * nb * 144, x, nb);
}

__global__ void q4k_gemvr(const uint8_t *W, const float *x, float *y,
                          int N, int K)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int warp = tid >> 5, lane = tid & 31;
    int nw = (gridDim.x * blockDim.x) >> 5;
    int nb = K / 256;
    if (lane != 0)
        return;
    for (int i = warp; i < N; i += nw)
        y[i] = q4kr_row_dot(W, x, i, nb);
}

__global__ void q4k_gemv3r(const uint8_t *W0, float *y0, int N0,
                           const uint8_t *W1, float *y1, int N1,
                           const uint8_t *W2, float *y2, int N2,
                           const float *x, int K)
{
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
        y2[i] = q4kr_row_dot(W2, x, i, nb);
}

__global__ void q4k_gemv3r_rope(const uint8_t *W0, float *y0, int N0,
                                const uint8_t *W1, float *y1, int N1,
                                const uint8_t *W2, float *y2, int N2,
                                const float *x, int K,
                                const float *cs, int hd)
{
    int nb = K / 256;
    for (int i = 0; i < N0; i++)
        y0[i] = q4kr_row_dot(W0, x, i, nb);
    for (int i = 0; i < N1; i++)
        y1[i] = q4kr_row_dot(W1, x, i, nb);
    for (int i = 0; i < N2; i++)
        y2[i] = q4kr_row_dot(W2, x, i, nb);
    if (cs) {
        for (int m = 0; m < 2; m++) {
            float *y = m ? y1 : y0;
            int N = m ? N1 : N0;
            for (int i = 0; i < N; i += 2) {
                int j = i % hd;
                float a = y[i], b = y[i + 1];
                float c = cs[j], s = cs[j + 1];
                y[i] = fmaf(a, c, -(b * s));
                y[i + 1] = fmaf(a, s, b * c);
            }
        }
    }
}

/* T x-columns against one weight read; column c reads x + c*K and writes
 * y + c*N. */
__global__ void q4k_gemv2r(const uint8_t *W, const float *x, float *y,
                           int N, int K)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int warp = tid >> 5, lane = tid & 31;
    int nw = (gridDim.x * blockDim.x) >> 5;
    int nb = K / 256;
    if (lane != 0)
        return;
    for (int c = 0; c < 2; c++)
        for (int i = warp; i < N; i += nw)
            y[(size_t)c * N + i] = q4kr_row_dot(W, x + (size_t)c * K, i, nb);
}

__global__ void q4k_gemvc3r(const uint8_t *W, const float *x, float *y,
                            int N, int K)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int warp = tid >> 5, lane = tid & 31;
    int nw = (gridDim.x * blockDim.x) >> 5;
    int nb = K / 256;
    if (lane != 0)
        return;
    for (int c = 0; c < 3; c++)
        for (int i = warp; i < N; i += nw)
            y[(size_t)c * N + i] = q4kr_row_dot(W, x + (size_t)c * K, i, nb);
}

__global__ void q4k_gemvc6r(const uint8_t *W, const float *x, float *y,
                            int N, int K)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int warp = tid >> 5, lane = tid & 31;
    int nw = (gridDim.x * blockDim.x) >> 5;
    int nb = K / 256;
    if (lane != 0)
        return;
    for (int c = 0; c < 6; c++)
        for (int i = warp; i < N; i += nw)
            y[(size_t)c * N + i] = q4kr_row_dot(W, x + (size_t)c * K, i, nb);
}

__global__ void q4k_gemvc7r(const uint8_t *W, const float *x, float *y,
                            int N, int K)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int warp = tid >> 5, lane = tid & 31;
    int nw = (gridDim.x * blockDim.x) >> 5;
    int nb = K / 256;
    if (lane != 0)
        return;
    for (int c = 0; c < 7; c++)
        for (int i = warp; i < N; i += nw)
            y[(size_t)c * N + i] = q4kr_row_dot(W, x + (size_t)c * K, i, nb);
}

__global__ void q4k_gemvc8r(const uint8_t *W, const float *x, float *y,
                            int N, int K)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int warp = tid >> 5, lane = tid & 31;
    int nw = (gridDim.x * blockDim.x) >> 5;
    int nb = K / 256;
    if (lane != 0)
        return;
    for (int c = 0; c < 8; c++)
        for (int i = warp; i < N; i += nw)
            y[(size_t)c * N + i] = q4kr_row_dot(W, x + (size_t)c * K, i, nb);
}

/* int16-activation twin of the same float reference: the 2-tok/IMMA
 * quantization is a GPU-path detail, the sim contract stays the row dot. */
__global__ void q4k_gemvc8r2(const uint8_t *W, const float *x, float *y,
                             int N, int K)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int warp = tid >> 5, lane = tid & 31;
    int nw = (gridDim.x * blockDim.x) >> 5;
    int nb = K / 256;
    if (lane != 0)
        return;
    for (int c = 0; c < 8; c++)
        for (int i = warp; i < N; i += nw)
            y[(size_t)c * N + i] = q4kr_row_dot(W, x + (size_t)c * K, i, nb);
}

float q4kr_row_dot_sim(const uint8_t *W, const float *x, int row, int nb)
{
    return q4kr_row_dot(W, x, row, nb);
}
#else
}
#define T4_LIM 1996488704.0f         /* 0x77000000: |fixed point| bound */

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
#define T4_IMMA(c,a,b,z) kv::put(c, kv::mma<4>(a[0],a[1],a[2],a[3],(b).x,(b).y,z))
#else
#define T4_IMMA(c, a, b, z) asm volatile( \
    "mma.sync.aligned.m16n8k64.row.col.s32.u4.s4.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};" \
    : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3]) \
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b.x), "r"(b.y), "r"(z))
#endif

/* 6-bit scale of sub-block j (constant j) from the header words */
__device__ static inline int t4_scale(uint4 h, int j)
{
    if (j < 4)
        return (int)((h.y >> (8 * j)) & 63u);
    int sh = 8 * (j - 4);
    return (int)(((h.w >> sh) & 0xFu) | (((h.y >> sh) >> 6 & 3u) << 4));
}

/* 6-bit min of sub-block 2t+c of the lane (t = lane & 3, variable) */
__device__ static inline float t4_min(uint4 h, int t, int c)
{
    int sh = 16 * (t & 1) + 8 * c;
    uint32_t lo = (h.z >> sh) & 63u;
    uint32_t hi = ((h.w >> sh) >> 4 & 0xFu) | (((h.z >> sh) >> 6 & 3u) << 4);
    return (float)(t < 2 ? lo : hi);
}

#define T4_PAIR(p) do { \
    uint2 w0 = packed ? *(const uint2 *)(B0 + 512 * (p)) : \
                        *(const uint2 *)(B0 + 16 + 32 * (p) + 8 * t); \
    uint2 w1 = packed ? *(const uint2 *)(B1 + 512 * (p)) : \
                        *(const uint2 *)(B1 + 16 + 32 * (p) + 8 * t); \
    uint2 bb = BT[(b * 4 + (p)) * 32 + lane]; \
    uint32_t al[4] = { w0.x & 0x0f0f0f0fu, w1.x & 0x0f0f0f0fu, \
                       w0.y & 0x0f0f0f0fu, w1.y & 0x0f0f0f0fu }; \
    uint32_t ah[4] = { w0.x & 0xf0f0f0f0u, w1.x & 0xf0f0f0f0u, \
                       w0.y & 0xf0f0f0f0u, w1.y & 0xf0f0f0f0u }; \
    int c[4]; \
    T4_IMMA(c, al, bb, zero); \
    acc0 += t4_scale(h0, 2 * (p)) * (c[0] + 16 * c[1]); \
    acc1 += t4_scale(h1, 2 * (p)) * (c[2] + 16 * c[3]); \
    T4_IMMA(c, ah, bb, zero); \
    acc0 += t4_scale(h0, 2 * (p) + 1) * (c[0] + 16 * c[1]); \
    acc1 += t4_scale(h1, 2 * (p) + 1) * (c[2] + 16 * c[3]); \
} while (0)

/* Up to three matrices against the same x in one launch (q/k/v, gate/up):
 * the digit tables are built once and the 16-row groups of the matrices are
 * simply concatenated.  Unused matrices have N = 0. */
template<int SEG, int DIRECTV>
__device__ __forceinline__ void t4_run(const uint8_t *W0, float *y0, int N0,
                                       const uint8_t *W1, float *y1, int N1,
                                       const uint8_t *W2, float *y2, int N2,
                                       const float *x, int K, int packed,
                                       const float *cs, int hd)
{
    __shared__ uint2 BT[SEG * 4 * 32];
    __shared__ float X[SEG * 8];
    __shared__ float M[SEG * 8];
    __shared__ float QS[SEG];
    __shared__ float XS[SEG];
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    int nw = (gridDim.x * blockDim.x) >> 5;
    int nb = K / 256;
    if ((((uintptr_t)W0 | (uintptr_t)W1 | (uintptr_t)W2 | (uintptr_t)x) & 15) != 0 ||
        (blockDim.x & 31) != 0) {
        if (lane != 0)
            return;
        for (int i = warp; i < N0; i += nw)
            y0[i] = packed ? q4kr_row_dot(W0, x, i, nb) :
                             q4k_row_dot(W0 + (size_t)i * nb * 144, x, nb);
        for (int i = warp; i < N1; i += nw)
            y1[i] = packed ? q4kr_row_dot(W1, x, i, nb) :
                             q4k_row_dot(W1 + (size_t)i * nb * 144, x, nb);
        for (int i = warp; i < N2; i += nw)
            y2[i] = packed ? q4kr_row_dot(W2, x, i, nb) :
                             q4k_row_dot(W2 + (size_t)i * nb * 144, x, nb);
        if (cs) {
            q4k_rope_rows(y0, N0, cs, hd);
            q4k_rope_rows(y1, N1, cs, hd);
        }
        return;
    }
    int G0 = (N0 + 15) / 16, G1 = (N1 + 15) / 16, G2 = (N2 + 15) / 16;
    int groups = G0 + G1 + G2;
    if ((int)(blockIdx.x * (blockDim.x >> 5)) >= groups)
        return;
    float pw = t == 0 ? 1.0f : t == 1 ? 256.0f : t == 2 ? 65536.0f : 16777216.0f;
    int zero = 0;
    for (int rg = warp; rg < groups; rg += nw) {
        int N = N0, lg = rg;
        float *y = y0;
        if (lg >= G0) {
            lg -= G0; y = y1; N = N1;
            if (lg >= G1) {
                lg -= G1; y = y2; N = N2;
            }
        }
        int i0 = lg * 16 + g, i1 = i0 + 8;
        if (t == 0 && i0 < N) y[i0] = 0.0f;
        if (t == 0 && i1 < N) y[i1] = 0.0f;
    }
    __syncthreads();
    for (int sb0 = 0; sb0 < nb; sb0 += SEG) {
        int ns = nb - sb0 < SEG ? nb - sb0 : SEG;
        const float *xs0 = x + sb0 * 256;
        for (int j = threadIdx.x; j < ns * 8; j += blockDim.x) {
            const float4 *p = (const float4 *)(xs0 + j * 32);
            float s = 0.0f, m = 0.0f;
            for (int i = 0; i < 8; i++) {
                float4 v = p[i];
                s += (v.x + v.y) + (v.z + v.w);
                m = fmaxf(fmaxf(m, fmaxf(fabsf(v.x), fabsf(v.y))),
                          fmaxf(fabsf(v.z), fabsf(v.w)));
            }
            X[j] = s;
            M[j] = m;
        }
        __syncthreads();
        for (int b = threadIdx.x; b < ns; b += blockDim.x) {
            float m = 0.0f;
            for (int i = 0; i < 8; i++)
                m = fmaxf(m, M[b * 8 + i]);
            QS[b] = m > 0.0f ? T4_LIM / m : 0.0f;
            XS[b] = m / T4_LIM;
        }
        __syncthreads();
        for (int e = threadIdx.x; e < ns * 16; e += blockDim.x) {
            int b = e >> 4, p = (e >> 2) & 3, tt = e & 3;
            float qs = QS[b];
            const float *xl = xs0 + b * 256 + (2 * p) * 32 + 8 * tt;
            const float *xh = xl + 32;
            /* byte k of ev[i] / od[i]: digits 2k / 2k+1 of the low-nibble
             * weight's x (low nibble) and the high-nibble weight's x */
            uint32_t ev[8], od[8];
            for (int i = 0; i < 8; i++) {
                uint32_t l = ((uint32_t)__float2int_rn(xl[i] * qs) + 0x88888888u) ^ 0x88888888u;
                uint32_t h = ((uint32_t)__float2int_rn(xh[i] * qs) + 0x88888888u) ^ 0x88888888u;
                ev[i] = (l & 0x0f0f0f0fu) | ((h << 4) & 0xf0f0f0f0u);
                od[i] = ((l >> 4) & 0x0f0f0f0fu) | (h & 0xf0f0f0f0u);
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
        for (int rg = warp; rg < groups; rg += nw) {
            const uint8_t *W = W0;
            float *y = y0;
            int N = N0, lg = rg;
            if (lg >= G0) {
                lg -= G0; W = W1; y = y1; N = N1;
                if (lg >= G1) {
                    lg -= G1; W = W2; y = y2; N = N2;
                }
            }
            int i0 = lg * 16 + g, i1 = i0 + 8;
            int r0 = i0 < N ? i0 : N - 1, r1 = i1 < N ? i1 : N - 1;
            const float *rcs = rg < G0 + G1 ? cs : NULL;
            float ra0 = 0.0f, ra1 = 0.0f;
            for (int b = 0; b < ns; b++) {
                const uint8_t *B0, *B1;
                uint4 h0, h1;
                if (packed) {
                    const uint8_t *G = W + ((size_t)lg * nb + sb0 + b) * 2304;
                    h0 = *((const uint4 *)G + g);
                    h1 = *((const uint4 *)G + g + 8);
                    B0 = G + 256 + lane * 8;
                    B1 = B0 + 256;
                } else {
                    B0 = W + ((size_t)r0 * nb + sb0 + b) * 144;
                    B1 = W + ((size_t)r1 * nb + sb0 + b) * 144;
                    h0 = *(const uint4 *)B0;
                    h1 = *(const uint4 *)B1;
                }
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
            if (t == 0) {
                if (rcs && sb0 + ns == nb) {
                    float rb0 = __shfl_xor_sync(0x11111111u, ra0, 4);
                    float rb1 = __shfl_xor_sync(0x11111111u, ra1, 4);
                    if ((g & 1) == 0) {
                        if (i0 < N) {
                            float a = sb0 ? y[i0] + ra0 : ra0;
                            float b = sb0 ? y[i0 + 1] + rb0 : rb0;
                            int j = i0 % hd;
                            float c = rcs[j], s = rcs[j + 1];
                            y[i0] = fmaf(a, c, -(b * s));
                            y[i0 + 1] = fmaf(a, s, b * c);
                        }
                        if (i1 < N) {
                            float a = sb0 ? y[i1] + ra1 : ra1;
                            float b = sb0 ? y[i1 + 1] + rb1 : rb1;
                            int j = i1 % hd;
                            float c = rcs[j], s = rcs[j + 1];
                            y[i1] = fmaf(a, c, -(b * s));
                            y[i1 + 1] = fmaf(a, s, b * c);
                        }
                    }
                } else {
                    if (rg < G0) {
                        if (i0 < N0) y0[i0] += ra0;
                        if (i1 < N0) y0[i1] += ra1;
                    } else if (rg < G0 + G1) {
                        if (i0 < N1) y1[i0] += ra0;
                        if (i1 < N1) y1[i1] += ra1;
                    } else if (DIRECTV && ns == nb) {
                        if (i0 < N2) y2[i0] = ra0;
                        if (i1 < N2) y2[i1] = ra1;
                    } else {
                        if (i0 < N2) y2[i0] += ra0;
                        if (i1 < N2) y2[i1] += ra1;
                    }
                }
            }
        }
        __syncthreads();
    }
}

/* T x-columns against one weight read (packed layout).  The A operands (raw
 * quant words) and the per-sub-block scales of a 16-row group are fetched once
 * and reused for every column; only the B operand (that column's radix-16
 * digit table) and the accumulators differ, so the weight traffic of a T-token
 * prefill batch is that of a single token. */
#define T4_PAIR_T(p) do { \
    int sl0 = t4_scale(h0, 2 * (p)), sl1 = t4_scale(h1, 2 * (p)); \
    int sh0 = t4_scale(h0, 2 * (p) + 1), sh1 = t4_scale(h1, 2 * (p) + 1); \
    _Pragma("unroll") \
    for (int q = 0; q < T; q++) { \
        uint2 w0 = *(const uint2 *)(B0 + 512 * (p)); \
        uint2 w1 = *(const uint2 *)(B1 + 512 * (p)); \
        uint32_t al[4] = { w0.x & 0x0f0f0f0fu, w1.x & 0x0f0f0f0fu, \
                           w0.y & 0x0f0f0f0fu, w1.y & 0x0f0f0f0fu }; \
        uint32_t ah[4] = { w0.x & 0xf0f0f0f0u, w1.x & 0xf0f0f0f0u, \
                           w0.y & 0xf0f0f0f0u, w1.y & 0xf0f0f0f0u }; \
        uint2 bb = BT[((q * SEG + b) * 4 + (p)) * 32 + lane]; \
        int c[4]; \
        T4_IMMA(c, al, bb, zero); \
        acc[q][0] += sl0 * (c[0] + 16 * c[1]); \
        acc[q][1] += sl1 * (c[2] + 16 * c[3]); \
        T4_IMMA(c, ah, bb, zero); \
        acc[q][0] += sh0 * (c[0] + 16 * c[1]); \
        acc[q][1] += sh1 * (c[2] + 16 * c[3]); \
    } \
} while (0)

template<int SEG, int T>
__device__ __forceinline__ void t4_runT(const uint8_t *W, float *y, int N,
                                        const float *x, int K)
{
    __shared__ uint2 BT[T * SEG * 4 * 32];
    __shared__ float X[T * SEG * 8];
    __shared__ float M[T * SEG * 8];
    __shared__ float QS[T * SEG];
    __shared__ float XS[T * SEG];
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    int nw = (gridDim.x * blockDim.x) >> 5;
    int nb = K / 256;
    if ((((uintptr_t)W | (uintptr_t)x) & 15) != 0 || (blockDim.x & 31) != 0) {
        if (lane != 0)
            return;
        for (int c = 0; c < T; c++)
            for (int i = warp; i < N; i += nw)
                y[(size_t)c * N + i] = q4kr_row_dot(W, x + (size_t)c * K, i, nb);
        return;
    }
    int groups = (N + 15) / 16;
    if ((int)(blockIdx.x * (blockDim.x >> 5)) >= groups)
        return;
    float pw = t == 0 ? 1.0f : t == 1 ? 256.0f : t == 2 ? 65536.0f : 16777216.0f;
    int zero = 0;
    if (nb > SEG) {
        for (int lg = warp; lg < groups; lg += nw) {
            int i0 = lg * 16 + g, i1 = i0 + 8;
            for (int c = 0; c < T; c++) {
                float *yc = y + (size_t)c * N;
                if (t == 0 && i0 < N) yc[i0] = 0.0f;
                if (t == 0 && i1 < N) yc[i1] = 0.0f;
            }
        }
        __syncthreads();
    }
    for (int sb0 = 0; sb0 < nb; sb0 += SEG) {
        int ns = nb - sb0 < SEG ? nb - sb0 : SEG;
        for (int j = threadIdx.x; j < T * ns * 8; j += blockDim.x) {
            int c = j / (ns * 8), jj = j - c * ns * 8;
            const float4 *p = (const float4 *)(x + (size_t)c * K +
                                               sb0 * 256 + jj * 32);
            float s = 0.0f, m = 0.0f;
            for (int i = 0; i < 8; i++) {
                float4 v = p[i];
                s += (v.x + v.y) + (v.z + v.w);
                m = fmaxf(fmaxf(m, fmaxf(fabsf(v.x), fabsf(v.y))),
                          fmaxf(fabsf(v.z), fabsf(v.w)));
            }
            X[c * SEG * 8 + jj] = s;
            M[c * SEG * 8 + jj] = m;
        }
        __syncthreads();
        for (int e = threadIdx.x; e < T * ns; e += blockDim.x) {
            int c = e / ns, b = e - c * ns;
            float m = 0.0f;
            for (int i = 0; i < 8; i++)
                m = fmaxf(m, M[c * SEG * 8 + b * 8 + i]);
            QS[c * SEG + b] = m > 0.0f ? T4_LIM / m : 0.0f;
            XS[c * SEG + b] = m / T4_LIM;
        }
        __syncthreads();
        for (int e = threadIdx.x; e < T * ns * 16; e += blockDim.x) {
            int c = e / (ns * 16), ee = e - c * ns * 16;
            int b = ee >> 4, p = (ee >> 2) & 3, tt = ee & 3;
            float qs = QS[c * SEG + b];
            const float *xl = x + (size_t)c * K + sb0 * 256 + b * 256 +
                              (2 * p) * 32 + 8 * tt;
            const float *xh = xl + 32;
            uint32_t ev[8], od[8];
            for (int i = 0; i < 8; i++) {
                uint32_t l = ((uint32_t)__float2int_rn(xl[i] * qs) + 0x88888888u) ^ 0x88888888u;
                uint32_t h = ((uint32_t)__float2int_rn(xh[i] * qs) + 0x88888888u) ^ 0x88888888u;
                ev[i] = (l & 0x0f0f0f0fu) | ((h << 4) & 0xf0f0f0f0u);
                od[i] = ((l >> 4) & 0x0f0f0f0fu) | (h & 0xf0f0f0f0u);
            }
            for (int n = 0; n < 8; n++) {
                const uint32_t *v = (n & 1) ? od : ev;
                uint32_t sel = (uint32_t)(n >> 1) | ((uint32_t)(4 + (n >> 1)) << 4);
                uint32_t b0 = __byte_perm(__byte_perm(v[0], v[1], sel),
                                          __byte_perm(v[2], v[3], sel), 0x5410u);
                uint32_t b1 = __byte_perm(__byte_perm(v[4], v[5], sel),
                                          __byte_perm(v[6], v[7], sel), 0x5410u);
                BT[((c * SEG + b) * 4 + p) * 32 + n * 4 + tt] = make_uint2(b0, b1);
            }
        }
        __syncthreads();
        for (int lg = warp; lg < groups; lg += nw) {
            int i0 = lg * 16 + g, i1 = i0 + 8;
            float ra[T][2];
            for (int c = 0; c < T; c++)
                ra[c][0] = ra[c][1] = 0.0f;
            for (int b = 0; b < ns; b++) {
                const uint8_t *G = W + ((size_t)lg * nb + sb0 + b) * 2304;
                uint4 h0 = *((const uint4 *)G + g);
                uint4 h1 = *((const uint4 *)G + g + 8);
                const uint8_t *B0 = G + 256 + lane * 8;
                const uint8_t *B1 = B0 + 256;
                int acc[T][2];
                            for (int c = 0; c < T; c++)
                    acc[c][0] = acc[c][1] = 0;
                T4_PAIR_T(0);
                T4_PAIR_T(1);
                T4_PAIR_T(2);
                T4_PAIR_T(3);
                float d0 = qk_h2f_hw(h0.x & 0xffffu);
                float dm0 = qk_h2f_hw(h0.x >> 16);
                float d1 = qk_h2f_hw(h1.x & 0xffffu);
                float dm1 = qk_h2f_hw(h1.x >> 16);
                float n00 = t4_min(h0, t, 0), n01 = t4_min(h0, t, 1);
                float n10 = t4_min(h1, t, 0), n11 = t4_min(h1, t, 1);
                            for (int c = 0; c < T; c++) {
                    float xa = X[c * SEG * 8 + b * 8 + 2 * t];
                    float xb = X[c * SEG * 8 + b * 8 + 2 * t + 1];
                    float sc = XS[c * SEG + b] * pw;
                    ra[c][0] += d0 * (sc * (float)acc[c][0]) -
                                dm0 * (n00 * xa + n01 * xb);
                    ra[c][1] += d1 * (sc * (float)acc[c][1]) -
                                dm1 * (n10 * xa + n11 * xb);
                }
            }
                    for (int c = 0; c < T; c++) {
                float a0 = ra[c][0], a1 = ra[c][1];
                a0 += __shfl_xor_sync(0xffffffffu, a0, 1);
                a0 += __shfl_xor_sync(0xffffffffu, a0, 2);
                a1 += __shfl_xor_sync(0xffffffffu, a1, 1);
                a1 += __shfl_xor_sync(0xffffffffu, a1, 2);
                if (t == 0) {
                    float *yc = y + (size_t)c * N;
                    if (ns == nb) {
                        if (i0 < N) yc[i0] = a0;
                        if (i1 < N) yc[i1] = a1;
                    } else {
                        if (i0 < N) yc[i0] += a0;
                        if (i1 < N) yc[i1] += a1;
                    }
                }
            }
        }
        __syncthreads();
    }
}

/* 2 tokens per IMMA (opt-in int16 activations, LLM_Q4K_I16): the 8 B
 * columns carry 4 balanced radix-16 digits of token 2q (columns 0..3) and
 * of token 2q+1 (columns 4..7), so x is quantized to int16 per 256
 * super-block instead of int32.  Halves BT and the IMMA count of t4_runT,
 * halves the live accumulators, and the cross-lane reduction drops to one
 * shfl_xor 1: lanes t=0,1 hold token 2q (digit pairs 0,1), t=2,3 token
 * 2q+1.  Quantization error is ~2^-15 of the super-block max instead of
 * ~2^-31, so this stays outside the 1e-5 batch==incr parity contract. */
#define T2_LIM 30000.0f          /* 4 balanced digits reach 0x7777 = 30583 */

#define T2_PAIR(p) do { \
    uint2 w0 = *(const uint2 *)(B0 + 512 * (p)); \
    uint2 w1 = *(const uint2 *)(B1 + 512 * (p)); \
    uint32_t al[4] = { w0.x & 0x0f0f0f0fu, w1.x & 0x0f0f0f0fu, \
                       w0.y & 0x0f0f0f0fu, w1.y & 0x0f0f0f0fu }; \
    uint32_t ah[4] = { w0.x & 0xf0f0f0f0u, w1.x & 0xf0f0f0f0u, \
                       w0.y & 0xf0f0f0f0u, w1.y & 0xf0f0f0f0u }; \
    uint2 bb = BT[((q * SEG + b) * 4 + (p)) * 32 + lane]; \
    int c[4]; \
    T4_IMMA(c, al, bb, zero); \
    acc[0] += t4_scale(h0, 2 * (p)) * (c[0] + 16 * c[1]); \
    acc[1] += t4_scale(h1, 2 * (p)) * (c[2] + 16 * c[3]); \
    T4_IMMA(c, ah, bb, zero); \
    acc[0] += t4_scale(h0, 2 * (p) + 1) * (c[0] + 16 * c[1]); \
    acc[1] += t4_scale(h1, 2 * (p) + 1) * (c[2] + 16 * c[3]); \
} while (0)

template<int SEG, int T>
__device__ __forceinline__ void t4_runT2(const uint8_t *W, float *y, int N,
                                         const float *x, int K)
{
    __shared__ uint2 BT[(T / 2) * SEG * 4 * 32];
    __shared__ float X[T * SEG * 8];
    __shared__ float M[T * SEG * 8];
    __shared__ float QS[T * SEG];
    __shared__ float XS[T * SEG];
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    int nw = (gridDim.x * blockDim.x) >> 5;
    int nb = K / 256;
    if ((((uintptr_t)W | (uintptr_t)x) & 15) != 0 || (blockDim.x & 31) != 0) {
        if (lane != 0)
            return;
        for (int c = 0; c < T; c++)
            for (int i = warp; i < N; i += nw)
                y[(size_t)c * N + i] = q4kr_row_dot(W, x + (size_t)c * K, i, nb);
        return;
    }
    int groups = (N + 15) / 16;
    if ((int)(blockIdx.x * (blockDim.x >> 5)) >= groups)
        return;
    float pw = (t & 1) ? 256.0f : 1.0f;
    int zero = 0;
    for (int sb0 = 0; sb0 < nb; sb0 += SEG) {
        int ns = nb - sb0 < SEG ? nb - sb0 : SEG;
        for (int j = threadIdx.x; j < T * ns * 8; j += blockDim.x) {
            int c = j / (ns * 8), jj = j - c * ns * 8;
            const float4 *p = (const float4 *)(x + (size_t)c * K +
                                               sb0 * 256 + jj * 32);
            float s = 0.0f, m = 0.0f;
            for (int i = 0; i < 8; i++) {
                float4 v = p[i];
                s += (v.x + v.y) + (v.z + v.w);
                m = fmaxf(fmaxf(m, fmaxf(fabsf(v.x), fabsf(v.y))),
                          fmaxf(fabsf(v.z), fabsf(v.w)));
            }
            X[c * SEG * 8 + jj] = s;
            M[c * SEG * 8 + jj] = m;
        }
        __syncthreads();
        for (int e = threadIdx.x; e < T * ns; e += blockDim.x) {
            int c = e / ns, b = e - c * ns;
            float m = 0.0f;
            for (int i = 0; i < 8; i++)
                m = fmaxf(m, M[c * SEG * 8 + b * 8 + i]);
            QS[c * SEG + b] = m > 0.0f ? T2_LIM / m : 0.0f;
            XS[c * SEG + b] = m / T2_LIM;
        }
        __syncthreads();
        for (int e = threadIdx.x; e < (T / 2) * ns * 16; e += blockDim.x) {
            int q = e / (ns * 16), ee = e - q * ns * 16;
            int b = ee >> 4, p = (ee >> 2) & 3, tt = ee & 3;
            float qs0 = QS[(2 * q) * SEG + b];
            float qs1 = QS[(2 * q + 1) * SEG + b];
            const float *xl0 = x + (size_t)(2 * q) * K + sb0 * 256 +
                               b * 256 + (2 * p) * 32 + 8 * tt;
            const float *xl1 = xl0 + K;
            /* byte k of ev/od: digit 2k / 2k+1 of the low-nibble weight's
             * x (low nibble) and the high-nibble weight's x (high nibble);
             * only the low 2 bytes of each word carry the 4 digits */
            uint32_t ev0[8], od0[8], ev1[8], od1[8];
            for (int i = 0; i < 8; i++) {
                uint32_t l0 = ((uint32_t)__float2int_rn(xl0[i] * qs0) + 0x8888u) ^ 0x8888u;
                uint32_t h0 = ((uint32_t)__float2int_rn(xl0[i + 32] * qs0) + 0x8888u) ^ 0x8888u;
                uint32_t l1 = ((uint32_t)__float2int_rn(xl1[i] * qs1) + 0x8888u) ^ 0x8888u;
                uint32_t h1 = ((uint32_t)__float2int_rn(xl1[i + 32] * qs1) + 0x8888u) ^ 0x8888u;
                ev0[i] = (l0 & 0x0f0fu) | ((h0 << 4) & 0xf0f0u);
                od0[i] = ((l0 >> 4) & 0x0f0fu) | (h0 & 0xf0f0u);
                ev1[i] = (l1 & 0x0f0fu) | ((h1 << 4) & 0xf0f0u);
                od1[i] = ((l1 >> 4) & 0x0f0fu) | (h1 & 0xf0f0u);
            }
            for (int n = 0; n < 8; n++) {
                const uint32_t *v = (n & 1) ? ((n >> 2) ? od1 : od0)
                                            : ((n >> 2) ? ev1 : ev0);
                uint32_t by = (uint32_t)((n >> 1) & 1);
                uint32_t sel = by | ((4 + by) << 4);
                uint32_t b0 = __byte_perm(__byte_perm(v[0], v[1], sel),
                                          __byte_perm(v[2], v[3], sel), 0x5410u);
                uint32_t b1 = __byte_perm(__byte_perm(v[4], v[5], sel),
                                          __byte_perm(v[6], v[7], sel), 0x5410u);
                BT[((q * SEG + b) * 4 + p) * 32 + n * 4 + tt] = make_uint2(b0, b1);
            }
        }
        __syncthreads();
        for (int lg = warp; lg < groups; lg += nw) {
            int i0 = lg * 16 + g, i1 = i0 + 8;
            float ra[T / 2][2];
            for (int q = 0; q < T / 2; q++)
                ra[q][0] = ra[q][1] = 0.0f;
            for (int b = 0; b < ns; b++) {
                const uint8_t *G = W + ((size_t)lg * nb + sb0 + b) * 2304;
                uint4 h0 = *((const uint4 *)G + g);
                uint4 h1 = *((const uint4 *)G + g + 8);
                const uint8_t *B0 = G + 256 + lane * 8;
                const uint8_t *B1 = B0 + 256;
                float d0 = qk_h2f_hw(h0.x & 0xffffu);
                float dm0 = qk_h2f_hw(h0.x >> 16);
                float d1 = qk_h2f_hw(h1.x & 0xffffu);
                float dm1 = qk_h2f_hw(h1.x >> 16);
                for (int q = 0; q < T / 2; q++) {
                    int acc[2] = { 0, 0 };
                    T2_PAIR(0);
                    T2_PAIR(1);
                    T2_PAIR(2);
                    T2_PAIR(3);
                    /* this lane's token of the pair; u picks its digit pair
                     * (C cols 2t,2t+1 = digit pair u of that token's 4) and
                     * its min-correction quarter (sub-blocks 4u..4u+3); the
                     * shfl_xor 1 sums the two digit pairs of each token */
                    int tok = 2 * q + (t >> 1), u = t & 1;
                    float mt0 = 0.0f, mt1 = 0.0f;
                    for (int j = 4 * u; j < 4 * u + 4; j++) {
                        float xs = X[tok * SEG * 8 + b * 8 + j];
                        mt0 += t4_min(h0, j >> 1, j & 1) * xs;
                        mt1 += t4_min(h1, j >> 1, j & 1) * xs;
                    }
                    float sc = XS[tok * SEG + b] * pw;
                    ra[q][0] += d0 * (sc * (float)acc[0]) - dm0 * mt0;
                    ra[q][1] += d1 * (sc * (float)acc[1]) - dm1 * mt1;
                }
            }
            for (int q = 0; q < T / 2; q++) {
                float a0 = ra[q][0], a1 = ra[q][1];
                a0 += __shfl_xor_sync(0xffffffffu, a0, 1);
                a1 += __shfl_xor_sync(0xffffffffu, a1, 1);
                if ((t & 1) == 0) {
                    float *yc = y + (size_t)(2 * q + (t >> 1)) * N;
                    if (i0 < N)
                        yc[i0] = sb0 ? yc[i0] + a0 : a0;
                    if (i1 < N)
                        yc[i1] = sb0 ? yc[i1] + a1 : a1;
                }
            }
        }
        __syncthreads();
    }
}

extern "C" {

#ifdef KUDACC_PORTABLE
/* Portable scalar path for device compilers without tensor-core lowering
 * (kudacc defines KUDACC_PORTABLE): one thread per row, grid-stride, using
 * the same q4k_row_dot dequant-dot as the mma path's alignment fallback.
 * The mma wrappers below stay the nvcc fast path. */
// v3d_grid_stride
__global__ void q4k_gemv(const uint8_t *W, const float *x, float *y,
                         int N, int K)
{
    int nb = K / 256;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N;
         i += gridDim.x * blockDim.x)
        y[i] = q4k_row_dot(W + (size_t)i * nb * 144, x, nb);
}
#else

__global__ void q4k_gemv(const uint8_t *W, const float *x, float *y,
                         int N, int K)
{
    t4_run<32, 0>(W, y, N, NULL, NULL, 0, NULL, NULL, 0, x, K, 0, NULL, 0);
}

__global__ void q4k_gemv3(const uint8_t *W0, float *y0, int N0,
                          const uint8_t *W1, float *y1, int N1,
                          const uint8_t *W2, float *y2, int N2,
                          const float *x, int K)
{
    t4_run<32, 0>(W0, y0, N0, W1, y1, N1, W2, y2, N2, x, K, 0, NULL, 0);
}

/* Upload-time layout: [16-row group][super-block][16 headers][4 pairs of
 * 256-byte lane arrays].  Both quant loads then cover 256 consecutive bytes
 * per warp instead of 16 independent 32-byte row segments. */
__global__ void q4k_gemvr(const uint8_t *W, const float *x, float *y,
                          int N, int K)
{
    t4_run<32, 1>(W, y, N, NULL, NULL, 0, NULL, NULL, 0, x, K, 1, NULL, 0);
}

__global__ void q4k_gemv3r(const uint8_t *W0, float *y0, int N0,
                           const uint8_t *W1, float *y1, int N1,
                           const uint8_t *W2, float *y2, int N2,
                           const float *x, int K)
{
    t4_run<32, 1>(W0, y0, N0, W1, y1, N1, W2, y2, N2, x, K, 1, NULL, 0);
}

__global__ void q4k_gemv3r_rope(const uint8_t *W0, float *y0, int N0,
                                const uint8_t *W1, float *y1, int N1,
                                const uint8_t *W2, float *y2, int N2,
                                const float *x, int K,
                                const float *cs, int hd)
{
    t4_run<16, 1>(W0, y0, N0, W1, y1, N1, W2, y2, N2, x, K, 1, cs, hd);
}

/* Batched prefill: x holds T columns of K floats, y receives T columns of N. */
__global__ void q4k_gemv2r(const uint8_t *W, const float *x, float *y,
                           int N, int K)
{
    t4_runT<16, 2>(W, y, N, x, K);
}

__global__ void q4k_gemvc3r(const uint8_t *W, const float *x, float *y,
                            int N, int K)
{
    t4_runT<10, 3>(W, y, N, x, K);
}

__global__ void q4k_gemvc6r(const uint8_t *W, const float *x, float *y,
                            int N, int K)
{
    t4_runT<5, 6>(W, y, N, x, K);
}

__global__ void q4k_gemvc7r(const uint8_t *W, const float *x, float *y,
                            int N, int K)
{
    t4_runT<5, 7>(W, y, N, x, K);
}

__global__ void q4k_gemvc8r(const uint8_t *W, const float *x, float *y,
                            int N, int K)
{
    t4_runT<4, 8>(W, y, N, x, K);
}

/* Opt-in int16-activation prefill (LLM_Q4K_I16): 2 tokens per IMMA, half
 * the BT/registers of q4k_gemvc8r (24 warps/SM on sm_87). */
__global__ void q4k_gemvc8r2(const uint8_t *W, const float *x, float *y,
                             int N, int K)
{
    t4_runT2<4, 8>(W, y, N, x, K);
}

#endif /* KUDACC_PORTABLE */

#endif

#ifdef __cplusplus
}
#endif
