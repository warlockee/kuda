// Modified in KUDA-Volta: use warp shuffles and DP4A for pre-Ampere GPUs.
/*
 * q6k_gemv.cu - y = W * x with W in ggml Q6_K blocks, row-major [N, K].
 * K must be a multiple of 256.  Super-blocks (210 B = 256 weights) are
 * dequantized on the fly into the dot product, no per-thread scratch.
 *
 * GPU: the 8-bit integer tensor-core op (IMMA.16832), same shape as
 * q4k_gemv.  A warp owns 16 rows.  The 210-byte stride leaves blocks only
 * 2-byte aligned, so they are read as aligned 32-bit words and realigned
 * with one funnel shift per word.  Per 32-weight slot the 6-bit codes of 4
 * weights are merged into one word (one code per byte) and used as the u8 A
 * operand; x is quantized per super-block to 32-bit fixed point and split
 * into 4 balanced radix-256 digits per 16-weight scale group, the two groups
 * of a slot taking B columns 0..3 and 4..7.  Products are scaled by the int8
 * group scales in integer arithmetic.  The -32 code bias is the dot of the
 * 16 scale bytes with the 16-float sums of x: one more (s8 x s8) op per
 * super-block.  Tables are built per SEG super-blocks in shared memory.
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

__device__ static inline float q6k_row_dot(const uint8_t *row, const float *x,
                                           int nb)
{
#ifdef KUDACC_PORTABLE
    float acc = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + (size_t)b * 210;
        float d = qk_h2f(qk_rd16(blk + 208));
        const float *xb = x + (size_t)b * 256;
        for (int n = 0; n < 256; n += 128) {
            const uint8_t *ql = blk + n / 2;
            const uint8_t *qh = blk + 128 + n / 4;
            const int8_t *sc = (const int8_t *)(blk + 192) + n / 16;
            for (int is = 0; is < 2; is++) {
                float s0 = d * (float)sc[is];
                float s1 = d * (float)sc[is + 2];
                float s2 = d * (float)sc[is + 4];
                float s3 = d * (float)sc[is + 6];
                const uint8_t *ql0 = ql + is * 16;
                const uint8_t *ql1 = ql0 + 32;
                const uint8_t *qhp = qh + is * 16;
                const float *x0 = xb + n + is * 16;
                for (int l = 0; l < 16; l++) {
                    uint8_t b0 = ql0[l], b1 = ql1[l], bh = qhp[l];
                    int q0 = ((int)(b0 & 0xFu) | (((int)(bh)      & 3) << 4)) - 32;
                    int q1 = ((int)(b1 & 0xFu) | (((int)(bh >> 2) & 3) << 4)) - 32;
                    int q2 = ((int)(b0 >> 4)   | (((int)(bh >> 4) & 3) << 4)) - 32;
                    int q3 = ((int)(b1 >> 4)   | (((int)(bh >> 6) & 3) << 4)) - 32;
                    acc += (s0 * (float)q0) * x0[l]
                         + (s1 * (float)q1) * x0[l + 32]
                         + (s2 * (float)q2) * x0[l + 64]
                         + (s3 * (float)q3) * x0[l + 96];
                }
            }
        }
    }
    return acc;
#else
    float acc = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + b * 210;
        float d = qk_h2f(qk_rd16(blk + 208));
        const float *xb = x + b * 256;
        for (int n = 0; n < 256; n += 128) {
            const uint8_t *ql = blk + n / 2;
            const uint8_t *qh = blk + 128 + n / 4;
            const int8_t *sc = (const int8_t *)(blk + 192) + n / 16;
            for (int l = 0; l < 32; l++) {
                int is = l / 16;
                float dot = (float)sc[is]     * (float)qk_q6q(ql, qh, l, 0) * xb[n + l]
                          + (float)sc[is + 2] * (float)qk_q6q(ql, qh, l, 1) * xb[n + l + 32]
                          + (float)sc[is + 4] * (float)qk_q6q(ql, qh, l, 2) * xb[n + l + 64]
                          + (float)sc[is + 6] * (float)qk_q6q(ql, qh, l, 3) * xb[n + l + 96];
                acc += d * dot;
            }
        }
    }
    return acc;
#endif
}

#if defined(KUDACC_PORTABLE) && !defined(KUDACC_RV)
/* Word-load twin over the 212-byte padded layout (q6k_repack_pad appends 2
 * zero bytes per 210-byte block): 212 = 4*53, so every block stays 4-byte
 * aligned on a 4-aligned row base and ql/qh/scales/d load as whole uint32
 * words -- no funnel realignment (the 210-stride word-load attempt regressed
 * because the runtime shift forced extra w[q+1] loads).  One runtime-bound
 * loop walks 4-weight quads (one word each of ql0/ql1/qh), so only three
 * quant words are live at a time (unrolled word-dot bodies spill to TMU
 * scratch on V3D).  Math matches q6k_row_dot: quad step k is lane l = t*4+k
 * of the (n, is) 16-lane group. */
__device__ static inline float q6k_quad_dot(uint32_t a0, uint32_t a1,
                                            uint32_t h,
                                            float s0, float s1,
                                            float s2, float s3,
                                            const float *x0)
{
    float acc = 0.0f;
    for (int k = 0; k < 4; k++) {
        uint32_t b0 = (a0 >> (8 * k)) & 0xffu;
        uint32_t b1 = (a1 >> (8 * k)) & 0xffu;
        uint32_t bh = (h >> (8 * k)) & 0xffu;
        int q0 = (int)((b0 & 0xFu) | ((bh       & 3u) << 4)) - 32;
        int q1 = (int)((b1 & 0xFu) | (((bh >> 2) & 3u) << 4)) - 32;
        int q2 = (int)((b0 >> 4)   | (((bh >> 4) & 3u) << 4)) - 32;
        int q3 = (int)((b1 >> 4)   | (((bh >> 6) & 3u) << 4)) - 32;
        acc += (s0 * (float)q0) * x0[k]
             + (s1 * (float)q1) * x0[k + 32]
             + (s2 * (float)q2) * x0[k + 64]
             + (s3 * (float)q3) * x0[k + 96];
    }
    return acc;
}

/* signed scale byte from a word: the kudacc V3D path drops the (int8_t)
 * narrowing-cast sign extension (device probe: unsigned-scale fault model
 * reproduces the wrong dot exactly), so sign-extend arithmetically */
__device__ static inline float q6k_sc_w(uint32_t w, int idx)
{
    int v = (int)((w >> (8 * idx)) & 0xffu);
    return (float)(v - ((v & 0x80) << 1));
}

__device__ static inline float q6k_row_dot_w(const uint8_t *row, const float *x,
                                             int nb)
{
    float acc = 0.0f;
    float d = 0.0f, s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int g = 0; g < nb * 16; g++) {
        int b = g >> 4, r = g & 15;
        int n = (r >> 3) * 128, is = (r >> 2) & 1, t = r & 3;
        const uint8_t *blk = row + (size_t)b * 212;
        if (t == 0) {
            if (r == 0)
                d = qk_h2f((uint16_t)(*(const uint32_t *)(blk + 208) & 0xffffu));
            /* sc[is], sc[is+2] live in the first scale word, sc[is+4],
             * sc[is+6] in the second (both 4-aligned: 192 + n/16) */
            uint32_t sa = *(const uint32_t *)(blk + 192 + n / 16);
            uint32_t sb = *(const uint32_t *)(blk + 196 + n / 16);
            s0 = d * q6k_sc_w(sa, is);
            s1 = d * q6k_sc_w(sa, is + 2);
            s2 = d * q6k_sc_w(sb, is);
            s3 = d * q6k_sc_w(sb, is + 2);
        }
        const uint8_t *ql0 = blk + n / 2 + is * 16 + t * 4;
        uint32_t a0 = *(const uint32_t *)ql0;
        uint32_t a1 = *(const uint32_t *)(ql0 + 32);
        uint32_t h  = *(const uint32_t *)(blk + 128 + n / 4 + is * 16 + t * 4);
        const float *x0 = x + (size_t)b * 256 + n + is * 16 + t * 4;
        acc += q6k_quad_dot(a0, a1, h, s0, s1, s2, s3, x0);
    }
    return acc;
}
#endif

__device__ static inline float q6kr_row_dot(const uint8_t *W, const float *x,
                                            int row, int nb)
{
    int rg = row >> 4, gr = row & 15;
    float acc = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *G = W + ((size_t)rg * nb + b) * 3360;
        float d = qk_h2f(qk_rd16(G + 256 + gr * 2));
        const float *xb = x + b * 256;
        for (int n = 0; n < 256; n += 128) {
            int nh = n / 128;
            const int8_t *sc = (const int8_t *)(G + gr * 16) + nh * 8;
            for (int l = 0; l < 32; l++) {
                int is = l / 16;
                float dot = (float)sc[is]     * (float)qk_q6qr(G, gr, nh, l, 0) * xb[n + l]
                          + (float)sc[is + 2] * (float)qk_q6qr(G, gr, nh, l, 1) * xb[n + l + 32]
                          + (float)sc[is + 4] * (float)qk_q6qr(G, gr, nh, l, 2) * xb[n + l + 64]
                          + (float)sc[is + 6] * (float)qk_q6qr(G, gr, nh, l, 3) * xb[n + l + 96];
                acc += d * dot;
            }
        }
    }
    return acc;
}

#ifdef KUDA_SIM
/* scalar reference over the 212-byte padded layout (same FP order as the
 * non-portable q6k_row_dot, block stride 212) */
__device__ static inline float q6k_row_dot_pad(const uint8_t *row,
                                               const float *x, int nb)
{
    float acc = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + (size_t)b * 212;
        float d = qk_h2f(qk_rd16(blk + 208));
        const float *xb = x + (size_t)b * 256;
        for (int n = 0; n < 256; n += 128) {
            const uint8_t *ql = blk + n / 2;
            const uint8_t *qh = blk + 128 + n / 4;
            const int8_t *sc = (const int8_t *)(blk + 192) + n / 16;
            for (int l = 0; l < 32; l++) {
                int is = l / 16;
                float dot = (float)sc[is]     * (float)qk_q6q(ql, qh, l, 0) * xb[n + l]
                          + (float)sc[is + 2] * (float)qk_q6q(ql, qh, l, 1) * xb[n + l + 32]
                          + (float)sc[is + 4] * (float)qk_q6q(ql, qh, l, 2) * xb[n + l + 64]
                          + (float)sc[is + 6] * (float)qk_q6q(ql, qh, l, 3) * xb[n + l + 96];
                acc += d * dot;
            }
        }
    }
    return acc;
}

__global__ void q6k_gemv(const uint8_t *W, const float *x, float *y,
                         int N, int K)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int warp = tid >> 5, lane = tid & 31;
    int nw = (gridDim.x * blockDim.x) >> 5;
    int nb = K / 256;
    if (lane != 0)
        return;
    for (int i = warp; i < N; i += nw)
        y[i] = q6k_row_dot(W + (size_t)i * nb * 210, x, nb);
}

__global__ void q6k_gemvw(const uint8_t *W, const float *x, float *y,
                          int N, int K)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int warp = tid >> 5, lane = tid & 31;
    int nw = (gridDim.x * blockDim.x) >> 5;
    int nb = K / 256;
    if (lane != 0)
        return;
    for (int i = warp; i < N; i += nw)
        y[i] = q6k_row_dot_pad(W + (size_t)i * nb * 212, x, nb);
}

__global__ void q6k_gemvr(const uint8_t *W, const float *x, float *y,
                          int N, int K)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int warp = tid >> 5, lane = tid & 31;
    int nw = (gridDim.x * blockDim.x) >> 5;
    int nb = K / 256;
    if (lane != 0)
        return;
    for (int i = warp; i < N; i += nw)
        y[i] = q6kr_row_dot(W, x, i, nb);
}

__global__ void q6k_gemv3(const uint8_t *W0, float *y0, int N0,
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
        y0[i] = q6k_row_dot(W0 + (size_t)i * nb * 210, x, nb);
    for (int i = warp; i < N1; i += nw)
        y1[i] = q6k_row_dot(W1 + (size_t)i * nb * 210, x, nb);
    for (int i = warp; i < N2; i += nw)
        y2[i] = q6k_row_dot(W2 + (size_t)i * nb * 210, x, nb);
}

__global__ void q6k_gemv3r(const uint8_t *W0, float *y0, int N0,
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
        y0[i] = q6kr_row_dot(W0, x, i, nb);
    for (int i = warp; i < N1; i += nw)
        y1[i] = q6kr_row_dot(W1, x, i, nb);
    for (int i = warp; i < N2; i += nw)
        y2[i] = q6kr_row_dot(W2, x, i, nb);
}

__global__ void q6k_gemv2r(const uint8_t *W, const float *x, float *y,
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
            y[(size_t)c * N + i] = q6kr_row_dot(W, x + (size_t)c * K, i, nb);
}

__global__ void q6k_gemvc3r(const uint8_t *W, const float *x, float *y,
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
            y[(size_t)c * N + i] = q6kr_row_dot(W, x + (size_t)c * K, i, nb);
}

__global__ void q6k_gemvc6r(const uint8_t *W, const float *x, float *y,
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
            y[(size_t)c * N + i] = q6kr_row_dot(W, x + (size_t)c * K, i, nb);
}

__global__ void q6k_gemvc7r(const uint8_t *W, const float *x, float *y,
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
            y[(size_t)c * N + i] = q6kr_row_dot(W, x + (size_t)c * K, i, nb);
}

__global__ void q6k_gemvc8r(const uint8_t *W, const float *x, float *y,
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
            y[(size_t)c * N + i] = q6kr_row_dot(W, x + (size_t)c * K, i, nb);
}

float q6kr_row_dot_sim(const uint8_t *W, const float *x, int row, int nb)
{
    return q6kr_row_dot(W, x, row, nb);
}
#else
}
#define T6_LIM 2130706432.0f         /* 0x7f000000: |fixed point| bound */

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
#define T6_IMMA(c,a,b,z) kv::put(c, kv::mma<8>(a[0],a[1],a[2],a[3],(b).x,(b).y,z))
#define T6_IMMAS(c,a0,a1,b0,z) kv::put(c, kv::mma<8,true>(a0,a1,0,0,b0,0,z))
#else
#define T6_IMMA(c, a, b, z) asm volatile( \
    "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};" \
    : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3]) \
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b.x), "r"(b.y), "r"(z))
#define T6_IMMAS(c, a0, a1, b0, z) asm volatile( \
    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%7,%7}, {%6,%7}, {%7,%7,%7,%7};" \
    : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3]) \
    : "r"(a0), "r"(a1), "r"(b0), "r"(z))
#endif

/* aligned words + realign shift of a 2-byte aligned block */
struct t6_blk {
    const uint32_t *w;
    int sh;
};

__device__ static inline struct t6_blk t6_open(const uint8_t *blk)
{
    struct t6_blk r;
    int odd = (int)((uintptr_t)blk & 2);
    r.w = (const uint32_t *)(blk - odd);
    r.sh = odd * 8;
    return r;
}

/* logical words k and k+1 of the block */
__device__ static inline uint2 t6_w2(struct t6_blk r, int k)
{
    uint32_t a = r.w[k], b = r.w[k + 1], c = r.w[k + 2];
    if (!r.sh)
        return make_uint2(a, b);
    return make_uint2((a >> r.sh) | (b << (32 - r.sh)),
                      (b >> r.sh) | (c << (32 - r.sh)));
}

#define T6_M0F 0x0f0f0f0fu
#define T6_M3F 0x3f3f3f3fu
/* one 6-bit code per byte: low nibbles of q, bits 5:4 of each byte of h */
#define T6_U(q, h) ((((q) & km) | ((h) & ~km)) & T6_M3F)

/* int8 scale j = 8*nh + 2*s + is of a block; s constant, is per lane */
__device__ static inline int t6_sc(uint32_t word, int s, int is)
{
    int sh = 8 * ((2 * s) & 3) + 8 * is;
    return (int)(word << (24 - sh)) >> 24;
}

/* slot s (0..3) of half nh: one op per slot, both scale groups */
#define T6_UNIT(nh, s, QA0, QA1, HA, QS, HS) do { \
    uint32_t a[4] = { T6_U(QS(QA0.x), HS(HA0.x)), T6_U(QS(QA1.x), HS(HA1.x)), \
                      T6_U(QS(QA0.y), HS(HA0.y)), T6_U(QS(QA1.y), HS(HA1.y)) }; \
    uint2 bb = bp[(b * 8 + (nh) * 4 + (s)) * bst]; \
    int c[4]; \
    T6_IMMA(c, a, bb, zero); \
    int s0 = t6_sc((s) < 2 ? sc0.x : sc0.y, (s), is); \
    int s1 = t6_sc((s) < 2 ? sc1.x : sc1.y, (s), is); \
    lo0 += s0 * c[0]; hi0 += s0 * c[1]; \
    lo1 += s1 * c[2]; hi1 += s1 * c[3]; \
} while (0)

#define T6_ID(v) (v)
#define T6_R4(v) ((v) >> 4)
#define T6_L4(v) ((v) << 4)
#define T6_L2(v) ((v) << 2)
#define T6_R2(v) ((v) >> 2)

#define T6_HALF(nh) do { \
    uint2 QA0 = t6_w2(k0, (nh) * 16 + 2 * t), QB0 = t6_w2(k0, (nh) * 16 + 8 + 2 * t); \
    uint2 HA0 = t6_w2(k0, 32 + (nh) * 8 + 2 * t); \
    uint2 QA1 = t6_w2(k1, (nh) * 16 + 2 * t), QB1 = t6_w2(k1, (nh) * 16 + 8 + 2 * t); \
    uint2 HA1 = t6_w2(k1, 32 + (nh) * 8 + 2 * t); \
    uint2 sc0 = t6_w2(k0, 48 + (nh) * 2), sc1 = t6_w2(k1, 48 + (nh) * 2); \
    T6_UNIT(nh, 0, QA0, QA1, HA, T6_ID, T6_L4); \
    T6_UNIT(nh, 1, QB0, QB1, HA, T6_ID, T6_L2); \
    T6_UNIT(nh, 2, QA0, QA1, HA, T6_R4, T6_ID); \
    T6_UNIT(nh, 3, QB0, QB1, HA, T6_R4, T6_R2); \
} while (0)

#define T6_HALFR(nh) do { \
    const uint8_t *Q = G + 288 + (nh) * 1024 + lane * 8; \
    uint2 QA0 = *(const uint2 *)Q, QB0 = *(const uint2 *)(Q + 512); \
    uint2 QA1 = *(const uint2 *)(Q + 256), QB1 = *(const uint2 *)(Q + 768); \
    const uint8_t *H = G + 2336 + (nh) * 512 + lane * 8; \
    uint2 HA0 = *(const uint2 *)H, HA1 = *(const uint2 *)(H + 256); \
    uint2 sc0 = *(const uint2 *)(G + g * 16 + (nh) * 8); \
    uint2 sc1 = *(const uint2 *)(G + (g + 8) * 16 + (nh) * 8); \
    T6_UNIT(nh, 0, QA0, QA1, HA, T6_ID, T6_L4); \
    T6_UNIT(nh, 1, QB0, QB1, HA, T6_ID, T6_L2); \
    T6_UNIT(nh, 2, QA0, QA1, HA, T6_R4, T6_ID); \
    T6_UNIT(nh, 3, QB0, QB1, HA, T6_R4, T6_R2); \
} while (0)

/* T x-columns against one weight read (packed layout).  The A operands (the
 * merged 6-bit codes) and the int8 group scales are fetched once per 16-row
 * group and reused for every column; only the B operand (that column's
 * radix-256 digit table) and the accumulators differ. */
#define T6_UNIT_T(nh, s, QA0, QA1, HA, QS, HS) do { \
    uint32_t a[4] = { T6_U(QS(QA0.x), HS(HA0.x)), T6_U(QS(QA1.x), HS(HA1.x)), \
                      T6_U(QS(QA0.y), HS(HA0.y)), T6_U(QS(QA1.y), HS(HA1.y)) }; \
    int s0 = t6_sc((s) < 2 ? sc0.x : sc0.y, (s), is); \
    int s1 = t6_sc((s) < 2 ? sc1.x : sc1.y, (s), is); \
    for (int q = 0; q < T; q++) { \
        uint2 bb = bp0[q * bstride + (b * 8 + (nh) * 4 + (s)) * bst]; \
        int c[4]; \
        T6_IMMA(c, a, bb, zero); \
        lo[q][0] += s0 * c[0]; lo[q][1] += s0 * c[1]; \
        lo[q][2] += s1 * c[2]; lo[q][3] += s1 * c[3]; \
    } \
} while (0)

#define T6_HALFR_T(nh) do { \
    const uint8_t *Q = G + 288 + (nh) * 1024 + lane * 8; \
    uint2 QA0 = *(const uint2 *)Q, QB0 = *(const uint2 *)(Q + 512); \
    uint2 QA1 = *(const uint2 *)(Q + 256), QB1 = *(const uint2 *)(Q + 768); \
    const uint8_t *H = G + 2336 + (nh) * 512 + lane * 8; \
    uint2 HA0 = *(const uint2 *)H, HA1 = *(const uint2 *)(H + 256); \
    uint2 sc0 = *(const uint2 *)(G + g * 16 + (nh) * 8); \
    uint2 sc1 = *(const uint2 *)(G + (g + 8) * 16 + (nh) * 8); \
    T6_UNIT_T(nh, 0, QA0, QA1, HA, T6_ID, T6_L4); \
    T6_UNIT_T(nh, 1, QB0, QB1, HA, T6_ID, T6_L2); \
    T6_UNIT_T(nh, 2, QA0, QA1, HA, T6_R4, T6_ID); \
    T6_UNIT_T(nh, 3, QB0, QB1, HA, T6_R4, T6_R2); \
} while (0)

template<int SEG, int T>
__device__ __forceinline__ void t6_runT(const uint8_t *W, float *y, int N,
                                        const float *x, int K)
{
    __shared__ uint2 BT[T * (SEG * 8 * 16 + 1)];
    __shared__ uint32_t XB[T * SEG * 32];
    __shared__ float X[T * SEG * 16];
    __shared__ float M[T * SEG * 16];
    __shared__ float QF[T * SEG], XS[T * SEG], QX[T * SEG], XX[T * SEG];
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    int nw = (gridDim.x * blockDim.x) >> 5;
    int nb = K / 256;
    if (((uintptr_t)x & 15) != 0 || ((uintptr_t)W & 1) != 0 ||
        (blockDim.x & 31) != 0) {
        if (lane != 0)
            return;
        for (int c = 0; c < T; c++)
            for (int i = warp; i < N; i += nw)
                y[(size_t)c * N + i] = q6kr_row_dot(W, x + (size_t)c * K, i, nb);
        return;
    }
    int groups = (N + 15) / 16;
    if ((int)(blockIdx.x * (blockDim.x >> 5)) >= groups)
        return;
    int is = t >> 1;
    float pw = (t & 1) ? 65536.0f : 1.0f;
    int zero = 0;
    uint32_t km = T6_M0F * (uint32_t)(nb > 0);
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
    int live = (g < 4) == (t < 2);
    int bstride = SEG * 8 * 16 + 1;
    const uint2 *bp0 = live ? BT + (is * 8 + (g & 3) * 2 + (t & 1))
                            : BT + SEG * 8 * 16;
    int bst = live ? 16 : 0;
    if (threadIdx.x == 0)
        for (int c = 0; c < T; c++)
            BT[c * bstride + SEG * 8 * 16] = make_uint2(0, 0);
    for (int sb0 = 0; sb0 < nb; sb0 += SEG) {
        int ns = nb - sb0 < SEG ? nb - sb0 : SEG;
        for (int j = threadIdx.x; j < T * ns * 16; j += blockDim.x) {
            int c = j / (ns * 16), jj = j - c * ns * 16;
            const float4 *p = (const float4 *)(x + (size_t)c * K +
                                               sb0 * 256 + jj * 16);
            float s = 0.0f, m = 0.0f;
            for (int i = 0; i < 4; i++) {
                float4 v = p[i];
                s += (v.x + v.y) + (v.z + v.w);
                m = fmaxf(fmaxf(m, fmaxf(fabsf(v.x), fabsf(v.y))),
                          fmaxf(fabsf(v.z), fabsf(v.w)));
            }
            X[c * SEG * 16 + jj] = s;
            M[c * SEG * 16 + jj] = m;
        }
        __syncthreads();
        for (int e = threadIdx.x; e < T * ns; e += blockDim.x) {
            int c = e / ns, b = e - c * ns;
            float m = 0.0f, mx = 0.0f;
            for (int i = 0; i < 16; i++) {
                m = fmaxf(m, M[c * SEG * 16 + b * 16 + i]);
                mx = fmaxf(mx, fabsf(X[c * SEG * 16 + b * 16 + i]));
            }
            QF[c * SEG + b] = m > 0.0f ? T6_LIM / m : 0.0f;
            XS[c * SEG + b] = m / T6_LIM;
            QX[c * SEG + b] = mx > 0.0f ? T6_LIM / mx : 0.0f;
            XX[c * SEG + b] = mx / T6_LIM;
        }
        __syncthreads();
        for (int e = threadIdx.x; e < T * ns * 32; e += blockDim.x) {
            int c = e / (ns * 32), ee = e - c * ns * 32;
            int b = ee >> 5, u = (ee >> 2) & 7, tt = ee & 3;
            float qs = QF[c * SEG + b];
            const float *xe = x + (size_t)c * K + sb0 * 256 + b * 256 +
                              (u >> 2) * 128 + (u & 3) * 32 + 8 * tt;
            uint32_t q[8];
            for (int i = 0; i < 8; i++)
                q[i] = ((uint32_t)__float2int_rn(xe[i] * qs) + 0x80808080u) ^ 0x80808080u;
            for (int dg = 0; dg < 4; dg++) {
                uint32_t sel = (uint32_t)dg | ((uint32_t)(4 + dg) << 4);
                uint32_t b0 = __byte_perm(__byte_perm(q[0], q[1], sel),
                                          __byte_perm(q[2], q[3], sel), 0x5410u);
                uint32_t b1 = __byte_perm(__byte_perm(q[4], q[5], sel),
                                          __byte_perm(q[6], q[7], sel), 0x5410u);
                BT[c * bstride + (b * 8 + u) * 16 + (tt >> 1) * 8 + dg * 2 +
                   (tt & 1)] = make_uint2(b0, b1);
            }
        }
        for (int e = threadIdx.x; e < T * ns * 32; e += blockDim.x) {
            int c = e / (ns * 32), ee = e - c * ns * 32;
            int b = ee >> 5, n = (ee >> 2) & 7, tt = ee & 3;
            uint32_t v = 0;
            if (n < 4) {
                float qx = QX[c * SEG + b];
                uint32_t q[4];
                for (int i = 0; i < 4; i++)
                    q[i] = ((uint32_t)__float2int_rn(
                                X[c * SEG * 16 + b * 16 + 4 * tt + i] * qx) +
                            0x80808080u) ^ 0x80808080u;
                uint32_t sel = (uint32_t)n | ((uint32_t)(4 + n) << 4);
                v = __byte_perm(__byte_perm(q[0], q[1], sel),
                                __byte_perm(q[2], q[3], sel), 0x5410u);
            }
            XB[c * SEG * 32 + ee] = v;
        }
        __syncthreads();
        for (int lg = warp; lg < groups; lg += nw) {
            int i0 = lg * 16 + g, i1 = i0 + 8;
            float ra[T][2];
            for (int c = 0; c < T; c++)
                ra[c][0] = ra[c][1] = 0.0f;
            for (int b = 0; b < ns; b++) {
                int lo[T][4];
                for (int c = 0; c < T; c++)
                    lo[c][0] = lo[c][1] = lo[c][2] = lo[c][3] = 0;
                const uint8_t *G = W + ((size_t)lg * nb + sb0 + b) * 3360;
                T6_HALFR_T(0);
                T6_HALFR_T(1);
                uint32_t sa0 = *(const uint32_t *)(G + g * 16 + 4 * t);
                uint32_t sa1 = *(const uint32_t *)(G + (g + 8) * 16 + 4 * t);
                float fd0 = qk_h2f_hw(qk_rd16(G + 256 + g * 2));
                float fd1 = qk_h2f_hw(qk_rd16(G + 256 + (g + 8) * 2));
                for (int c = 0; c < T; c++) {
                    int cc[4];
                    T6_IMMAS(cc, sa0, sa1, XB[c * SEG * 32 + b * 32 + lane], zero);
                    float xs = XS[c * SEG + b], xx = 32.0f * XX[c * SEG + b];
                    float f0 = xs * ((float)lo[c][0] + 256.0f * (float)lo[c][1]) -
                               xx * (float)(cc[0] + 256 * cc[1]);
                    float f1 = xs * ((float)lo[c][2] + 256.0f * (float)lo[c][3]) -
                               xx * (float)(cc[2] + 256 * cc[3]);
                    ra[c][0] += fd0 * (pw * f0);
                    ra[c][1] += fd1 * (pw * f1);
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

/* Up to three matrices against the same x in one launch (q/k/v, gate/up):
 * the digit tables are built once and the 16-row groups of the matrices are
 * simply concatenated.  Unused matrices have N = 0. */
template<int SEG>
__device__ __forceinline__ void t6_run_at(const uint8_t *W0, float *y0, int N0,
                                          const uint8_t *W1, float *y1, int N1,
                                          const uint8_t *W2, float *y2, int N2,
                                          const float *x, int K, int packed,
                                          int wbase)
{
    __shared__ uint2 BT[SEG * 8 * 16 + 1];
    __shared__ uint32_t XB[SEG * 32];
    __shared__ float X[SEG * 16];
    __shared__ float M[SEG * 16];
    __shared__ float QF[SEG], XS[SEG], QX[SEG], XX[SEG];
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int warp = (tid >> 5) - wbase, lane = tid & 31, g = lane >> 2, t = lane & 3;
    int nw = ((gridDim.x * blockDim.x) >> 5) - wbase;
    int nb = K / 256;
    if (((uintptr_t)x & 15) != 0 ||
        (((uintptr_t)W0 | (uintptr_t)W1 | (uintptr_t)W2) & 1) != 0 ||
        (blockDim.x & 31) != 0) {
        if (lane != 0)
            return;
        for (int i = warp; i < N0; i += nw)
            y0[i] = packed ? q6kr_row_dot(W0, x, i, nb) :
                             q6k_row_dot(W0 + (size_t)i * nb * 210, x, nb);
        for (int i = warp; i < N1; i += nw)
            y1[i] = packed ? q6kr_row_dot(W1, x, i, nb) :
                             q6k_row_dot(W1 + (size_t)i * nb * 210, x, nb);
        for (int i = warp; i < N2; i += nw)
            y2[i] = packed ? q6kr_row_dot(W2, x, i, nb) :
                             q6k_row_dot(W2 + (size_t)i * nb * 210, x, nb);
        return;
    }
    int G0 = (N0 + 15) / 16, G1 = (N1 + 15) / 16, G2 = (N2 + 15) / 16;
    int groups = G0 + G1 + G2;
    if ((int)(blockIdx.x * (blockDim.x >> 5)) - wbase >= groups)
        return;
    int is = t >> 1;
    float pw = (t & 1) ? 65536.0f : 1.0f;
    int zero = 0;
    uint32_t km = T6_M0F * (uint32_t)(nb > 0);
    /* digit-table slot of the lane: digit g of group 0 for t<2, digit g-4 of
     * group 1 for t>=2, the zero entry otherwise */
    int live = (g < 4) == (t < 2);
    const uint2 *bp = live ? BT + (is * 8 + (g & 3) * 2 + (t & 1)) : BT + SEG * 8 * 16;
    int bst = live ? 16 : 0;
    if (threadIdx.x == 0)
        BT[SEG * 8 * 16] = make_uint2(0, 0);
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
        for (int j = threadIdx.x; j < ns * 16; j += blockDim.x) {
            const float4 *p = (const float4 *)(xs0 + j * 16);
            float s = 0.0f, m = 0.0f;
            for (int i = 0; i < 4; i++) {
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
            float m = 0.0f, mx = 0.0f;
            for (int i = 0; i < 16; i++) {
                m = fmaxf(m, M[b * 16 + i]);
                mx = fmaxf(mx, fabsf(X[b * 16 + i]));
            }
            QF[b] = m > 0.0f ? T6_LIM / m : 0.0f;
            XS[b] = m / T6_LIM;
            QX[b] = mx > 0.0f ? T6_LIM / mx : 0.0f;
            XX[b] = mx / T6_LIM;
        }
        __syncthreads();
        /* x digits: one thread per (super-block, slot, 8 weights) */
        for (int e = threadIdx.x; e < ns * 32; e += blockDim.x) {
            int b = e >> 5, u = (e >> 2) & 7, tt = e & 3;
            float qs = QF[b];
            const float *xe = xs0 + b * 256 + (u >> 2) * 128 + (u & 3) * 32 + 8 * tt;
            uint32_t q[8];
            for (int i = 0; i < 8; i++)
                q[i] = ((uint32_t)__float2int_rn(xe[i] * qs) + 0x80808080u) ^ 0x80808080u;
            for (int dg = 0; dg < 4; dg++) {
                uint32_t sel = (uint32_t)dg | ((uint32_t)(4 + dg) << 4);
                uint32_t b0 = __byte_perm(__byte_perm(q[0], q[1], sel),
                                          __byte_perm(q[2], q[3], sel), 0x5410u);
                uint32_t b1 = __byte_perm(__byte_perm(q[4], q[5], sel),
                                          __byte_perm(q[6], q[7], sel), 0x5410u);
                BT[(b * 8 + u) * 16 + (tt >> 1) * 8 + dg * 2 + (tt & 1)] = make_uint2(b0, b1);
            }
        }
        /* digits of the 16-float sums: lane (digit, 4 sums) */
        for (int e = threadIdx.x; e < ns * 32; e += blockDim.x) {
            int b = e >> 5, n = (e >> 2) & 7, tt = e & 3;
            uint32_t v = 0;
            if (n < 4) {
                float qx = QX[b];
                uint32_t q[4];
                for (int i = 0; i < 4; i++)
                    q[i] = ((uint32_t)__float2int_rn(X[b * 16 + 4 * tt + i] * qx) +
                            0x80808080u) ^ 0x80808080u;
                uint32_t sel = (uint32_t)n | ((uint32_t)(4 + n) << 4);
                v = __byte_perm(__byte_perm(q[0], q[1], sel),
                                __byte_perm(q[2], q[3], sel), 0x5410u);
            }
            XB[e] = v;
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
            float ra0 = 0.0f, ra1 = 0.0f;
            for (int b = 0; b < ns; b++) {
                int lo0 = 0, hi0 = 0, lo1 = 0, hi1 = 0;
                uint32_t sa0, sa1, d0, d1;
                if (packed) {
                    const uint8_t *G = W + ((size_t)lg * nb + sb0 + b) * 3360;
                    T6_HALFR(0);
                    T6_HALFR(1);
                    sa0 = *(const uint32_t *)(G + g * 16 + 4 * t);
                    sa1 = *(const uint32_t *)(G + (g + 8) * 16 + 4 * t);
                    d0 = qk_rd16(G + 256 + g * 2);
                    d1 = qk_rd16(G + 256 + (g + 8) * 2);
                } else {
                    struct t6_blk k0 = t6_open(W + ((size_t)r0 * nb + sb0 + b) * 210);
                    struct t6_blk k1 = t6_open(W + ((size_t)r1 * nb + sb0 + b) * 210);
                    T6_HALF(0);
                    T6_HALF(1);
                    sa0 = t6_w2(k0, 48 + t).x;
                    sa1 = t6_w2(k1, 48 + t).x;
                    d0 = (k0.w[52] >> k0.sh) & 0xffffu;
                    d1 = (k1.w[52] >> k1.sh) & 0xffffu;
                }
                int cc[4];
                T6_IMMAS(cc, sa0, sa1, XB[b * 32 + lane], zero);
                float xs = XS[b], xx = 32.0f * XX[b];
                float f0 = xs * ((float)lo0 + 256.0f * (float)hi0) -
                           xx * (float)(cc[0] + 256 * cc[1]);
                float f1 = xs * ((float)lo1 + 256.0f * (float)hi1) -
                           xx * (float)(cc[2] + 256 * cc[3]);
                ra0 += qk_h2f_hw(d0) * (pw * f0);
                ra1 += qk_h2f_hw(d1) * (pw * f1);
            }
            ra0 += __shfl_xor_sync(0xffffffffu, ra0, 1);
            ra0 += __shfl_xor_sync(0xffffffffu, ra0, 2);
            ra1 += __shfl_xor_sync(0xffffffffu, ra1, 1);
            ra1 += __shfl_xor_sync(0xffffffffu, ra1, 2);
            if (t == 0) {
                if (i0 < N) y[i0] += ra0;
                if (i1 < N) y[i1] += ra1;
            }
        }
        __syncthreads();
    }
}

template<int SEG>
__device__ __forceinline__ void t6_run(const uint8_t *W0, float *y0, int N0,
                                       const uint8_t *W1, float *y1, int N1,
                                       const uint8_t *W2, float *y2, int N2,
                                       const float *x, int K, int packed)
{
    t6_run_at<SEG>(W0, y0, N0, W1, y1, N1, W2, y2, N2, x, K, packed, 0);
}

extern "C" {

#ifdef KUDACC_PORTABLE
/* Portable scalar path (kudacc): one thread per row, grid-stride, same
 * q6k_row_dot dequant-dot as the mma path's alignment fallback. */
// v3d_grid_stride
__global__ void q6k_gemv(const uint8_t *W, const float *x, float *y,
                         int N, int K)
{
    int nb = K / 256;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N;
         i += gridDim.x * blockDim.x)
        y[i] = q6k_row_dot(W + (size_t)i * nb * 210, x, nb);
}

#ifndef KUDACC_RV
/* 212-byte padded layout (engine q6k_repack_pad): aligned word loads */
// v3d_grid_stride
__global__ void q6k_gemvw(const uint8_t *W, const float *x, float *y,
                          int N, int K)
{
    int nb = K / 256;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N;
         i += gridDim.x * blockDim.x)
        y[i] = q6k_row_dot_w(W + (size_t)i * nb * 212, x, nb);
}
#endif
#else

__global__ void q6k_gemv(const uint8_t *W, const float *x, float *y,
                         int N, int K)
{
    t6_run<32>(W, y, N, NULL, NULL, 0, NULL, NULL, 0, x, K, 0);
}

__global__ void q6k_gemvr(const uint8_t *W, const float *x, float *y,
                          int N, int K)
{
    t6_run<32>(W, y, N, NULL, NULL, 0, NULL, NULL, 0, x, K, 1);
}

__global__ void q6k_gemv3(const uint8_t *W0, float *y0, int N0,
                          const uint8_t *W1, float *y1, int N1,
                          const uint8_t *W2, float *y2, int N2,
                          const float *x, int K)
{
    t6_run<32>(W0, y0, N0, W1, y1, N1, W2, y2, N2, x, K, 0);
}

__global__ void q6k_gemv3r(const uint8_t *W0, float *y0, int N0,
                           const uint8_t *W1, float *y1, int N1,
                           const uint8_t *W2, float *y2, int N2,
                           const float *x, int K)
{
    t6_run<32>(W0, y0, N0, W1, y1, N1, W2, y2, N2, x, K, 1);
}

/* Batched prefill: x holds T columns of K floats, y receives T columns of N. */
__global__ void q6k_gemv2r(const uint8_t *W, const float *x, float *y,
                           int N, int K)
{
    t6_runT<8, 2>(W, y, N, x, K);
}

__global__ void q6k_gemvc3r(const uint8_t *W, const float *x, float *y,
                            int N, int K)
{
    t6_runT<8, 3>(W, y, N, x, K);
}

__global__ void q6k_gemvc6r(const uint8_t *W, const float *x, float *y,
                            int N, int K)
{
    t6_runT<5, 6>(W, y, N, x, K);
}

__global__ void q6k_gemvc7r(const uint8_t *W, const float *x, float *y,
                            int N, int K)
{
    t6_runT<5, 7>(W, y, N, x, K);
}

__global__ void q6k_gemvc8r(const uint8_t *W, const float *x, float *y,
                            int N, int K)
{
    t6_runT<4, 8>(W, y, N, x, K);
}

#endif /* KUDACC_PORTABLE */

#endif

#ifdef __cplusplus
}
#endif

