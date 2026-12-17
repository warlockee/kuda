/*
 * add_rmsnorm.cu - residual add fused with the RMS norm that always follows
 * it in a pre-norm transformer block, for one row (decode):
 *     s = a + b;   y = gamma * s / sqrt(mean(s^2) + eps)
 * s may alias a or b (pass 2 reads s after the block barrier); y must not
 * alias s.  Launch one block (the kernel reduces over the block; further
 * blocks return at once).
 * add_rmsnorm_rows is the same operator for T rows in one launch, one block
 * per row (blockIdx.x is the row).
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

#ifdef KUDA_SIM
__global__ void add_rmsnorm(const float *a, const float *b, float *s,
                            const float *gamma, float *y, int cols, float eps)
{
    if (blockIdx.x != 0 || threadIdx.x != 0)
        return;
    float ss = 0.0f;
    for (int j = 0; j < cols; j++) {
        s[j] = a[j] + b[j];
        ss += s[j] * s[j];
    }
    float inv = 1.0f / sqrtf(ss / (float)cols + eps);
    for (int j = 0; j < cols; j++)
        y[j] = gamma[j] * s[j] * inv;
}

__global__ void add_rmsnorm_rows(const float *a, const float *b, float *s,
                                 const float *gamma, float *y, int cols,
                                 float eps)
{
    int row = blockIdx.x;
    if (threadIdx.x != 0)
        return;
    const float *pa = a + (size_t)row * cols, *pb = b + (size_t)row * cols;
    float *ps = s + (size_t)row * cols, *py = y + (size_t)row * cols;
    float ss = 0.0f;
    for (int j = 0; j < cols; j++) {
        ps[j] = pa[j] + pb[j];
        ss += ps[j] * ps[j];
    }
    float inv = 1.0f / sqrtf(ss / (float)cols + eps);
    for (int j = 0; j < cols; j++)
        py[j] = gamma[j] * ps[j] * inv;
}
#else
__global__ void add_rmsnorm(const float *a, const float *b, float *s,
                            const float *gamma, float *y, int cols, float eps)
{
    __shared__ float red[32];
    if (blockIdx.x != 0)
        return;
    int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    int vec = (cols & 3) == 0 &&
        (((uintptr_t)a | (uintptr_t)b | (uintptr_t)s | (uintptr_t)gamma |
          (uintptr_t)y) & 15) == 0;
    float ss = 0.0f;
    if (vec) {
        const float4 *a4 = (const float4 *)a, *b4 = (const float4 *)b;
        float4 *s4 = (float4 *)s;
        for (int j = tid; j < cols >> 2; j += blockDim.x) {
            float4 u = a4[j], v = b4[j];
            float4 w = make_float4(u.x + v.x, u.y + v.y, u.z + v.z, u.w + v.w);
            s4[j] = w;
            ss += w.x * w.x + w.y * w.y + w.z * w.z + w.w * w.w;
        }
    } else {
        for (int j = tid; j < cols; j += blockDim.x) {
            float w = a[j] + b[j];
            s[j] = w;
            ss += w * w;
        }
    }
    for (int o = 16; o; o >>= 1)
        ss += __shfl_down_sync(0xffffffffu, ss, o);
    if (lane == 0)
        red[wid] = ss;
    __syncthreads();
    int nw = (blockDim.x + 31) >> 5;
    float tot = 0.0f;
    for (int w = 0; w < nw; w++)
        tot += red[w];
    float inv = rsqrtf(tot / (float)cols + eps);
    if (vec) {
        const float4 *s4 = (const float4 *)s;
        const float4 *g4 = (const float4 *)gamma;
        float4 *y4 = (float4 *)y;
        for (int j = tid; j < cols >> 2; j += blockDim.x) {
            float4 w = s4[j], g = g4[j];
            y4[j] = make_float4(w.x * inv * g.x, w.y * inv * g.y,
                                w.z * inv * g.z, w.w * inv * g.w);
        }
    } else {
        for (int j = tid; j < cols; j += blockDim.x)
            y[j] = gamma[j] * s[j] * inv;
    }
}

/* T rows in one launch: one block per row, blockIdx.x is the row. */
__global__ void add_rmsnorm_rows(const float *a, const float *b, float *s,
                                 const float *gamma, float *y, int cols,
                                 float eps)
{
    __shared__ float red[32];
    int row = blockIdx.x;
    int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const float *pa = a + (size_t)row * cols, *pb = b + (size_t)row * cols;
    float *ps = s + (size_t)row * cols, *py = y + (size_t)row * cols;
    int vec = (cols & 3) == 0 &&
        (((uintptr_t)pa | (uintptr_t)pb | (uintptr_t)ps | (uintptr_t)gamma |
          (uintptr_t)py) & 15) == 0;
    float ss = 0.0f;
    if (vec) {
        const float4 *a4 = (const float4 *)pa, *b4 = (const float4 *)pb;
        float4 *s4 = (float4 *)ps;
        for (int j = tid; j < cols >> 2; j += blockDim.x) {
            float4 u = a4[j], v = b4[j];
            float4 w = make_float4(u.x + v.x, u.y + v.y, u.z + v.z, u.w + v.w);
            s4[j] = w;
            ss += w.x * w.x + w.y * w.y + w.z * w.z + w.w * w.w;
        }
    } else {
        for (int j = tid; j < cols; j += blockDim.x) {
            float w = pa[j] + pb[j];
            ps[j] = w;
            ss += w * w;
        }
    }
    for (int o = 16; o; o >>= 1)
        ss += __shfl_down_sync(0xffffffffu, ss, o);
    if (lane == 0)
        red[wid] = ss;
    __syncthreads();
    int nw = (blockDim.x + 31) >> 5;
    float tot = 0.0f;
    for (int w = 0; w < nw; w++)
        tot += red[w];
    float inv = rsqrtf(tot / (float)cols + eps);
    if (vec) {
        const float4 *s4 = (const float4 *)ps;
        const float4 *g4 = (const float4 *)gamma;
        float4 *y4 = (float4 *)py;
        for (int j = tid; j < cols >> 2; j += blockDim.x) {
            float4 w = s4[j], g = g4[j];
            y4[j] = make_float4(w.x * inv * g.x, w.y * inv * g.y,
                                w.z * inv * g.z, w.w * inv * g.w);
        }
    } else {
        for (int j = tid; j < cols; j += blockDim.x)
            py[j] = gamma[j] * ps[j] * inv;
    }
}
#endif

#ifdef __cplusplus
}
#endif
