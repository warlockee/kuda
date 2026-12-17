/*
 * argmax_f32.cu - index of the first maximum of x[0..n): the greedy-sampling
 * reduction, run on device so a decode step reads back 4 bytes instead of the
 * whole logits vector.  Ties keep the lowest index and NaNs never win, both
 * matching the sequential host argmax.  One block of 1024 threads, strided
 * partial max then a shared-memory tree reduction.
 * Single source: nvcc -arch=sm_87 -cubin (GPU) or cc -x c -DKUDA_SIM (sim).
 */
#ifdef KUDA_SIM
#include "kuda_sim_shim.h"
#endif

#ifdef __cplusplus
extern "C" {
#endif

__global__ void argmax_f32(const float *x, int n, int *out)
{
#ifdef KUDA_SIM
    if (blockIdx.x != 0 || threadIdx.x != 0)
        return;
    int best = 0;
    for (int i = 1; i < n; i++)
        if (x[i] > x[best])
            best = i;
    *out = best;
#else
    __shared__ float sv[1024];
    __shared__ int si[1024];
    int tid = threadIdx.x;
    float bv = -3.402823466e38f;
    int bi = 0x7fffffff;
    /* float4 loads: one 16-byte transaction per thread per iteration */
    typedef struct { float x, y, z, w; } f4;
    const f4 *x4 = (const f4 *)x;
    int n4 = n >> 2;
    for (int i = tid; i < n4; i += blockDim.x) {
        f4 v = x4[i];
        int base = i * 4;
        if (v.x > bv || (v.x == bv && base < bi)) { bv = v.x; bi = base; }
        if (v.y > bv || (v.y == bv && base + 1 < bi)) { bv = v.y; bi = base + 1; }
        if (v.z > bv || (v.z == bv && base + 2 < bi)) { bv = v.z; bi = base + 2; }
        if (v.w > bv || (v.w == bv && base + 3 < bi)) { bv = v.w; bi = base + 3; }
    }
    for (int i = (n4 << 2) + tid; i < n; i += blockDim.x) {
        float v = x[i];
        if (v > bv || (v == bv && i < bi)) {
            bv = v;
            bi = i;
        }
    }
    sv[tid] = bv;
    si[tid] = bi;
    __syncthreads();
    for (int s = blockDim.x >> 1; s; s >>= 1) {
        if (tid < s) {
            float ov = sv[tid + s];
            int oi = si[tid + s];
            if (ov > sv[tid] || (ov == sv[tid] && oi < si[tid])) {
                sv[tid] = ov;
                si[tid] = oi;
            }
        }
        __syncthreads();
    }
    if (tid == 0)
        *out = si[0] == 0x7fffffff ? 0 : si[0];
#endif
}

#ifdef __cplusplus
}
#endif
