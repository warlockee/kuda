/*
 * vec_mul.cu - elementwise c[i] = a[i] * b[i] (SwiGLU gate * up product).
 * Single source: nvcc -arch=sm_87 -cubin (GPU, float4 grid-stride) or
 * cc -x c -DKUDA_SIM (CPU sim, scalar twin).
 */
#ifdef KUDA_SIM
#include "kuda_sim_shim.h"
#endif
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifdef KUDA_SIM
__global__ void vec_mul(const float *a, const float *b, float *c, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        c[i] = a[i] * b[i];
}
#else
// v3d_grid_stride
__global__ void vec_mul(const float *a, const float *b, float *c, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    if ((n & 3) == 0 &&
        (((uintptr_t)a | (uintptr_t)b | (uintptr_t)c) & 15) == 0) {
        int n4 = n >> 2;
        const float4 *a4 = (const float4 *)a;
        const float4 *b4 = (const float4 *)b;
        float4 *c4 = (float4 *)c;
        for (int j = i; j < n4; j += stride) {
            float4 x = a4[j], y = b4[j];
            c4[j] = make_float4(x.x * y.x, x.y * y.y, x.z * y.z, x.w * y.w);
        }
    } else {
        for (int j = i; j < n; j += stride)
            c[j] = a[j] * b[j];
    }
}
#endif

#ifdef __cplusplus
}
#endif