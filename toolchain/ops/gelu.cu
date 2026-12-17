/*
 * gelu.cu - in-place tanh-approximation GELU.  Single source: nvcc
 * -arch=sm_87 -cubin (GPU, float4 grid-stride) or cc -x c -DKUDA_SIM
 * (CPU sim, scalar twin).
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
__global__ void gelu(float *x, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    float v = x[i];
    float t = (0.044715f * v) * v;
    float inner = 0.7978845608f * fmaf(v, t, v);
    x[i] = 0.5f * v * (1.0f + tanhf(inner));
}
#else
__device__ __forceinline__ float gelu1(float v)
{
    float t = (0.044715f * v) * v;
    float inner = 0.7978845608f * fmaf(v, t, v);
    return 0.5f * v * (1.0f + tanhf(inner));
}

__global__ void gelu(float *x, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        x[i] = gelu1(x[i]);
}
#endif

#ifdef __cplusplus
}
#endif