/*
 * silu.cu - in-place SiLU / swish: x / (1 + exp(-x)).  Single source: nvcc
 * -arch=sm_87 -cubin (GPU, float4 grid-stride) or cc -x c -DKUDA_SIM
 * (CPU sim, scalar twin).
 */
#ifdef KUDA_SIM
#include "kuda_sim_shim.h"
#endif
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifdef KUDA_SIM
__global__ void silu(float *x, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    float v = x[i];
    float d = 1.0f + expf(-v);
    x[i] = d == INFINITY ? v * 0.0f : v / d;
}
#else
__device__ __forceinline__ float silu1(float v)
{
    float d = 1.0f + expf(-v);
    return d == INFINITY ? v * 0.0f : v / d;
}

__global__ void silu(float *x, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        x[i] = silu1(x[i]);
}
#endif

#ifdef __cplusplus
}
#endif