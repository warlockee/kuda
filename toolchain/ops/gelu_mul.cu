/*
 * gelu_mul.cu - h = gelu_tanh(g) * u, elementwise.
 * Single source: nvcc -arch=sm_87 -cubin (GPU) or cc -x c -DKUDA_SIM (sim).
 */
#ifdef KUDA_SIM
#include "kuda_sim_shim.h"
#endif
#include <math.h>

#ifdef __cplusplus
extern "C" {
#endif

__global__ void gelu_mul(const float *g, const float *u, float *h, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    float v = g[i];
    float t = (0.044715f * v) * v;
    float inner = 0.7978845608f * fmaf(v, t, v);
    h[i] = 0.5f * v * (1.0f + tanhf(inner)) * u[i];
}

#ifdef __cplusplus
}
#endif