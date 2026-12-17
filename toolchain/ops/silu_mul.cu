/*
 * silu_mul.cu - SwiGLU gate: h[i] = silu(g[i]) * u[i], silu(v) = v / (1 +
 * exp(-v)).  h may alias g or u.  One thread per element (the exp latency is
 * hidden by thread count, as in silu.cu).
 * Single source: nvcc -arch=sm_87 -cubin (GPU) or cc -x c -DKUDA_SIM (sim).
 */
#ifdef KUDA_SIM
#include "kuda_sim_shim.h"
#endif
#include <math.h>

#ifdef __cplusplus
extern "C" {
#endif

__global__ void silu_mul(const float *g, const float *u, float *h, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    float v = g[i];
    float d = 1.0f + expf(-v);
    h[i] = (d == INFINITY ? v * 0.0f : v / d) * u[i];
}

#ifdef __cplusplus
}
#endif
