/*
 */
#ifdef KUDA_SIM
#include "kuda_sim_shim.h"
#endif

#ifdef __cplusplus
extern "C" {
#endif

__global__ void rope_neox(float *x, int rows, int cols, int heads, int pos0,
                          float base)
{
    int half = cols / 2;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * half)
        return;
    int row = idx / half;
    int j = idx % half;
    int pos = pos0 + row / heads;

    float freq = powf(base, -(float)(2 * j) / (float)cols);
    float ang = (float)pos * freq;
    float c = cosf(ang), s = sinf(ang);

    float *p = x + row * cols;
    float x0 = p[j], x1 = p[j + half];
    p[j] = x0 * c - x1 * s;
    p[j + half] = x0 * s + x1 * c;
}

#ifdef __cplusplus
}
#endif
