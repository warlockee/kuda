/*
 * rope_neox_part.cu - NeoX rotary embedding on the first n_rot of the cols
 * dims of each row (partial rotary, as in Qwen3.5 full attention); dims
 * n_rot..cols-1 pass through.  Pair (j, j + n_rot/2) for j < n_rot/2 turns
 * by pos * base^(-2j/n_rot), pos = pos0 + row / heads.  One thread per pair.
 * Single source: nvcc -arch=sm_87 -cubin (GPU) or cc -x c -DKUDA_SIM (sim).
 */
#ifdef KUDA_SIM
#include "kuda_sim_shim.h"
#endif
#include <stddef.h>
#include <math.h>

#ifdef __cplusplus
extern "C" {
#endif

__global__ void rope_neox_part(float *x, int rows, int cols, int heads,
                               int pos0, float base, int n_rot)
{
    int half = n_rot / 2;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * half)
        return;
    int row = idx / half;
    int j = idx % half;
    int pos = pos0 + row / heads;

    float freq = powf(base, -(float)(2 * j) / (float)n_rot);
    float ang = (float)pos * freq;
    float c = cosf(ang), s = sinf(ang);

    float *p = x + (size_t)row * cols;
    float x0 = p[j], x1 = p[j + half];
    p[j] = x0 * c - x1 * s;
    p[j + half] = x0 * s + x1 * c;
}

#ifdef __cplusplus
}
#endif
