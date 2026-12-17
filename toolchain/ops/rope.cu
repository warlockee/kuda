/*
 * rope.cu - rotary position embedding, in-place on x[rows, cols].
 * rows = tokens * heads (row-major), cols = head_dim (even).  Row r belongs
 * to absolute position pos0 + r / heads (pos0 = 0 for a full-sequence pass,
 * pos0 = p when rotating the single token at decode position p).  One thread
 * per (row, pair): pair j rotates (x[2j], x[2j+1]) by pos * base^(-2j/cols).
 * Single source: nvcc -arch=sm_87 -cubin (GPU) or cc -x c -DKUDA_SIM (sim).
 */
#ifdef KUDA_SIM
#include "kuda_sim_shim.h"
#endif

#ifdef __cplusplus
extern "C" {
#endif

__global__ void rope(float *x, int rows, int cols, int heads, int pos0,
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

    float *p = x + row * cols + 2 * j;
    float x0 = p[0], x1 = p[1];
    p[0] = x0 * c - x1 * s;
    p[1] = x0 * s + x1 * c;
}

#ifdef __cplusplus
}
#endif