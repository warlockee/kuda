/*
 * rope_scaled.cu - rotary position embedding with per-frequency scaling
 * factors, in-place on x[rows, cols] in INTERLEAVED pair order.  rows =
 * tokens * heads (row-major), cols = head_dim (even).  Row r belongs to
 * absolute position pos0 + r / heads.  Pair j rotates the adjacent elements
 * (x[2j], x[2j+1]) by pos * base^(-2j/cols) / ff[j].  This matches the ggml
 * interleaved rope layout used by llama.cpp GGUF attn_q/attn_k weights.
 * Single source: nvcc -arch=sm_87 -cubin (GPU) or cc -x c -DKUDA_SIM (sim).
 */
#ifdef KUDA_SIM
#include "kuda_sim_shim.h"
#endif

#ifdef __cplusplus
extern "C" {
#endif

__global__ void rope_scaled(float *x, int rows, int cols, int heads, int pos0,
                            float base, const float *ff)
{
    int half = cols / 2;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * half)
        return;
    int row = idx / half;
    int j = idx % half;
    int pos = pos0 + row / heads;

    float freq = powf(base, -(float)(2 * j) / (float)cols) / ff[j];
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