/*
 * rope_qk.cu - rotary position embedding of the query rows and the key rows
 * of one decode step in a single launch, in place.  xq is [rows_q, cols],
 * xk is [rows_k, cols], cols = head_dim (even); row r of either belongs to
 * absolute position pos0 + r / heads (heads_q / heads_k rows per token).
 * Pair j is rotated by pos * base^(-2j/cols) / ff[j] (ff NULL: no scaling).
 * neox = 0: interleaved pairs (x[2j], x[2j+1]) - the ggml layout of GGUF
 * attn_q/attn_k; neox != 0: split halves (x[j], x[j + cols/2]).
 * One thread per pair: (rows_q + rows_k) * cols / 2 threads.
 * Single source: nvcc -arch=sm_87 -cubin (GPU) or cc -x c -DKUDA_SIM (sim).
 */
#ifdef KUDA_SIM
#include "kuda_sim_shim.h"
#endif
#include <math.h>

#ifdef __cplusplus
extern "C" {
#endif

__global__ void rope_qk(float *xq, int rows_q, int heads_q,
                        float *xk, int rows_k, int heads_k,
                        int cols, int pos0, float base, const float *ff,
                        int neox)
{
    int half = cols / 2;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (rows_q + rows_k) * half)
        return;
    int row = idx / half;
    int j = idx % half;
    float *x = xq;
    int heads = heads_q;
    if (row >= rows_q) {
        row -= rows_q;
        x = xk;
        heads = heads_k;
    }
    int pos = pos0 + row / heads;

    float freq = powf(base, -(float)(2 * j) / (float)cols);
    if (ff)
        freq /= ff[j];
    float ang = (float)pos * freq;
    float c = cosf(ang), s = sinf(ang);

    float *p = x + row * cols;
    int i0 = neox ? j : 2 * j, i1 = neox ? j + half : 2 * j + 1;
    float x0 = p[i0], x1 = p[i1];
    p[i0] = x0 * c - x1 * s;
    p[i1] = x0 * s + x1 * c;
}

#ifdef __cplusplus
}
#endif
