/*
 * rope_neox_scaled.cu - NeoX / split-half rope with per-pair frequency factors
 * (llama3 rope_scaling).  Same rotate_half pairing as rope_neox.cu, but the
 * base frequency of pair j is divided by ff[j]:
 *     freq = powf(base, -(2j)/cols) / ff[j]
 * ff is the GGUF rope_freqs.weight tensor (head_dim/2 floats): 1.0 at the
 * high-frequency end (unchanged) up to the scaling factor at the low-frequency
 * end (long wavelengths divided to extend context).  In-place on x[rows, cols];
 * row r belongs to absolute position pos0 + r / heads.  One thread per
 * (row, pair).  Single source: nvcc -arch=sm_87 -cubin (GPU) or cc -x c
 * -DKUDA_SIM (sim).
 */
#ifdef KUDA_SIM
#include "kuda_sim_shim.h"
#endif

#ifdef __cplusplus
extern "C" {
#endif

__global__ void rope_neox_scaled(float *x, int rows, int cols, int heads,
                                 int pos0, float base, const float *ff)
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

    float *p = x + row * cols;
    float x0 = p[j], x1 = p[j + half];
    p[j] = x0 * c - x1 * s;
    p[j + half] = x0 * s + x1 * c;
}

#ifdef __cplusplus
}
#endif