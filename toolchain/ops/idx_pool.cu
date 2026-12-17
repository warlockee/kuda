/*
 * idx_pool.cu - QSA lightning-indexer block pooling ON THE DEVICE (q4o
 * attention.cpp pooling / kernels.metal idx_pool + idx_pool_rope): the mean
 * of a block's kpool RAW indexer keys -> index_k_norm grouped RMSnorm ->
 * partial NeoX rope at the block's FIRST member position.  Thread b pools
 * block p0+b from raw + b*kpool*D (the block's own kpool contiguous rows;
 * the caller keeps them in a ring) into pooled + (p0+b)*D, rope position
 * (p0+b)*kpool.  n_blocks == 1 pools the block that just completed.
 *
 * FP order is the host q4e_idx_pool's EXACTLY (bit-exact pooled keys are
 * the gate): float mean accumulated over the kpool rows in ascending order,
 * divided by (float)kpool; DOUBLE sum of squares in ascending index order,
 * float inv = 1/sqrtf((float)(sum/D) + eps), y = x*inv*w; rope theta
 * accumulates by theta_scale = powf(base, -2/rot) exactly like the host
 * (NOT powf per pair), pairs (j, j+rot/2).  One thread per block keeps every
 * reduction sequential in host order (the route_topk precedent).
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

__global__ void idx_pool(const float *raw, const float *kn, float *pooled,
                         int D, int kpool, int rot, int p0, int n_blocks,
                         float base, float eps)
{
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= n_blocks)
        return;
    const float *r = raw + (size_t)b * kpool * D;
    float *o = pooled + (size_t)(p0 + b) * D;
    /* mean of the kpool RAW keys (float, ascending row order) */
    for (int i = 0; i < D; i++) {
        float m = 0.0f;
        for (int j = 0; j < kpool; j++)
            m += r[(size_t)j * D + i];
        o[i] = m / (float)kpool;
    }
    /* grouped RMSnorm: double sum of squares, float inv, x*inv*w */
    double sum = 0.0;
    for (int i = 0; i < D; i++)
        sum += (double)o[i] * o[i];
    float inv = 1.0f / sqrtf((float)(sum / D) + eps);
    for (int i = 0; i < D; i++)
        o[i] = o[i] * inv * kn[i];
    /* partial NeoX rope at the block's FIRST position: theta accumulates */
    int half = rot / 2;
    float theta_scale = powf(base, -2.0f / (float)rot);
    float theta = 1.0f;
    float pos = (float)((p0 + b) * kpool);
    for (int j = 0; j < half; j++) {
        float c = cosf(theta * pos), s = sinf(theta * pos);
        float x0 = o[j], x1 = o[j + half];
        o[j] = x0 * c - x1 * s;
        o[j + half] = x0 * s + x1 * c;
        theta *= theta_scale;
    }
}

#ifdef __cplusplus
}
#endif