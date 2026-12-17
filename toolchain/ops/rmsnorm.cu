/*
 * rmsnorm.cu - y = gamma * x / sqrt(mean(x^2) + eps), per row.
 * Single source: nvcc -arch=sm_87 -cubin (GPU) or cc -x c -DKUDA_SIM (sim).
 * GPU: gridDim.x == rows selects block-per-row (float4 + warp/block
 * reduction); any other 1D config runs the legacy one-thread-per-row path,
 * so older launch configs keep working.
 */
#ifdef KUDA_SIM
#include "kuda_sim_shim.h"
#include <stdio.h>
#include <stdlib.h>
#endif
#include <stdint.h>
#include <math.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifdef KUDA_SIM
__global__ void rmsnorm(const float *x, const float *gamma, float *y,
                        int rows, int cols, float eps)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows)
        return;
    const float *xr = x + row * cols;
    float *yr = y + row * cols;

    float ss = 0.0f;
    for (int j = 0; j < cols; j++)
        ss += xr[j] * xr[j];
    float inv = 1.0f / sqrtf(ss / (float)cols + eps);
    if (row == 0 && getenv("LLM_DBG"))
        printf("DBG rmsnorm ss=%.6g cols=%d eps=%.6g inv=%.6g xr0=%.6g\n",
               ss, cols, eps, inv, xr[0]);
    for (int j = 0; j < cols; j++)
        yr[j] = gamma[j] * xr[j] * inv;
}
#else
#if defined(KUDACC_PORTABLE) && !defined(KUDACC_RV)
/* V3D / portable: no shared memory or warp shuffle on the CSD CL route, so
 * one thread per row walks the whole row twice (sum-of-squares, then
 * normalize).  Grid-stride over rows: any 1D launch covers every row, and
 * the launcher may collapse the dispatch grid. */
// v3d_grid_stride
__global__ void rmsnorm(const float *x, const float *gamma, float *y,
                        int rows, int cols, float eps)
{
    int stride = gridDim.x * blockDim.x;
    for (int row = blockIdx.x * blockDim.x + threadIdx.x; row < rows;
         row += stride) {
        const float *xr = x + (size_t)row * cols;
        float *yr = y + (size_t)row * cols;
        float ss = 0.0f;
        for (int j = 0; j < cols; j++)
            ss += xr[j] * xr[j];
        float inv = 1.0f / sqrtf(ss / (float)cols + eps);
        for (int j = 0; j < cols; j++)
            yr[j] = gamma[j] * xr[j] * inv;
    }
}
#else
__device__ __forceinline__ float rms_block_sum(float v, float *red)
{
    __syncthreads();
    for (int o = 16; o; o >>= 1)
        v += __shfl_down_sync(0xffffffffu, v, o);
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0)
        red[wid] = v;
    __syncthreads();
    int nw = (blockDim.x + 31) >> 5;
    if (wid == 0) {
        v = (lane < nw) ? red[lane] : 0.0f;
        for (int o = 16; o; o >>= 1)
            v += __shfl_down_sync(0xffffffffu, v, o);
        if (lane == 0)
            red[0] = v;
    }
    __syncthreads();
    return red[0];
}

__global__ void rmsnorm(const float *x, const float *gamma, float *y,
                        int rows, int cols, float eps)
{
    if (gridDim.x != rows) {
        int row = blockIdx.x * blockDim.x + threadIdx.x;
        if (row >= rows)
            return;
        const float *xr = x + (size_t)row * cols;
        float *yr = y + (size_t)row * cols;
        float ss = 0.0f;
        for (int j = 0; j < cols; j++)
            ss += xr[j] * xr[j];
        float inv = 1.0f / sqrtf(ss / (float)cols + eps);
        for (int j = 0; j < cols; j++)
            yr[j] = gamma[j] * xr[j] * inv;
        return;
    }
    int row = blockIdx.x;
    const float *xr = x + (size_t)row * cols;
    float *yr = y + (size_t)row * cols;
    int tid = threadIdx.x;
    __shared__ float red[32];
    int vec = (cols & 3) == 0 &&
        (((uintptr_t)xr | (uintptr_t)yr | (uintptr_t)gamma) & 15) == 0;
    float ss = 0.0f;
    if (vec) {
        const float4 *x4 = (const float4 *)xr;
        for (int j = tid; j < cols >> 2; j += blockDim.x) {
            float4 v = x4[j];
            ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    } else {
        for (int j = tid; j < cols; j += blockDim.x) {
            float v = xr[j];
            ss += v * v;
        }
    }
    float inv = rsqrtf(rms_block_sum(ss, red) / (float)cols + eps);
    if (vec) {
        const float4 *x4 = (const float4 *)xr;
        const float4 *g4 = (const float4 *)gamma;
        float4 *y4 = (float4 *)yr;
        for (int j = tid; j < cols >> 2; j += blockDim.x) {
            float4 v = x4[j], g = g4[j];
            y4[j] = make_float4(v.x * inv * g.x, v.y * inv * g.y,
                                v.z * inv * g.z, v.w * inv * g.w);
        }
    } else {
        for (int j = tid; j < cols; j += blockDim.x)
            yr[j] = gamma[j] * xr[j] * inv;
    }
}
#endif /* KUDACC_PORTABLE */
#endif /* KUDA_SIM */

#ifdef __cplusplus
}
#endif