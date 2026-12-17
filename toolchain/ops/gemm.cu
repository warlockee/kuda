/*
 * gemm.cu - row-major C[M,N] = A[M,K] * B[K,N] + bias[N] (bias may be NULL).
 * One thread per output element, K-loop accumulation.  Single source:
 * nvcc -arch=sm_87 -cubin (GPU) or cc -x c -DKUDA_SIM (CPU sim).
 */
#ifdef KUDA_SIM
#include "kuda_sim_shim.h"
#endif

#ifdef __cplusplus
extern "C" {
#endif

__global__ void gemm(const float *A, const float *B, const float *bias,
                     float *C, int M, int N, int K)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * N)
        return;
    int row = idx / N;
    int col = idx % N;
    float acc = 0.0f;
    for (int k = 0; k < K; k++)
        acc += A[row * K + k] * B[k * N + col];
    if (bias)
        acc += bias[col];
    C[idx] = acc;
}

#ifdef __cplusplus
}
#endif