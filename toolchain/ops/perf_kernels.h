/*
 * perf_kernels.h - C prototypes of the GPU-only performance kernels' sim
 * twins (the ops/gpu kernels cannot compile under the sim shim: they use
 * __shared__/__syncthreads and nvkuda::wmma).  The twins reproduce the same
 * math sequentially; wmma_gemm takes fp16 bits (uint16_t) and accumulates in
 * fp32 exactly like the tensor-core path.
 */
#ifndef KUDA_OPS_PERF_KERNELS_H
#define KUDA_OPS_PERF_KERNELS_H

#include <stdint.h>

void tiled_gemm(const float *A, const float *B, const float *bias, float *C,
                int M, int N, int K);
void wmma_gemm(const uint16_t *A, const uint16_t *B, const float *bias,
               float *C, int M, int N, int K);

#endif /* KUDA_OPS_PERF_KERNELS_H */