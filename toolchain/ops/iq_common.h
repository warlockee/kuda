/*
 * iq_common.h - device helpers shared by the i-quant (IQ*) GEMV kernels.
 * Single source: nvcc compiles these as __device__ inline; under KUDA_SIM
 * the shim turns __device__ into nothing and they are plain C inline.
 *
 * Block layouts and FP evaluation order are transcribed from the canonical
 * llama.cpp dequantizers, the same ones projects/llm/libs/gguf/src/iquant.c
 * implements, so a kernel's on-the-fly dequant dot equals host dequant
 * followed by a sequential F32 dot BIT-EXACTLY.  Codebooks are NOT baked in:
 * the caller uploads them and passes the raw bytes (grid / ksigns / kv), so
 * host and device read the identical table.
 */
#ifndef KUDA_OPS_IQ_COMMON_H
#define KUDA_OPS_IQ_COMMON_H

#include <stdint.h>
#include <stddef.h>
#ifdef KUDA_SIM
#include "kuda_sim_shim.h"
#endif
#include "quant.h"

/* IQ1_S / IQ1_M lattice offset (ggml IQ1S_DELTA). */
#define IQ_DELTA 0.125f

__device__ static inline uint32_t iq_rd32(const uint8_t *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

/* kmask_iq2xs[j] is 1<<j; the sign multiply by +-1.0f is exact, so the
 * dequantized weight keeps the reference bit pattern. */
__device__ static inline float iq_sgn(uint8_t signs, int j)
{
    return (signs & (1u << j)) ? -1.0f : 1.0f;
}

#endif /* KUDA_OPS_IQ_COMMON_H */