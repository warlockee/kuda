// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>

// T4/T6 use the register layout of Ampere m16n8k64 or m16n8k32.
// On Volta/Turing gather each row and column within a full warp and use
// mixed-sign DP4A (available since sm_61). No Ampere PTX reaches ptxas.
namespace kv {
using u32 = uint32_t;

__device__ __forceinline__ int usdot(u32 a, u32 b, int c) {
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(c) : "r"(a), "r"(b), "r"(c));
    return c;
}
__device__ __forceinline__ u32 sign4(u32 n) {
    // Sign-extend four low nibbles separately. No cross-byte carries.
    return (((n & 0x0f0f0f0fU) ^ 0x08080808U) + 0x78787878U) ^ 0x80808080U;
}
template<int bits, bool signed_a>
__device__ __forceinline__ int dot(u32 a, u32 b, int c) {
    if constexpr (bits == 4) {
        c = usdot(a & 0x0f0f0f0fU, sign4(b), c);
        return usdot((a >> 4) & 0x0f0f0f0fU, sign4(b >> 4), c);
    }
    if constexpr (signed_a) {
        asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(c) : "r"(a), "r"(b), "r"(c));
        return c;
    }
    return usdot(a, b, c);
}
// Each lane contributes 4 A and 2 B registers and receives a 2x2 output.
// The signed scale reduction only supplies the first half of K.
template<int bits, bool signed_a=false>
__device__ __noinline__ int4 mma(u32 a0, u32 a1, u32 a2, u32 a3,
                                 u32 b0, u32 b1, int bias) {
    const int lane = threadIdx.x & 31;
    const int row = lane & ~3, col = (lane & 3) << 3;
    int4 c = make_int4(bias, bias, bias, bias);
    #pragma unroll
    for (int half_k = 0; half_k < (signed_a ? 1 : 2); ++half_k) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const u32 r0 = __shfl_sync(0xffffffffU, half_k ? a2 : a0, row+k);
            const u32 r1 = __shfl_sync(0xffffffffU, half_k ? a3 : a1, row+k);
            const u32 s0 = __shfl_sync(0xffffffffU, half_k ? b1 : b0, col+k);
            const u32 s1 = __shfl_sync(0xffffffffU, half_k ? b1 : b0, col+k+4);
            c.x = dot<bits,signed_a>(r0, s0, c.x);
            c.y = dot<bits,signed_a>(r0, s1, c.y);
            c.z = dot<bits,signed_a>(r1, s0, c.z);
            c.w = dot<bits,signed_a>(r1, s1, c.w);
        }
    }
    return c;
}
__device__ __forceinline__ void put(int *p, int4 v) {
    p[0] = v.x; p[1] = v.y; p[2] = v.z; p[3] = v.w;
}
} // namespace kv
