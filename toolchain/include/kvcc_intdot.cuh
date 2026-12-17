// SPDX-License-Identifier: Apache-2.0
#pragma once
// CUDA 13.5's sm_61 intrinsic wrappers delegate to NVIDIA front-end hooks.
// Supply inline PTX for the six hooks missing from the Clang 23 device path.
// Use only for this toolkit/target combination. No device call is left for JIT.
#if defined(__clang__) && defined(__CUDA_ARCH__) && CUDART_VERSION == 13050
#define KV_DEFINE_DOT(fn, type, ins)                                           \
    extern "C" __device__ __forceinline__ type fn(type a, type b, type c) {    \
        type result;                                                          \
        asm(ins " %0, %1, %2, %3;" : "=r"(result) : "r"(a), "r"(b), "r"(c)); \
        return result;                                                        \
    }
KV_DEFINE_DOT(__nv_idp4a_s_s_impl,     int,      "dp4a.s32.s32")
KV_DEFINE_DOT(__nv_idp4a_u_u_impl,     unsigned, "dp4a.u32.u32")
KV_DEFINE_DOT(__nv_idp2a_lo_s_s_impl,  int,      "dp2a.lo.s32.s32")
KV_DEFINE_DOT(__nv_idp2a_lo_u_u_impl,  unsigned, "dp2a.lo.u32.u32")
KV_DEFINE_DOT(__nv_idp2a_hi_s_s_impl,  int,      "dp2a.hi.s32.s32")
KV_DEFINE_DOT(__nv_idp2a_hi_u_u_impl,  unsigned, "dp2a.hi.u32.u32")
#undef KV_DEFINE_DOT
#endif
