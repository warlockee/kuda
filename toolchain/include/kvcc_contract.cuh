// SPDX-License-Identifier: Apache-2.0
// Compile-time guard against distro CUDA headers winning the search order.
#pragma once
#include <cuda_runtime.h>
#ifdef __CUDA_ARCH__
# if __CUDA_ARCH__ != 700 && __CUDA_ARCH__ != 750 && __CUDA_ARCH__ != 800 && __CUDA_ARCH__ != 860 && __CUDA_ARCH__ != 870 && __CUDA_ARCH__ != 890
#  error "kvcc: unsupported architecture"
# endif
# if CUDART_VERSION != 13050 || CUDA_VERSION != 13050
#  error "kvcc: unexpected device headers (requires CUDA 13.5)"
# endif
#else
# if CUDART_VERSION != 12090 || CUDA_VERSION != 12090
#  error "kvcc: unexpected host headers (requires CUDA 12.9)"
# endif
#endif
#include "kvcc_intdot.cuh"
