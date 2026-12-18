// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "base.cuh"

// BF16 storage on pre-Ampere GPUs. Keep all eight exponent bits when
// widening. Round to nearest even on store and preserve NaNs.
using BF=unsigned short;

KD float widen(BF bits) { return __uint_as_float(unsigned(bits)<<16); }
KD BF narrow(float x) {
    unsigned v=__float_as_uint(x);
    if ((v&0x7fffffffu)>0x7f800000u) return BF((v>>16)|0x40u);
    return BF((v+0x7fffu+((v>>16)&1u))>>16);
}
