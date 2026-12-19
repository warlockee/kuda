// SPDX-License-Identifier: Apache-2.0
// gfx1102 wave32. Lanes 0..15 and 16..31 supply identical rows and columns.
// No FP16 conversion, even in a tile with widely separated exponents.
namespace {
using BRow = short __attribute__((ext_vector_type(16)));
using Sums = float __attribute__((ext_vector_type(8)));

KD BRow fetch_bf(const BF *data, int i, int rows, int start, int k) {
    BRow row = {};
    if (i < rows) {
        const BF *src = data + Size(i)*k + start;
        if (k-start >= 16) {
            __builtin_memcpy(&row, src, sizeof(row));
        } else {
            #pragma unroll
            for (int d=0; d<16; ++d)
                if (start+d < k) row[d] = __builtin_bit_cast(short, src[d]);
        }
    }
    return row;
}

template<class Out>
KD void project(const BF *x, const BF *w, const float *bias, Out *out,
                int m, int n, int k, int *stats) {
    const int lane = threadIdx.x, pair = lane&15;
    const int r0 = blockIdx.y*16, col = blockIdx.x*16 + pair;
    Sums acc = {};
    const int tiles = 1+(k-1)/16;
    for (int t=0; t<tiles; ++t) {
        BRow a = fetch_bf(x, r0+pair, m, t*16, k);
        BRow b = fetch_bf(w, col, n, t*16, k);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a,b,acc);
    }
    if (stats && !lane) atomicAdd(stats, tiles);
    if (col >= n) return;
    const float offset = bias ? bias[col] : 0.f;
    #pragma unroll
    for (int j=0; j<8; ++j) {
        int row = r0 + 2*j + (lane>>4);
        if (row < m) {
            float value = acc[j]+offset;
            if constexpr (sizeof(Out)==4) out[Size(row)*n+col] = value;
            else out[Size(row)*n+col] = narrow(value);
        }
    }
}
}

ENTRY void bf_linear(const BF *x, const BF *w, const float *bias, BF *out,
                     int m, int n, int k, int *stats) {
    project(x,w,bias,out,m,n,k,stats);
}
ENTRY void bf_linear_fp32(const BF *x, const BF *w, const float *bias, float *out,
                          int m, int n, int k, int *stats) {
    project(x,w,bias,out,m,n,k,stats);
}
