// SPDX-License-Identifier: Apache-2.0
// RDNA 3 wave32. Fuse dequantization with FP16 matrix multiplication.
// Layout reference: https://gpuopen.com/learn/wmma_on_rdna3/
#include "pack.cuh"

using HalfRow = _Float16 __attribute__((ext_vector_type(16)));
using Sums = float __attribute__((ext_vector_type(8)));

// Each wave computes 32x32 output values. A workgroup of 8 or 16 waves
// shares a 128-wide slice of X and W. XOR the group index with the row
// to spread LDS accesses across banks without padding the 64 KiB tile.
template<int F, int Rows>
KD void project(const Byte *w, const void *table, const H *x, const float *bias,
                H *out, int m, int n, int k) {
    constexpr int Cols = 128, Groups = 8, Threads = (Rows/32)*(Cols/32)*32;
    static_assert(Rows == 64 || Rows == 128);
    __shared__ H16 a[Rows][Groups];
    __shared__ H16 b[Cols][Groups];
    const int tid = threadIdx.x, wave = tid/32, pair = tid&15;
    const int r0 = blockIdx.y*Rows, c0 = blockIdx.x*Cols;
    const int r = (wave/4)*32, c = (wave%4)*32;
    const int group = tid%Groups, first = tid/Groups;
    Sums sum[2][2] = {};

    #pragma unroll 1
    for (int off=0; off<k/16; off+=Groups) {
        const int q = off + group;
        #pragma unroll
        for (int i=first; i<Rows; i+=Threads/Groups) {
            H16 h = {};
            if (q<k/16) h.load(x + Size(min(r0+i,m-1))*k + q*16);
            a[i][group^(i&7)] = h;
        }
        #pragma unroll
        for (int j=first; j<Cols; j+=Threads/Groups) {
            H16 h = {};
            if (q<k/16) decode16<F>(w,table,min(c0+j,n-1),k,q,h);
            b[j][group^(j&7)] = h;
        }
        __syncthreads();

        // Lanes 0..15 and 16..31 consume the same 16-element rows.
        // Their eight FP32 outputs correspond to even and odd rows.
        #pragma unroll
        for (int g=0; g<Groups; ++g) {
            const int slot = g^(pair&7);
            #pragma unroll
            for (int i=0; i<2; ++i) {
                HalfRow act = __builtin_bit_cast(HalfRow,a[r+16*i+pair][slot]);
                #pragma unroll
                for (int j=0; j<2; ++j) {
                    HalfRow weights = __builtin_bit_cast(HalfRow,b[c+16*j+pair][slot]);
                    sum[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                        act,weights,sum[i][j]);
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int j=0; j<2; ++j) {
        const int col = c0+c+16*j+pair;
        if (col>=n) continue;
        const float offset = bias ? bias[col] : 0.f;
        #pragma unroll
        for (int i=0; i<2; ++i) {
            #pragma unroll
            for (int u=0; u<8; ++u) {
                const int row = r0+r+16*i+2*u+((tid&31)>>4);
                if (row<m) out[Size(row)*n+col] = __float2half_rn(sum[i][j][u]+offset);
            }
        }
    }
}

#define PROJECT(F, R) \
ENTRY void wmma_##F##_##R(const Byte *w,const void *s,const H *x,const float *bias, \
                           H *out,int m,int n,int k) { \
    project<F,R>(w,s,x,bias,out,m,n,k); \
}
#define FORMAT(F) PROJECT(F,64) PROJECT(F,128)
FORMAT(4)
FORMAT(5)
FORMAT(6)
FORMAT(8)
FORMAT(41)
FORMAT(42)
FORMAT(44)
FORMAT(52)
FORMAT(61)
FORMAT(62)
