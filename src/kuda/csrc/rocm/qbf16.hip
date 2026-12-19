// SPDX-License-Identifier: Apache-2.0
// Compact GGUF Q4_K and Q6_K to BF16, gfx1102 only. The binary16 scale
// is part of each GGUF block. Activations never pass through binary16.
#include "pack.cuh"
#include "bf_storage.cuh"

namespace {
using Vec = short __attribute__((ext_vector_type(16)));
using Acc = float __attribute__((ext_vector_type(8)));

KD Vec fetch(const BF* p) {
    Vec v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
}

template<int F>
KD Vec expand(const Byte* w, const void* meta, int row, int k, int g) {
    static_assert(F == 42 || F == 62);
    const Size idx = Size(row)*(k/16)+g;
    const Byte* src = w + Size(row)*(F == 42 ? k/2 : k/4*3);
    const uint2 lo = reinterpret_cast<const uint2*>(src)[g];
    unsigned hi = 0;
    float a, b = 0.f;
    if constexpr (F == 42) {
        const float2 factors = q4_affine(meta,idx,g);
        a = factors.x;
        b = factors.y;
    } else {
        hi = reinterpret_cast<const unsigned*>(src+k/2)[g];
        const signed char* m = static_cast<const signed char*>(meta)+Size(row)*(k/256*18);
        a = __half2float(reinterpret_cast<const H*>(m+k/16)[g/16])*int(m[g]);
    }
    Vec vals;
    #pragma unroll
    for (int i=0; i<8; ++i) {
        unsigned pair = ((i<4 ? lo.x : lo.y) >> (4*(i&3))) & 0x000f000fu;
        if constexpr (F == 62) pair |= ((hi>>(i*2)) & 0x00030003u)<<4;
        #pragma unroll
        for (int j=0; j<2; ++j) {
            int code = int((pair>>(16*j)) & 63u);
            float value = F == 42 ? fmaf(float(code), a, b) : float(code-32)*a;
            vals[i*2+j] = __builtin_bit_cast(short, narrow(value));
        }
    }
    return vals;
}

template<int F, int B, bool Wide>
KD void dot(const Byte* w, const void* meta, const BF* x, float (&sum)[B],
            int row, int k) {
    constexpr int Stride = Wide ? 128 : 32;
    #pragma unroll
    for (int b=0; b<B; ++b) sum[b]=0.f;
    for (int g=threadIdx.x&(Stride-1); g<k/16; g+=Stride) {
        const Vec weights = expand<F>(w,meta,row,k,g);
        #pragma unroll
        for (int b=0; b<B; ++b) {
            const Vec act = fetch(x+Size(b)*k+g*16);
            float part[4] = {};
            #pragma unroll
            for (int i=0; i<16; ++i)
                part[i&3]=fmaf(widen(BF(act[i])), widen(BF(weights[i])), part[i&3]);
            sum[b] += (part[0]+part[1])+(part[2]+part[3]);
        }
    }
    if constexpr (Wide) {
        static_assert(B==1);
        __shared__ float scratch[4];
        sum[0]=block_add(sum[0],scratch);
    } else {
        #pragma unroll
        for (int b=0; b<B; ++b) sum[b]=warp_add(sum[b]);
    }
}

template<int F, int B, bool Wide=false>
KD void mv(const Byte* w, const void* meta, const BF* x, const float* bias,
           BF* out, int n, int k) {
    int row = Wide ? blockIdx.x : blockIdx.x*4+threadIdx.x/32;
    if (row>=n) return;
    float sum[B];
    dot<F,B,Wide>(w,meta,x,sum,row,k);
    if (Wide ? threadIdx.x==0 : (threadIdx.x&31)==0) {
        #pragma unroll
        for (int b=0; b<B; ++b) out[Size(b)*n+row]=narrow(sum[b]+(bias ? bias[row] : 0.f));
    }
}

template<int B>
KD void mixed(const Byte* q, const void* qt, const Byte* k, const void* kt,
              const Byte* v, const void* vt, const BF* x, const float* bias,
              BF* out, int nq, int nk, int width) {
    const int n=nq+2*nk, row=blockIdx.x*4+threadIdx.x/32;
    if (row>=n) return;
    float sum[B];
    if (row>=nq+nk) dot<62,B,false>(v,vt,x,sum,row-nq-nk,width);
    else dot<42,B,false>(row<nq?q:k,row<nq?qt:kt,x,sum,row<nq?row:row-nq,width);
    if (!(threadIdx.x&31)) {
        #pragma unroll
        for (int b=0; b<B; ++b) out[Size(b)*n+row]=narrow(sum[b]+(bias ? bias[row] : 0.f));
    }
}

// Each of eight waves produces a 32 x 32 tile. Unpack each column once
// per 64 rows into BF16 LDS. Keep two independent accumulator fragments
// along each dimension, one FP32 accumulator for every output element.
template<int F>
KD void mm(const Byte* w, const void* meta, const BF* x, const float* bias,
           BF* out, int m, int n, int k) {
    __shared__ Vec a[64][8], b[128][8];
    const int tid=threadIdx.x, lane=tid&15, group=tid&7;
    const int r0=blockIdx.y*64, c0=blockIdx.x*128;
    const int r=(tid/128)*32, c=((tid/32)&3)*32;
    Acc sums[2][2]={};
    // Both compact formats require a multiple of 256 weights per row.
    for (int first=0; first<k/16; first+=8) {
        #pragma unroll
        for (int i=tid/8; i<64; i+=32) {
            const int row=min(r0+i,m-1);
            a[i][group^(i&7)] = fetch(x+Size(row)*k+(first+group)*16);
        }
        #pragma unroll
        for (int j=tid/8; j<128; j+=32)
            b[j][group^(j&7)] = expand<F>(w,meta,min(c0+j,n-1),k,first+group);
        __syncthreads();
        #pragma unroll
        for (int g=0; g<8; ++g) {
            const int slot=g^(lane&7);
            #pragma unroll
            for (int i=0; i<2; ++i) {
                const Vec va=a[r+16*i+lane][slot];
                #pragma unroll
                for (int j=0; j<2; ++j) {
                    const Vec vb=b[c+16*j+lane][slot];
                    sums[i][j]=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va,vb,sums[i][j]);
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int j=0; j<2; ++j) {
        int col=c0+c+j*16+lane;
        if (col>=n) continue;
        float offset=bias?bias[col]:0.f;
        #pragma unroll
        for (int i=0; i<2; ++i) {
            #pragma unroll
            for (int d=0; d<8; ++d) {
                int row=r0+r+i*16+d*2+((tid>>4)&1);
                if (row<m) out[Size(row)*n+col]=narrow(sums[i][j][d]+offset);
            }
        }
    }
}

template<int F>
KD void gather(const Byte* w, const void* meta, const int* ids, BF* out, int n, int k) {
    int i=blockIdx.y, g=blockIdx.x*blockDim.x+threadIdx.x;
    if (g>=k/16) return;
    int row=ids[i];
    Vec vals={};
    if (row>=0 && row<n) vals=expand<F>(w,meta,row,k,g);
    __builtin_memcpy(out+Size(i)*k+g*16, &vals, sizeof(vals));
}
} // namespace

#define MV(F,B) ENTRY void qbf_mv_##F##_##B(const Byte* w,const void* t,const BF* x, \
        const float* bias,BF* y,int n,int k){mv<F,B>(w,t,x,bias,y,n,k);}
#define GEN(F) \
MV(F,1) MV(F,2) MV(F,3) MV(F,4) \
ENTRY void qbf_wide_##F(const Byte* w,const void* t,const BF* x,const float* bias, \
        BF* y,int n,int k){mv<F,1,true>(w,t,x,bias,y,n,k);} \
ENTRY void qbf_wmma_##F(const Byte* w,const void* t,const BF* x,const float* bias, \
        BF* y,int m,int n,int k){mm<F>(w,t,x,bias,y,m,n,k);} \
ENTRY void qbf_gather_##F(const Byte* w,const void* t,const int* ids, \
        BF* y,int n,int k){gather<F>(w,t,ids,y,n,k);}
GEN(42)
GEN(62)
#define MIX(B) ENTRY void qbf_qkv_##B(const Byte* q,const void* qt,const Byte* k, \
        const void* kt,const Byte* v,const void* vt,const BF* x,const float* bias, \
        BF* y,int nq,int nk,int width){mixed<B>(q,qt,k,kt,v,vt,x,bias,y,nq,nk,width);}
MIX(1) MIX(2) MIX(3) MIX(4)
