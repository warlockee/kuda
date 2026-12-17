// SPDX-License-Identifier: Apache-2.0
#include "pack.cuh"

// The two codes in each pair land in the low bits of adjacent half words.
template<int Bits> KD void pack_row(const signed char *codes, Byte *out, int n, int k) {
    const int groups=k/16;
    const Size idx=Size(blockIdx.x)*blockDim.x+threadIdx.x;
    if (idx>=Size(n)*groups) return;
    int r=idx/groups,g=idx%groups;
    Byte *row=out+Size(r)*(Size(k)*Bits/8);
    unsigned v[4]={},hi=0;
    #pragma unroll
    for (int i=0;i<8;i++) {
        unsigned a=int(codes[16*idx+2*i])+(1<<(Bits-1));
        unsigned b=int(codes[16*idx+2*i+1])+(1<<(Bits-1));
        unsigned ab=a|(b<<16);
        if constexpr (Bits==8) v[i>>1]|=ab<<((i&1)*8);
        else {
            v[i>>2]|=(ab&0x000f000fu)<<((i&3)*4);
            if constexpr (Bits==6) hi|=((ab>>4)&0x00030003u)<<(2*i);
        }
    }
    if constexpr (Bits==8) reinterpret_cast<uint4*>(row)[g]=make_uint4(v[0],v[1],v[2],v[3]);
    else {
        reinterpret_cast<uint2*>(row)[g]=make_uint2(v[0],v[1]);
        if constexpr (Bits==6) reinterpret_cast<unsigned*>(row+k/2)[g]=hi;
    }
}
#define PACK(B) ENTRY void pack_##B(const signed char *q, Byte *w, int n,int k){pack_row<B>(q,w,n,k);}
PACK(4)
PACK(6)
PACK(8)

template<int F, int B> KD void project(const Byte* w,const void *table,const H *x,
                                   const float* bias,H *out,int n,int k) {
    int row=blockIdx.x*(blockDim.x/32)+(threadIdx.x/32);
    if (row>=n) return;
    float vals[B];
    gemv_row<F,B>(w,table,x,row,k,vals);
    if (!(threadIdx.x&31)) {
        #pragma unroll
        for(int b=0;b<B;b++) out[Size(b)*n+row]=__float2half_rn(vals[b]+(bias ? bias[row] : 0.f));
    }
}

#define GEMV(F,B) ENTRY void mv_##F##_##B(const Byte *w,const void *t,const H *x,const float *bias,H *y,int n,int k) {project<F,B>(w,t,x,bias,y,n,k);}
#define GEN(F) \
GEMV(F,1) GEMV(F,2) GEMV(F,3) GEMV(F,4) \
ENTRY void unpack_##F(const Byte *w,const void *t,H *y,int n,int k){ \
    const Size idx=Size(blockIdx.x)*blockDim.x+threadIdx.x; \
    if (idx>=Size(n)*(k/16)) return; \
    H16 v; decode16<F>(w,t,idx/(k/16),k,idx%(k/16),v); v.store(y+idx*16); \
} \
ENTRY void gather_##F(const Byte *w,const void *t,const int *ids,H *out,int n,int k){ \
    int i=blockIdx.y; int row=ids[i]; \
    int group=blockIdx.x*blockDim.x+threadIdx.x; if(group>=k/16)return; \
    H16 v; \
    if (row>=0 && row<n) decode16<F>(w,t,row,k,group,v); \
    else { for(int j=0;j<8;j++) v.v[j]=__float2half2_rn(0.f); } \
    v.store(out+Size(i)*k+group*16); \
}
GEN(4)
GEN(6)
GEN(8)
GEN(41)
GEN(61)
GEN(42)
GEN(62)


GEMV(43,1) GEMV(43,2) GEMV(43,3) GEMV(43,4)
