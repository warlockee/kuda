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
            if constexpr (Bits==5) hi|=((ab>>4)&0x00010001u)<<i;
            if constexpr (Bits==6) hi|=((ab>>4)&0x00030003u)<<(2*i);
        }
    }
    if constexpr (Bits==8) reinterpret_cast<uint4*>(row)[g]=make_uint4(v[0],v[1],v[2],v[3]);
    else if constexpr (Bits==5) store5(row,k,g,v[0],v[1],hi);
    else {
        reinterpret_cast<uint2*>(row)[g]=make_uint2(v[0],v[1]);
        if constexpr (Bits==6) reinterpret_cast<unsigned*>(row+k/2)[g]=hi;
    }
}
#define PACK(B) ENTRY void pack_##B(const signed char *q, Byte *w, int n,int k){pack_row<B>(q,w,n,k);}
PACK(4)
PACK(5)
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
GEN(5)
GEN(6)
GEN(8)
GEN(41)
GEN(44)
GEN(61)
GEN(42)
GEN(52)
GEN(62)


GEMV(43,1) GEMV(43,2) GEMV(43,3) GEMV(43,4)

// Qwen GGUF can use Q4_K/Q6_K or Q5_0/Q8_0 for QK/V. Decode
// each in its native format and fill one contiguous QKV output.
template<int F,int FV,int B>
KD void mixed_projection(const Byte* wq,const void* tq,const Byte* wk,const void* tk,
                          const Byte* wv,const void* tv,const H* x,const float* bias,
                          H* out,int nq,int nk,int width) {
    const int j=blockIdx.x*4+threadIdx.x/32, n=nq+2*nk;
    if(j>=n)return;
    float sum[B];
    if(j>=nq+nk)gemv_row<FV,B>(wv,tv,x,j-nq-nk,width,sum);
    else gemv_row<F,B>(j<nq?wq:wk,j<nq?tq:tk,x,j<nq?j:j-nq,width,sum);
    if(!(threadIdx.x&31)) {
        #pragma unroll
        for(int b=0;b<B;b++)out[Size(b)*n+j]=__float2half_rn(sum[b]+(bias?bias[j]:0.f));
    }
}

#define MIXED(NAME,F,FV,B) ENTRY void NAME##_##F##_##B(const Byte* wq,const void* tq,const Byte* wk,const void* tk, \
        const Byte* wv,const void* tv,const H* x,const float* bias,H* out,int nq,int nk,int width) { \
        mixed_projection<F,FV,B>(wq,tq,wk,tk,wv,tv,x,bias,out,nq,nk,width); }
#define MIXED_BATCHES(NAME,F,FV) \
    MIXED(NAME,F,FV,1) MIXED(NAME,F,FV,2) MIXED(NAME,F,FV,3) MIXED(NAME,F,FV,4)
MIXED_BATCHES(q4q6,42,62)
MIXED_BATCHES(q4q6,43,62)
MIXED_BATCHES(q5q8,5,8)

// Match the separate FP16 projection followed by the FP16 residual.
#define RESIDUAL(F) ENTRY void mv_add_##F(const Byte *w,const void *table,const H *x,const H *residual,H *out,int n,int k){ \
    int row=blockIdx.x*4+threadIdx.x/32; \
    if(row>=n)return; \
    float sum[1]; gemv_row<F,1>(w,table,x,row,k,sum); \
    if(!(threadIdx.x&31))out[row]=__hadd(residual[row],__float2half_rn(sum[0])); \
}
RESIDUAL(5)
RESIDUAL(42)
RESIDUAL(43)
RESIDUAL(44)
RESIDUAL(62)
RESIDUAL(8)

// Multiple warps per down-projection row keep enough independent loads
// outstanding for a wide K. The dispatch only uses this at batch one.
template<int F>
KD void wide_project(const Byte* w,const void* table,const H* x,const float* bias,const H* r,H* y,int k,float* scratch) {
    const int row=blockIdx.x, lane=threadIdx.x;
    float v=0.f;
    for(int g=lane;g<k/16;g+=128){
        H16 a,b;
        a.load(x+g*16);
        decode16<F>(w,table,row,k,g,b);
        v+=dot16(a,b);
    }
    v=warp_add(v);
    if(!(lane&31))scratch[lane/32]=v;
    __syncthreads();
    if(!lane){
        float sum=(scratch[0]+scratch[1])+(scratch[2]+scratch[3]);
        H val=__float2half_rn(sum+(bias ? bias[row] : 0.f));
        y[row]=r ? __hadd(r[row],val) : val;
    }
}
#define WIDE(F) ENTRY void wide_##F(const Byte*w,const void*t,const H*x,const float* bias,const H*r,H*y,int k){ \
    __shared__ float s[4];wide_project<F>(w,t,x,bias,r,y,k,s); }
WIDE(62)
WIDE(8)

// Reorder checkpoint INT4 nibbles once at load time. Preserve the original
// codes, scale and zero point. No dense weight matrix is constructed.
ENTRY void affine_repack(const unsigned* weights, const unsigned* zeros, const float* scales,
                         uint2* out, float2* coeff, int n, int k, int group_size,
                         int target_group, int awq, int zero_offset) {
    const int row=blockIdx.x*32+threadIdx.x;
    const int base=(blockIdx.y*8+threadIdx.y)*16;
    if(row>=n || base>=k)return;
    // AWQ GEMM stores logical output columns 0,2,4,6,1,3,5,7 in each word.
    const int col=awq ? (row%8)/2+4*(row%2) : row%8;
    const int shift=4*col;
    unsigned words[2]={};
    #pragma unroll
    for(int i=0;i<16;i++) {
        unsigned word=awq ? weights[Size(base+i)*(n/8)+row/8] : weights[Size((base+i)/8)*n+row];
        unsigned code=(word>>(awq ? shift : 4*(i%8)))&15;
        words[i/8] |= code<<((i%2)*16+((i/2)%4)*4);
    }
    out[Size(row)*(k/16)+base/16]=make_uint2(words[0],words[1]);
    if(base%target_group==0) {
        const int group=base/group_size;
        int zero=int((zeros[Size(group)*(n/8)+row/8]>>shift)&15)+zero_offset;
        float scale=scales[Size(group)*n+row];
        coeff[Size(row)*(k/target_group)+base/target_group]=make_float2(scale,-scale*zero);
    }
}
