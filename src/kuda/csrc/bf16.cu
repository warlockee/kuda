// SPDX-License-Identifier: Apache-2.0
// BF16 is a storage format here. No native bfloat16 instructions are used.
// Scale independently over 16 K values per row and output channel. A tile
// may use FP16 WMMA only if the FP16 conversion is lossless for both inputs.
#include "base.cuh"
#include <mma.h>
using namespace nvcuda;
using BF=unsigned short;

KD float widen(BF bits) { return __uint_as_float(unsigned(bits)<<16); }
KD BF narrow(float x) {
    unsigned v=__float_as_uint(x);
    if ((v&0x7fffffffu)>0x7f800000u) return BF((v>>16)|0x40u);
    return BF((v+0x7fffu+((v>>16)&1u))>>16);
}

ENTRY void bf_round(const float *x,BF *y,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)y[i]=narrow(x[i]);
}
ENTRY void bf_widen(const BF *x,float *y,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)y[i]=widen(x[i]);
}
ENTRY void bf_swiglu(const BF *x,const BF *y,BF *out,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)out[i]=narrow(silu_f32(widen(x[i]))*widen(y[i]));
}
ENTRY void bf_norm(const BF *x,const float *w,BF *out,int k,float eps) {
    __shared__ float sh[8];
    int t=threadIdx.x;
    Size row=Size(blockIdx.x)*k;
    float a=0.f;
    for(int i=t;i<k;i+=256)a=fmaxf(a,fabsf(widen(x[row+i])));
    a=warp_max(a);
    if(!(t&31)) sh[t/32]=a;
    __syncthreads();
    if(t<32){
        float sel=warp_max(t<8?sh[t]:0.f);
        if(!t)sh[0]=fmaxf(sel,sqrtf(eps));
    }
    __syncthreads();
    float div=sh[0];
    __syncthreads();
    float acc=0.f;
    for(int i=t;i<k;i+=256){
        float z=widen(x[row+i])/div;
        acc=fmaf(z,z,acc);
    }
    float inv=rsqrtf(block_add(acc,sh)/k + (eps/div)/div);
    for(int i=t;i<k;i+=256) out[row+i]=narrow((widen(x[row+i])/div)*inv*w[i]);
}

// In each warp, two lanes cooperate on each input row. Use a fixed 16x16
// fragment shape and bounded shared memory on both sm_70 and sm_75.
struct __align__(32) BFWorkspace {
    union { H h[16][16]; float f[16][16]; } a,b;
    float c[16][16];
    int ax[16],bx[16];
};

template<bool FP32> KD void project_bf(const BF *x,const BF *w,const float *bias,void *out,
                                   int m,int n,int k,int *count,BFWorkspace& s) {
    int lane=threadIdx.x&31,half=lane>>4,r=lane&15;
    int r0=blockIdx.y*16, c0=blockIdx.x*16;
    float acc[8]={};
    for(int start=0;start<k;start+=16) {
        float a[8],b[8],am=0.f,bm=0.f;
        bool finite=true;
        #pragma unroll
        for(int i=0;i<8;i++){
            int kk=start+i+8*half;
            a[i]=(r0+r<m && kk<k)? widen(x[Size(r0+r)*k+kk]) : 0.f;
            b[i]=(c0+r<n && kk<k)? widen(w[Size(c0+r)*k+kk]) : 0.f;
            am=fmaxf(am,fabsf(a[i])); bm=fmaxf(bm,fabsf(b[i]));
            finite=finite && isfinite(a[i]) && isfinite(b[i]);
        }
        am=fmaxf(am,__shfl_xor_sync(0xffffffff,am,16));
        bm=fmaxf(bm,__shfl_xor_sync(0xffffffff,bm,16));
        // A small integer power of two changes only the exponent.
        int ax=am>0.f && isfinite(am)?ilogbf(am)-12:0;
        int bx=bm>0.f && isfinite(bm)?ilogbf(bm)-12:0;
        if(!half){s.ax[r]=ax;s.bx[r]=bx;}
        #pragma unroll
        for(int i=0;i<8;i++){
            H u=__float2half_rn(ldexpf(a[i],-ax)),v=__float2half_rn(ldexpf(b[i],-bx));
            s.a.h[r][8*half+i]=u; s.b.h[r][8*half+i]=v;
            finite=finite && ldexpf(__half2float(u),ax)==a[i] && ldexpf(__half2float(v),bx)==b[i];
        }
        __syncwarp();
        bool exact=__all_sync(0xffffffff,finite);
        if(count && !lane)atomicAdd(count+(exact?0:1),1);
        if(exact){
            wmma::fragment<wmma::matrix_a,16,16,16,H,wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b,16,16,16,H,wmma::col_major> fb;
            wmma::fragment<wmma::accumulator,16,16,16,float> fc;
            wmma::load_matrix_sync(fa,&s.a.h[0][0],16);
            wmma::load_matrix_sync(fb,&s.b.h[0][0],16);
            wmma::fill_fragment(fc,0.f);
            wmma::mma_sync(fc,fa,fb,fc);
            wmma::store_matrix_sync(&s.c[0][0],fc,16,wmma::mem_row_major);
            __syncwarp();
            #pragma unroll
            for(int i=0;i<8;i++){
                int col=i*2+half;
                acc[i]+=ldexpf(s.c[r][col],ax+s.bx[col]);
            }
        }else{
            // Retain the original FP32 values, including very distant exponents.
            #pragma unroll
            for(int i=0;i<8;i++) {
                s.a.f[r][8*half+i]=a[i]; s.b.f[r][8*half+i]=b[i];
            }
            __syncwarp();
            #pragma unroll
            for(int i=0;i<8;i++){
                int col=i*2+half;
                #pragma unroll
                for(int j=0;j<16;j++)acc[i]=fmaf(s.a.f[r][j],s.b.f[col][j],acc[i]);
            }
        }
        __syncwarp();
    }
    #pragma unroll
    for(int i=0;i<8;i++){
        int col=c0+2*i+half;
        if(r0+r<m && col<n){
            Size off=Size(r0+r)*n+col;
            float y=acc[i]+(bias?bias[col]:0.f);
            if constexpr(FP32)static_cast<float*>(out)[off]=y;
            else static_cast<BF*>(out)[off]=narrow(y);
        }
    }
}
#define BFPROJ(name,fp) ENTRY void name(const BF *x,const BF *w,const float *bias,void *out,int m,int n,int k,int *count){ \
    __shared__ BFWorkspace tile; project_bf<fp>(x,w,bias,out,m,n,k,count,tile); \
}
BFPROJ(bf_linear,false)
BFPROJ(bf_linear_fp32,true)

