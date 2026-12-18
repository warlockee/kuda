// SPDX-License-Identifier: Apache-2.0
// Short Qwen3.5 prompts (5..32 tokens). Four warps cover a 32 x N output.
// Load groups of 64 or 128 consecutive weights, amortizing the GGUF
// affine metadata and two block barriers over a longer K interval.
// Dispatch requires complete K tiles and N tiles. Tail rows are padded.
#include "pack.cuh"
#include <mma.h>
using namespace nvcuda;

template<int F, int N, int K>
KD void project(const Byte *w, const void *meta, const H *x,
                H *y, float *partials, int m, int n, int k, H *sm) {
    constexpr int stride=K+16, cols=N/32, lanes=K/16;
    const int t=threadIdx.x, lane=t%32, warp=t/32;
    const int n0=blockIdx.x*N, i=(warp/2)*16, j=(warp%2)*16*cols;
    H *a=sm, *b=sm+32*stride;
    wmma::fragment<wmma::accumulator,16,16,16,float> acc[cols];
    #pragma unroll
    for (int c=0;c<cols;++c) wmma::fill_fragment(acc[c],0.f);
    for (int kk=blockIdx.z*K;kk<k;kk+=gridDim.z*K) {
        const int col=(t%lanes)*16;
        #pragma unroll
        for (int r=t/lanes;r<32;r+=128/lanes) {
            H16 v;
            if (r<m) v.load(x+Size(r)*k+kk+col);
            else for (int p=0;p<8;++p) v.v[p]=__float2half2_rn(0.f);
            v.store(a+r*stride+col);
        }
        #pragma unroll
        for (int r=t/lanes;r<N;r+=128/lanes) {
            H16 v;
            decode16<F>(w,meta,n0+r,k,(kk+col)/16,v);
            v.store(b+r*stride+col);
        }
        __syncthreads();
        #pragma unroll
        for (int p=0;p<K;p+=16) {
            wmma::fragment<wmma::matrix_a,16,16,16,H,wmma::row_major> u;
            wmma::load_matrix_sync(u,a+i*stride+p,stride);
            #pragma unroll
            for (int c=0;c<cols;++c) {
                wmma::fragment<wmma::matrix_b,16,16,16,H,wmma::col_major> v;
                wmma::load_matrix_sync(v,b+(j+c*16)*stride+p,stride);
                wmma::mma_sync(acc[c],u,v,acc[c]);
            }
        }
        __syncthreads();
    }
    float *buf=reinterpret_cast<float*>(sm)+warp*256;
    #pragma unroll
    for (int c=0;c<cols;++c) {
        wmma::store_matrix_sync(buf,acc[c],16,wmma::mem_row_major);
        __syncwarp();
        #pragma unroll
        for (int r=0;r<8;++r) {
            const int row=i+2*r+lane/16, col=n0+j+16*c+lane%16;
            if (row<m) {
                float v=buf[32*r+lane];
                if (partials) partials[(Size(blockIdx.z)*m+row)*n+col]=v;
                else y[Size(row)*n+col]=__float2half_rn(v);
            }
        }
        __syncwarp();
    }
}

#define SHORT(F,N,K) \
ENTRY void hybrid_mm_##F##_##N(const Byte *w,const void *meta,const H *x, \
                                H *y,float *tmp,int m,int n,int k) { \
    __shared__ __align__(32) H sm[(32+N)*(K+16)]; \
    project<F,N,K>(w,meta,x,y,tmp,m,n,k,sm); \
}
SHORT(42,32,128)
SHORT(42,64,64)
SHORT(52,64,64)
SHORT(62,64,64)
