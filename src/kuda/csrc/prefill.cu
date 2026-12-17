// SPDX-License-Identifier: Apache-2.0
#include "pack.cuh"
#include <mma.h>
using namespace nvcuda;

// Four warps produce a 64 by 64 output tile. Decode directly into shared
// memory in K=32 slices. Only this tile (not a whole weight matrix) expands.
union Smem {
    struct { H a[64][48]; H b[64][48]; } operands;
    float out[64][64];
};

template<int F> KD void tiled(const Byte *w,const void *table,const H *x,
                          const float *bias,H *out,int m,int n,int k, Smem& s) {
    int row0=blockIdx.y*64, col0=blockIdx.x*64;
    int tx=threadIdx.x, warp=tx/32, wr=(warp/2)*32, wc=(warp&1)*32;
    int lane_row=tx/2, lane_col=(tx&1)*16;
    using Acc=wmma::fragment<wmma::accumulator,16,16,16,float>;
    Acc acc[2][2];
    #pragma unroll
    for (int i=0;i<2;i++) {
        #pragma unroll
        for (int j=0;j<2;j++) wmma::fill_fragment(acc[i][j],0.f);
    }
    for (int kk=0;kk<k;kk+=32) {
        H16 tileA, tileB;
        if (row0+lane_row<m)
            tileA.load(x+Size(row0+lane_row)*k+kk+lane_col);
        else {
            #pragma unroll
            for(int z=0;z<8;z++) tileA.v[z]=__float2half2_rn(0.f);
        }
        if (col0+lane_row<n)
            decode16<F>(w,table,col0+lane_row,k,(kk+lane_col)/16,tileB);
        else {
            #pragma unroll
            for(int z=0;z<8;z++) tileB.v[z]=__float2half2_rn(0.f);
        }
        tileA.store(&s.operands.a[lane_row][lane_col]);
        tileB.store(&s.operands.b[lane_row][lane_col]);
        __syncthreads();
        #pragma unroll
        for(int h=0;h<32;h+=16){
            wmma::fragment<wmma::matrix_a,16,16,16,H,wmma::row_major> afrag[2];
            wmma::fragment<wmma::matrix_b,16,16,16,H,wmma::col_major> bfrag[2];
            #pragma unroll
            for(int i=0;i<2;i++){
                wmma::load_matrix_sync(afrag[i],&s.operands.a[wr+16*i][h],48);
                wmma::load_matrix_sync(bfrag[i],&s.operands.b[wc+16*i][h],48);
            }
            #pragma unroll
            for(int i=0;i<2;i++){
                #pragma unroll
                for(int j=0;j<2;j++) wmma::mma_sync(acc[i][j],afrag[i],bfrag[j],acc[i][j]);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for(int i=0;i<2;i++){
        #pragma unroll
        for(int j=0;j<2;j++)
            wmma::store_matrix_sync(&s.out[wr+16*i][wc+16*j],acc[i][j],64,wmma::mem_row_major);
    }
    __syncthreads();
    for(int off=tx; off<4096; off+=128){
        int row=row0+off/64,col=col0+off%64;
        if(row<m && col<n)
            out[Size(row)*n+col]=__float2half_rn(s.out[off/64][off%64]+(bias ? bias[col] : 0.f));
    }
}

#define TILED(F) ENTRY void mm_##F(const Byte* w,const void *t,const H* x,const float* bias,H *out,int m,int n,int k){ \
    __shared__ __align__(32) Smem sm; tiled<F>(w,t,x,bias,out,m,n,k,sm); \
}
TILED(4)
TILED(6)
TILED(8)
TILED(41)
TILED(61)
TILED(42)
TILED(62)

