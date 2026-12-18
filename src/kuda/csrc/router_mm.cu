// SPDX-License-Identifier: Apache-2.0
// Batch-one classification. Each graph executes an exact 32, 48 or 64
// row bucket. The large Q4_K gate/up projections can use K-major tiles
// without changing the packed values, coefficient precision or dot products.
#include "pack.cuh"
#include <mma.h>
using namespace nvcuda;

template<int F,int M,int R,int C,int Pad,bool Tiled>
KD void route_mm(const Byte* __restrict__ w,const void* table,const H* __restrict__ x,H* y,
                 float* partial,int n,int k,H* shared) {
    constexpr int L=64+Pad, NR=M/(R*16), NC=4/C, NT=NR*NC*32;
    static_assert(M%(R*16)==0 && 4%C==0 && (!Tiled || F==42));
    static_assert((M+64)*L*sizeof(H)>=NR*NC*256*sizeof(float));
    int t=threadIdx.x, warp=t/32, lane=t%32;
    int i=(warp/NC)*R*16, j=(warp%NC)*C*16, n0=blockIdx.x*64;
    H* a=shared;
    H* b=a+M*L;
    wmma::fragment<wmma::accumulator,16,16,16,float> acc[R][C];
    #pragma unroll
    for(int r=0;r<R;r++) {
        #pragma unroll
        for(int c=0;c<C;c++) wmma::fill_fragment(acc[r][c],0.f);
    }
    for(int kk=blockIdx.z*64;kk<k;kk+=gridDim.z*64) {
        int offset=(t%4)*16;
        #pragma unroll
        for(int e=0;e<(4*M+NT-1)/NT;e++) {
            int row=(e*NT+t)/4;
            if(row>=M) continue;
            // Copy directly to shared memory. A local H16 may spill in
            // the Volta build and add a load/store pair per K iteration.
            const auto src=reinterpret_cast<const uint4*>(x+Size(row)*k+kk+offset);
            auto dst=reinterpret_cast<uint4*>(a+row*L+offset);
            dst[0]=src[0]; dst[1]=src[1];
        }
        #pragma unroll
        for(int e=0;e<(256+NT-1)/NT;e++) {
            int row=(e*NT+t)/4;
            if(row>=64) continue;
            H16 v;
            if constexpr(Tiled) {
                // Each 256-weight block owns four 32-byte code tiles. Adjacent
                // output channels share a contiguous 64-weight stripe. Rebase
                // to let decode16 select its original quarter and metadata.
                int tile=kk/64, q=tile%4;
                Size idx=Size(tile)*n+n0+row;
                const Byte* codes=w+(idx-q)*32;
                auto meta=static_cast<const uint4*>(table)+Size(tile/4)*n+n0+row;
                decode16<42>(codes,meta,0,256,q*4+t%4,v);
            } else {
                decode16<F>(w,table,n0+row,k,(kk+offset)/16,v);
            }
            v.store(b+row*L+offset);
        }
        __syncthreads();
        #pragma unroll
        for(int p=0;p<64;p+=16) {
            wmma::fragment<wmma::matrix_a,16,16,16,H,wmma::row_major> u[R];
            wmma::fragment<wmma::matrix_b,16,16,16,H,wmma::col_major> v[C];
            #pragma unroll
            for(int r=0;r<R;r++) wmma::load_matrix_sync(u[r],a+(i+16*r)*L+p,L);
            #pragma unroll
            for(int c=0;c<C;c++) wmma::load_matrix_sync(v[c],b+(j+16*c)*L+p,L);
            #pragma unroll
            for(int r=0;r<R;r++) {
                #pragma unroll
                for(int c=0;c<C;c++) wmma::mma_sync(acc[r][c],u[r],v[c],acc[r][c]);
            }
        }
        __syncthreads();
    }
    float* buf=reinterpret_cast<float*>(shared)+warp*256;
    #pragma unroll
    for(int r=0;r<R;r++) {
        #pragma unroll
        for(int c=0;c<C;c++) {
            wmma::store_matrix_sync(buf,acc[r][c],16,wmma::mem_row_major);
            __syncwarp();
            int col=n0+j+16*c+lane%16;
            #pragma unroll
            for(int s=0;s<8;s++) {
                int row=i+16*r+lane/16+2*s;
                float v=buf[lane+32*s];
                if(partial) partial[(Size(blockIdx.z)*M+row)*n+col]=v;
                else y[Size(row)*n+col]=__float2half_rn(v);
            }
            __syncwarp();
        }
    }
}

#define ROUTE(Name,F,M,R,C,Pad,Tiled) \
ENTRY void Name(const Byte* w,const void* meta,const H* x,H* y,float* tmp,int n,int k) { \
    __shared__ __align__(32) H sm[(M+64)*(64+Pad)]; \
    route_mm<F,M,R,C,Pad,Tiled>(w,meta,x,y,tmp,n,k,sm); \
}
ROUTE(route_gate_32,42,32,1,2,24,true)
ROUTE(route_gate_48,42,48,1,4,8,true)
ROUTE(route_gate_64,42,64,1,2,8,true)
#define REGULAR(F) \
ROUTE(route_##F##_48,F,48,1,4,8,false) \
ROUTE(route_##F##_64,F,64,2,2,8,false)
REGULAR(42)
REGULAR(52)
REGULAR(62)
