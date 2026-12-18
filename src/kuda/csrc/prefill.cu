// SPDX-License-Identifier: Apache-2.0
// Decode integer codes in K=32 slices. WMMA accumulates in FP32. Small
// output grids can partition the inner dimension among independent CTAs.
// Only FP32 output partials are stored, never a dense weight matrix.
#include "pack.cuh"
#include <mma.h>
using namespace nvcuda;
template<int F,int M,int N,int R,int C>
KD void fused(const Byte* __restrict__ w,const void* table,const H* __restrict__ x,
              const float* bias,H* out,float* partial,int m,int n,int k,H* shared) {
    constexpr int L=48;
    constexpr int NR=M/(R*16), NC=N/(C*16),NT=NR*NC*32;
    const int t=threadIdx.x, warp=t>>5, i=(warp/NC)*R*16, j=(warp%NC)*C*16;
    const int m0=blockIdx.y*M, n0=blockIdx.x*N;
    H* A=shared;H* B=A+M*L;
    using Acc=wmma::fragment<wmma::accumulator,16,16,16,float>;
    Acc acc[R][C];
    #pragma unroll
    for(int r=0;r<R;r++){
        #pragma unroll
        for(int c=0;c<C;c++)wmma::fill_fragment(acc[r][c],0.f);
    }
    for(int kk=blockIdx.z*32;kk<k;kk+=gridDim.z*32){
        #pragma unroll
        for(int e=0;e<(M*2+NT-1)/NT;e++){
            int u=t+e*NT, rr=u/2, off=(u&1)*16;
            if(rr<M){
                H16 val;
                if(m0+rr<m)val.load(x+Size(m0+rr)*k+kk+off);
                else for(int z=0;z<8;z++)val.v[z]=__float2half2_rn(0.f);
                val.store(A+rr*L+off);
            }
        }
        #pragma unroll
        for(int e=0;e<(N*2+NT-1)/NT;e++){
            int u=t+e*NT, rr=u/2, off=(u&1)*16;
            if(rr<N){
                H16 val;
                if(n0+rr<n)decode16<F>(w,table,n0+rr,k,(kk+off)/16,val);
                else for(int z=0;z<8;z++)val.v[z]=__float2half2_rn(0.f);
                val.store(B+rr*L+off);
            }
        }
        __syncthreads();
        #pragma unroll
        for(int h=0;h<32;h+=16){
            wmma::fragment<wmma::matrix_a,16,16,16,H,wmma::row_major> u[R];
            wmma::fragment<wmma::matrix_b,16,16,16,H,wmma::col_major> v[C];
            #pragma unroll
            for(int r=0;r<R;r++)wmma::load_matrix_sync(u[r],A+(i+16*r)*L+h,L);
            #pragma unroll
            for(int c=0;c<C;c++)wmma::load_matrix_sync(v[c],B+(j+16*c)*L+h,L);
            #pragma unroll
            for(int r=0;r<R;r++){
                #pragma unroll
                for(int c=0;c<C;c++)wmma::mma_sync(acc[r][c],u[r],v[c],acc[r][c]);
            }
        }
        __syncthreads();
    }
    // Each warp reuses a private 16x16 tile for output. No dependency
    // on undocumented lane-to-element mapping within WMMA fragments.
    static_assert((M+N)*L*sizeof(H)>=NR*NC*256*sizeof(float));
    float* buf=(float*)shared+warp*256;
    const int lane=t%32;
    #pragma unroll
    for(int r=0;r<R;r++){
        #pragma unroll
        for(int c=0;c<C;c++){
            wmma::store_matrix_sync(buf,acc[r][c],16,wmma::mem_row_major);
            __syncwarp();
            const int col=n0+j+16*c+(lane&15);
            const float b=(bias && !partial && col<n) ? bias[col] : 0.f;
            #pragma unroll
            for(int s=0;s<8;s++){
                int row=m0+i+16*r+lane/16+2*s;
                if(row<m && col<n){
                    float v=buf[lane+32*s];
                    if(partial)partial[(Size(blockIdx.z)*m+row)*n+col]=v;
                    else out[Size(row)*n+col]=__float2half_rn(v+b);
                }
            }
            __syncwarp();
        }
    }
}

#define TILE(F,M,N,R,C) \
ENTRY void mm_##F##_##M##_##N(const Byte*w,const void*t,const H*x,const float*bias,H*y, \
                                float* tmp,int m,int n,int k){ \
    __shared__ __align__(32) H sm[(M+N)*48]; \
    fused<F,M,N,R,C>(w,t,x,bias,y,tmp,m,n,k,sm); \
}
#define GROUP(F,A,B) \
    TILE(F,32,64,2,1) \
    TILE(F,64,64,2,2) \
    TILE(F,64,128,2,2) \
    TILE(F,128,128,A,B)
GROUP(4,4,2)
GROUP(5,4,2)
GROUP(41,4,2)
GROUP(44,4,2)
GROUP(42,4,2)
GROUP(52,4,2)
GROUP(6,2,4)
GROUP(61,2,4)
GROUP(62,2,4)
GROUP(8,4,2)

ENTRY void merge_mm(const float* partial,const float* bias,H* out,int m,int n,int count) {
    int p=blockIdx.x*blockDim.x+threadIdx.x;
    if(p>=m*n)return;
    float sum=0.f;
    for(int j=0;j<count;j++)sum+=partial[p+Size(j)*m*n];
    out[p]=__float2half_rn(sum+(bias?bias[p%n]:0.f));
}
