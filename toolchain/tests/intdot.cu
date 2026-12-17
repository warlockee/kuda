// SPDX-License-Identifier: Apache-2.0
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cooperative_groups.h>
#if defined(__CUDA_ARCH__)
#include <cuda/std/numbers> // Requires the new CCCL tree on this system.
#endif
#define GPU(x) do { auto r=(x); if (r!=cudaSuccess) { \
    std::fprintf(stderr,"%s: %s\n",#x,cudaGetErrorString(r)); return 1; } } while(0)

extern "C" __global__ void dot_test(const unsigned *in, unsigned *out) {
#if defined(__CUDA_ARCH__)
    __shared__ unsigned arg[128];
    unsigned t=threadIdx.x, i=blockIdx.x*blockDim.x+t;
    arg[t]=__ldg(in+i);
    cooperative_groups::this_thread_block().sync();
    unsigned a=arg[t], b=arg[t^1];
    unsigned *r=out+i*7;
    r[0]=__dp4a(int(a),int(b),-41);
    r[1]=__dp4a(a,b,29u);
    r[2]=__dp2a_lo(int(a),int(b),-41);
    r[3]=__dp2a_lo(a,b,29u);
    r[4]=__dp2a_hi(int(a),int(b),-41);
    r[5]=__dp2a_hi(a,b,29u);
    r[6]=__float2uint_rn(cuda::std::numbers::pi_v<float>*100.0f);
#endif
}
int main(int argc,char**argv) {
    constexpr int count=1024;
    unsigned *x,*y,in[count],out[count*7];
    for (unsigned i=0;i<count;++i) in[i]=(i*2654435761u)^0xf9762289u;
    GPU(cudaSetDevice(argc>1 ? std::atoi(argv[1]) : 0));
    GPU(cudaMalloc(&x,sizeof(in))); GPU(cudaMalloc(&y,sizeof(out)));
    GPU(cudaMemcpy(x,in,sizeof(in),cudaMemcpyHostToDevice));
    dot_test<<<count/128,128>>>(x,y);
    GPU(cudaGetLastError());
    GPU(cudaMemcpy(out,y,sizeof(out),cudaMemcpyDeviceToHost));
    GPU(cudaFree(x)); GPU(cudaFree(y));
    for(int i=0;i<count;++i){
        unsigned a=in[i], b=in[i^1];
        int ref[7]={-41,29,-41,29,-41,29,314};
        for(int j=0;j<4;++j){
            int aa=(a>>(8*j))&255, bb=(b>>(8*j))&255;
            int h=(a>>(16*(j&1)))&65535;
            int sa=aa<128 ? aa : aa-256, sb=bb<128 ? bb : bb-256;
            int sh=h<32768 ? h : h-65536;
            ref[0]+=sa*sb; ref[1]+=aa*bb;
            ref[j<2 ? 2:4]+=sh*sb; ref[j<2 ? 3:5]+=h*bb;
        }
        for(int j=0;j<7;++j) if (out[7*i+j] != unsigned(ref[j])) {
            std::fprintf(stderr,"mismatch row=%d op=%d\n",i,j); return 2;
        }
    }
    std::puts("PASS signed/unsigned DP2A/DP4A (6144 checks), cooperative groups, cuda::std::numbers");
}
