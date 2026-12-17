// SPDX-License-Identifier: Apache-2.0
// New test-only implementations of six entry points that the upstream
// opseq harness calls but does not ship in scripts/ops_all.cu. These are
// never appended to the production KUDA operator module.
#include "../src/volta_dp.cuh"
#include <cuda_fp16.h>
extern "C" __global__ void sh2test(unsigned *out,const unsigned *in) {
    __shared__ unsigned data[768];
    unsigned i=threadIdx.x;
    for (unsigned j=i;j<768;j+=256) data[j]=in[j];
    __syncthreads();
    for (unsigned j=i;j<768;j+=256)
        out[j]=__shfl_xor_sync(0xffffffffu,data[j^128],1);
}
extern "C" __global__ void scaletest(int *out,const unsigned *in) {
    int t=threadIdx.x;
    uint4 h=reinterpret_cast<const uint4*>(in)[t];
    for (int j=0;j<8;j++){
        int s=(h.y>>(8*(j&3)))&63u;
        if(j>=4) s=((h.w>>(8*(j-4)))&15u) | (((h.y>>(8*(j-4)))>>6)<<4 & 48u);
        out[t*8+j]=s;
    }
}
extern "C" __global__ void bptest(unsigned *out,const unsigned *in) {
    int t=threadIdx.x;
    unsigned a=in[t],b=in[t+32];
    out[t]=__byte_perm(a,b,0x5410);
    out[t+32]=__byte_perm(a,b,0x7632);
    out[t+64]=__byte_perm(a,b,0x3210);
    out[t+96]=__byte_perm(a,b,0x7654);
}
extern "C" __global__ void htest(float *out,const unsigned *in) {
    int t=threadIdx.x;
    out[t]=__half2float(__ushort_as_half((unsigned short)in[t]));
}
extern "C" __global__ void red_test(float *out,const float *in) {
    int i=threadIdx.x;
    float s=in[i];
    for (int d=16; d>0; d>>=1) s+=__shfl_xor_sync(0xffffffffu,s,d);
    __shared__ float totals[2];
    if((i&31)==0) totals[i>>5]=s;
    __syncthreads();
    out[i]=totals[0]+totals[1];
}
extern "C" __global__ void mma_test(int *out,const unsigned *a,const unsigned *b) {
    int i=threadIdx.x;
    kv::put(out+4*i,kv::mma<4>(a[0],a[1],a[2],a[3],b[0],b[1],0));
    kv::put(out+128+4*i,kv::mma<8>(a[0],a[1],a[2],a[3],b[0],b[1],0));
}
