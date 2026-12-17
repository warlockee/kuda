// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cmath>
#include <cstdint>

using H = __half;
using H2 = __half2;
using Byte = unsigned char;
using Size = unsigned long long;

#define KD __device__ __forceinline__
#define ENTRY extern "C" __global__

KD float warp_add(float v) {
    #pragma unroll
    for (int s=16;s;s>>=1) v+=__shfl_xor_sync(0xffffffffu,v,s);
    return v;
}
KD float warp_max(float v) {
    #pragma unroll
    for (int s=16;s;s>>=1) v=fmaxf(v,__shfl_xor_sync(0xffffffffu,v,s));
    return v;
}
KD float block_add(float x, float *sh) {
    x=warp_add(x);
    if ((threadIdx.x & 31)==0) sh[threadIdx.x>>5]=x;
    __syncthreads();
    if (threadIdx.x<32) {
        float total=warp_add(threadIdx.x<blockDim.x/32 ? sh[threadIdx.x] : 0.f);
        if (!threadIdx.x) sh[0]=total;
    }
    __syncthreads();
    return sh[0];
}

KD float silu_f32(float x) {
    float z=__expf(-fabsf(x));
    return x*((x>=0.f ? 1.f : z)/(1.f+z));
}
struct __align__(16) H16 {
    H2 v[8];
    KD void load(const H *p) {
        const uint4* src = reinterpret_cast<const uint4*>(p);
        uint4* dst = reinterpret_cast<uint4*>(v);
        dst[0]=src[0];
        dst[1]=src[1];
    }
    KD void store(H *p) const {
        uint4* dst = reinterpret_cast<uint4*>(p);
        const uint4* src = reinterpret_cast<const uint4*>(v);
        dst[0]=src[0];
        dst[1]=src[1];
    }
};

KD H2 as_h2(unsigned x) {
    return __halves2half2(__ushort_as_half(x&65535),__ushort_as_half(x>>16));
}
KD unsigned bits_h2(H2 x) {
    return unsigned(__half_as_ushort(x.x)) | (unsigned(__half_as_ushort(x.y))<<16);
}
KD float dot16(const H16 &a, const H16 &b) {
    float x=0.f,y=0.f,z=0.f,w=0.f;
    #pragma unroll
    for (int i=0;i<8;i+=2) {
        float2 p=__half22float2(a.v[i]), q=__half22float2(b.v[i]);
        float2 r=__half22float2(a.v[i+1]), s=__half22float2(b.v[i+1]);
        x=fmaf(p.x,q.x,x); y=fmaf(p.y,q.y,y);
        z=fmaf(r.x,s.x,z); w=fmaf(r.y,s.y,w);
    }
    return (x+y)+(z+w);
}

