// SPDX-License-Identifier: Apache-2.0
// Gated, causal GQA with 256 channels. Each warp reads one cached KV row
// with a single aligned 16-byte load per lane, keeping softmax statistics
// in FP32. Partition the past on decode to use more than one SM per head.
// For an entire prompt or suffix use one block per query and no scratch.
#include "base.cuh"

struct __align__(16) Eight {
    H2 a[4];
};

KD float gate_output(const H *qgk, int t, int nh, int nk, int h, int i) {
    float x=__half2float(qgk[t*(2*nh+nk)*256+(2*h+1)*256+i]);
    return 1.f/(1.f+__expf(-x));
}

ENTRY void hybrid_parts(const H *q, const H *qgk, const H *kc, const H *vc,
                        const int *position, H *out, float *scratch,
                        int nh, int nk, int capacity) {
    const int t=blockIdx.y, h=blockIdx.x, part=blockIdx.z;
    const int i=threadIdx.x, lane=i&31, warp=i>>5;
    const int end=t+(position ? *position : 0);
    const int kv=h/(nh/nk)*capacity;
    const int row=(t*nh+h)*256;
    const Eight query=reinterpret_cast<const Eight*>(q+row)[lane];
    float2 qf[4], sum[4]={};
    #pragma unroll
    for (int j=0;j<4;++j) qf[j]=__half22float2(query.a[j]);
    float top=-INFINITY, total=0.f;
    for (int p=part*8+warp;p<=end;p+=8*gridDim.z) {
        const int idx=(kv+p)*32+lane;
        const Eight key=reinterpret_cast<const Eight*>(kc)[idx];
        const Eight val=reinterpret_cast<const Eight*>(vc)[idx];
        float dot=0.f;
        #pragma unroll
        for (int j=0;j<4;++j) {
            float2 f=__half22float2(key.a[j]);
            dot=fmaf(f.y,qf[j].y,fmaf(f.x,qf[j].x,dot));
        }
        float score=warp_add(dot)*0.0625f;
        float multiplier=__expf(-fabsf(score-top));
        float prev=score>top ? multiplier : 1.f;
        float prob=score>top ? 1.f : multiplier;
        total=fmaf(total,prev,prob);
        #pragma unroll
        for (int j=0;j<4;++j) {
            float2 f=__half22float2(val.a[j]);
            sum[j].x=fmaf(f.x,prob,sum[j].x*prev);
            sum[j].y=fmaf(f.y,prob,sum[j].y*prev);
        }
        top=fmaxf(top,score);
    }
    __shared__ float maxima[8], totals[8];
    __shared__ __align__(16) float values[8][256];
    if (!lane) {
        maxima[warp]=top;
        totals[warp]=total;
    }
    #pragma unroll
    for (int j=0;j<2;++j) {
        float2 left=sum[j*2], right=sum[j*2+1];
        reinterpret_cast<float4*>(values[warp])[2*lane+j]=
            make_float4(left.x,left.y,right.x,right.y);
    }
    __syncthreads();
    float high=maxima[0];
    #pragma unroll
    for (int j=1;j<8;++j) high=fmaxf(high,maxima[j]);
    float acc=0.f, denom=0.f;
    #pragma unroll
    for (int j=0;j<8;++j) {
        // An empty partition has high == -inf. Avoid exp(-inf - -inf).
        float scale=totals[j]>0.f ? __expf(maxima[j]-high) : 0.f;
        acc=fmaf(values[j][i],scale,acc);
        denom=fmaf(totals[j],scale,denom);
    }
    if (gridDim.z==1) {
        out[row+i]=__float2half_rn((acc/denom)*gate_output(qgk,t,nh,nk,h,i));
    } else {
        // Only a one-token decode uses partitions.
        float *dst=scratch+(h*gridDim.z+part)*264;
        dst[i]=acc;
        if (i==0) { dst[256]=high; dst[257]=denom; }
    }
}

ENTRY void hybrid_combine(const float *scratch, const H *qgk, H *out,
                          int nh, int nk, int parts) {
    const int h=blockIdx.x, i=threadIdx.x;
    const float *src=scratch+h*parts*264;
    __shared__ float weights[32];
    if (i<32) {
        float top=i<parts ? src[i*264+256] : -INFINITY;
        float denom=i<parts ? src[i*264+257] : 0.f;
        float high=warp_max(top);
        float w=__expf(top-high);
        float total=warp_add(w*denom);
        weights[i]=w/total;
    }
    __syncthreads();
    float acc=0.f;
    for (int j=0;j<parts;++j) acc=fmaf(weights[j],src[j*264+i],acc);
    out[h*256+i]=__float2half_rn(acc*gate_output(qgk,0,nh,nk,h,i));
}
