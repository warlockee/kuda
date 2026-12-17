// SPDX-License-Identifier: Apache-2.0
#include "base.cuh"
#include <math_constants.h>

// Single-speaker WaveNet. The second half of the channels provides the gate.
// Adjacent lanes own adjacent samples. No zero conditioning buffer.
ENTRY void wave_gate(const float *input,float *output,int n,int stride) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    int j=i+(i/stride)*stride;
    float a=input[j],b=input[j+stride];
    output[i]=tanhf(a)*(1.f/(1.f+expf(-b)));
}

KD float positive_slope(float x) {
    return 0.001f+fmaxf(x,0.f)+log1pf(expf(-fabsf(x)));
}

// Inverse monotonic rational-quadratic spline, ten bins. Values outside
// the finite domain follow identity tails. No masked gather, dynamic
// indexing buffer, host synchronizations, or log-Jacobian in inference.
ENTRY void duration_inverse(const float *input,const float *parameters,
                            float *output,int n,int frames,float scale,float bound) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    float y=input[i];
    if(!(fabsf(y)<bound)){output[i]=y;return;}
    const float *p=parameters+(i/frames)*29*frames+i%frames;
    float width[10],height[10],mw=-CUDART_INF_F,mh=-CUDART_INF_F;
    #pragma unroll
    for(int j=0;j<10;j++){
        mw=fmaxf(mw,width[j]=p[frames*j]*scale);
        mh=fmaxf(mh,height[j]=p[frames*(j+10)]*scale);
    }
    float tw=0.f,th=0.f;
    #pragma unroll
    for(int j=0;j<10;j++){
        tw+=(width[j]=expf(width[j]-mw));
        th+=(height[j]=expf(height[j]-mh));
    }
    float x0=-bound,y0=-bound,x1=bound,y1=bound,cx=0.f,cy=0.f;
    int bin=0;
    #pragma unroll
    for(int j=0;j<10;j++){
        cx+=0.001f+0.99f*(width[j]/tw);
        cy+=0.001f+0.99f*(height[j]/th);
        float a=j==9 ? bound : (2.f*bound)*cx-bound;
        float b=j==9 ? bound : (2.f*bound)*cy-bound;
        if(y>=b) {x0=a;y0=b;bin=j+1;}
        else if(j==bin){x1=a;y1=b;}
    }
    float left=bin>0 ? positive_slope(p[(19+bin)*frames]) : 1.f;
    float right=bin<9 ? positive_slope(p[(20+bin)*frames]) : 1.f;
    float w=x1-x0,h=y1-y0,s=h/w,t=y-y0;
    float b=left*h-t*(left+right-2.f*s),a=h*s-b,c=-s*t;
    float disc=fmaxf(b*b-4.f*a*c,0.f);
    float root=(-2.f*c)/(b+sqrtf(disc));
    output[i]=x0+w*fminf(fmaxf(root,0.f),1.f);
}
