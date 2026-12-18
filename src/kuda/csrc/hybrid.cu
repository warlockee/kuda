// SPDX-License-Identifier: Apache-2.0
// Single-sequence hybrid decoder for Qwen3.5 GGUF. Values are in GGML's
// tiled V head order. A new prompt discards both kinds of recurrent state.
#include "base.cuh"

// One 128-thread block per Q/K/V head and token. Each channel has its
// own four-tap causal filter. During decode a single block owns its history.
ENTRY void hybrid_conv(const H *x, const float *w, H *history, float *out,
                       int tokens, int nk, int nv, int reset) {
    const int group=blockIdx.x, t=blockIdx.y, i=threadIdx.x;
    const int c=128*group+i, channels=(2*nk+nv)*128;
    const int row=t*channels+c;
    float u=0.f;
    #pragma unroll
    for (int j=0;j<4;++j) {
        const int time=t+j-3;
        const float v=time>=0 ? __half2float(x[time*channels+c]) :
                         (reset ? 0.f : __half2float(history[j*channels+c]));
        u=fmaf(v,w[c*4+j],u);
    }
    if (t==tokens-1) {
        #pragma unroll
        for (int j=0;j<3;++j) {
            const int time=t+j-2;
            history[j*channels+c]=time>=0 ? x[time*channels+c] :
                (reset ? __float2half(0.f) : history[(j+1)*channels+c]);
        }
    }
    float val=silu_f32(u);
    if (group<2*nk) {
        __shared__ float sm[4];
        val*=rsqrtf(block_add(val*val,sm)+1.e-6f);
    }
    out[row]=val;
}

// A warp owns one column of the FP32 state matrix: four keys per lane.
// Reuse that column in registers across the prefill. On decode there is
// only one token. The recurrent state never aliases the output.
ENTRY void hybrid_delta(const float *qkv,const H *ba,const float *dt,const float *a,
                        float *state,float *out,int tokens,int nk,int nv,int reset) {
    const int col=(blockIdx.x*blockDim.x+threadIdx.x)>>5;
    const int h=col/128, lane=threadIdx.x&31, kh=h%nk;
    if (h>=nv) return;
    const int idx=col*32+lane;
    float4 s=reset ? make_float4(0.f,0.f,0.f,0.f) : reinterpret_cast<float4*>(state)[idx];
    for(int t=0;t<tokens;++t) {
        const float *raw=qkv+t*(2*nk+nv)*128;
        const float4 q=reinterpret_cast<const float4*>(raw)[kh*32+lane];
        const float4 k=reinterpret_cast<const float4*>(raw+nk*128)[kh*32+lane];
        const float v=raw[2*nk*128+col];
        const float beta=1.f/(1.f+__expf(-__half2float(ba[2*t*nv+h])));
        const float gate=__half2float(ba[(2*t+1)*nv+h])+dt[h];
        const float decay=__expf(a[h]*(fmaxf(gate,0.f)+log1pf(__expf(-fabsf(gate)))));
        s.x*=decay; s.y*=decay; s.z*=decay; s.w*=decay;
        const float estimate=warp_add((s.x*k.x+s.y*k.y)+(s.z*k.z+s.w*k.w));
        const float delta=beta*(v-estimate);
        s.x=fmaf(k.x,delta,s.x); s.y=fmaf(k.y,delta,s.y);
        s.z=fmaf(k.z,delta,s.z); s.w=fmaf(k.w,delta,s.w);
        float value=warp_add((s.x*q.x+s.y*q.y)+(s.z*q.z+s.w*q.w));
        if(!lane) out[t*nv*128+col]=value*0.08838834764831845f;
    }
    reinterpret_cast<float4*>(state)[idx]=s;
}

ENTRY void hybrid_norm(const float *in,const float *weight,const H *gate,H *out,float eps) {
    __shared__ float sm[4];
    int i=blockIdx.x*128+threadIdx.x;
    float u=in[i];
    float inv=rsqrtf(block_add(u*u,sm)/128.f+eps);
    out[i]=__float2half_rn(u*inv*weight[threadIdx.x]*silu_f32(__half2float(gate[i])));
}

// Split the interleaved Q and output gate, normalize each Q/K head and
// rotate only the first 64 of its 256 channels. One block owns a whole head.
// A null position means a fresh prompt with positions 0..T-1.
ENTRY void hybrid_rope(const H *qgk,const H *v,const float *qw,const float *kw,
                       const float *cs,const int *pos,H *q,H *kc,H *vc,
                       int nh,int nk,int capacity,float eps) {
    const int h=blockIdx.x, t=blockIdx.y, i=threadIdx.x;
    const int p=pos ? *pos : t;
    const int off=t*(2*nh+nk)*256;
    const H *src=qgk+off+(h<nh ? 2*h : nh+h)*256;
    __shared__ float sm[8], rot[64];
    float u=__half2float(src[i]);
    float inv=rsqrtf(block_add(u*u,sm)/256.f+eps);
    u=u*inv*(h<nh?qw:kw)[i];
    if (i<64) rot[i]=u;
    __syncthreads();
    if(i<64) {
        float x=rot[i^32];
        u=u*cs[p*64+(i&31)]+(i<32 ? -x : x)*cs[p*64+32+(i&31)];
    }
    if (h<nh) q[(t*nh+h)*256+i]=__float2half_rn(u);
    else {
        const int index=((h-nh)*capacity+p)*256+i;
        kc[index]=__float2half_rn(u);
        vc[index]=v[(t*nk+h-nh)*256+i];
    }
}

// Causal grouped-query attention. Split keys between the eight warps and
// combine their online softmax statistics. No allocation grows quadratically.
ENTRY void hybrid_attend(const H *q,const H *qgk,const H *kc,const H *vc,
                         const int *pos,H *out,int nh,int nk,int capacity) {
    const int h=blockIdx.x, t=blockIdx.y, i=threadIdx.x;
    const int lane=i&31, warp=i>>5, last=pos ? *pos : t;
    const int base=h/(nh/nk)*capacity*256;
    const int row=(t*nh+h)*256;
    float query[8], sum[8]={};
    #pragma unroll
    for(int j=0;j<8;++j) query[j]=__half2float(q[row+lane+32*j]);
    float top=-INFINITY, total=0.f;
    for(int p=warp;p<=last;p+=8) {
        int off=base+p*256+lane;
        float dot=0.f;
        #pragma unroll
        for(int j=0;j<8;++j) dot=fmaf(query[j],__half2float(kc[off+j*32]),dot);
        float score=warp_add(dot)*0.0625f;
        float maximum=fmaxf(top,score);
        float prev=__expf(top-maximum), prob=__expf(score-maximum);
        total=total*prev+prob;
        #pragma unroll
        for(int j=0;j<8;++j) sum[j]=fmaf(prob,__half2float(vc[off+j*32]),prev*sum[j]);
        top=maximum;
    }
    __shared__ float values[8][256], maxima[8], totals[8];
    #pragma unroll
    for(int j=0;j<8;++j) values[warp][lane+j*32]=sum[j];
    if(!lane){maxima[warp]=top;totals[warp]=total;}
    __syncthreads();
    float maximum=maxima[0];
    #pragma unroll
    for(int j=1;j<8;++j)maximum=fmaxf(maximum,maxima[j]);
    float accum=0.f, denom=0.f;
    #pragma unroll
    for(int j=0;j<8;++j){
        float scale=__expf(maxima[j]-maximum);
        accum=fmaf(values[j][i],scale,accum);
        denom=fmaf(totals[j],scale,denom);
    }
    float gate=__half2float(qgk[t*(2*nh+nk)*256+(2*h+1)*256+i]);
    out[row+i]=__float2half_rn((accum/denom)/(1.f+__expf(-gate)));
}
