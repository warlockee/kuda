// SPDX-License-Identifier: Apache-2.0
// A single workgroup handles one short-context, causal vLLM row.
// K/V scatter stays on the same stream before this kernel. This avoids
// races between groups reading the new tail, including mixed batches.
#include "bf_storage.cuh"

namespace {
template<class T> KD float load_value(T x) {
    if constexpr(sizeof(T)==sizeof(BF) && __is_same(T,BF)) return widen(x);
    else return __half2float(x);
}
template<class T> KD T output_value(float v) {
    if constexpr(__is_same(T,BF)) return narrow(v);
    else return __float2half_rn(v);
}

template<int D, class T>
KD void short_rows(const T* q, const T* keys, const T* values, T* out,
                   const int* pages, const int* starts, const int* lengths,
                   int batch, int rows, int heads, int groups, int bound,
                   int width, int size, int blocks, int bs, int ts, int hs, float scale) {
    constexpr int Team=8, C=D/Team, Stripes=32;
    const int row=blockIdx.x/heads, head=blockIdx.x%heads, group=head/(heads/groups);
    const int tid=threadIdx.x, stripe=tid/Team, lane=tid&(Team-1);
    const Size base=Size(blockIdx.x)*D;
    int request=-1;
    // Short unrolled search also handles empty requests and graph padding.
    for (int b=0; b<batch; ++b)
        if (starts[b]>=0 && starts[b]<=row && starts[b+1]>row && starts[b+1]<=rows)
            request=b;
    const int n=request<0 ? 0 : lengths[request];
    const int count=request<0 ? 0 : starts[request+1]-starts[request];
    if (!count || count>bound || n<count || n>width*size) {
        if (tid<D) out[base+tid]=output_value<T>(0.f);
        return;
    }
    const int end=n-(starts[request+1]-row-1);
    float query[C], acc[C]={};
    #pragma unroll
    for (int x=0; x<C; ++x) query[x]=load_value(q[base+lane*C+x]);
    float peak=-__builtin_inff(), denom=0.f;
    bool bad=false;
    for (int t=stripe; t<end; t+=Stripes) {
        const int page=t/size;
        const int block=pages[Size(request)*width+page];
        if (unsigned(block)>=unsigned(blocks)) { bad=true; break; }
        const Size index=Size(block)*bs+Size(t-page*size)*ts+Size(group)*hs+lane*C;
        float val[C], dot=0.f;
        #pragma unroll
        for (int x=0; x<C; ++x) {
            val[x]=load_value(values[index+x]);
            dot=fmaf(query[x],load_value(keys[index+x]),dot);
        }
        #pragma unroll
        for (int step=Team/2; step; step>>=1)
            dot+=__shfl_xor(dot,step,Team);
        const float score=dot*scale;
        const float next=fmaxf(peak,score);
        const float prev=__expf(peak-next), weight=__expf(score-next);
        #pragma unroll
        for (int x=0; x<C; ++x) acc[x]=fmaf(val[x],weight,prev*acc[x]);
        denom=fmaf(denom,prev,weight);
        peak=next;
    }
    __shared__ float partial[Stripes][D+3], alpha[Stripes];
    #pragma unroll
    for (int x=0; x<C; ++x) partial[stripe][lane*C+x]=acc[x];
    if (!lane) {
        partial[stripe][D]=peak;
        partial[stripe][D+1]=bad ? -1.f : denom;
    }
    __syncthreads();
    if (tid<Stripes) {
        float m=partial[tid][D], d=partial[tid][D+1];
        const float pivot=warp_max(m);
        const float factor=d>0.f ? __expf(m-pivot) : 0.f;
        const float sum=warp_add(factor*d);
        const bool invalid=__any(d<0.f);
        alpha[tid]=invalid || !(sum>0.f) ? 0.f : factor/sum;
    }
    __syncthreads();
    if (tid<D) {
        float result[4]={};
        #pragma unroll
        for (int i=0; i<Stripes; ++i)
            result[i&3]=fmaf(alpha[i],partial[i][tid],result[i&3]);
        out[base+tid]=output_value<T>((result[0]+result[1])+(result[2]+result[3]));
    }
}
}

#define SHORT(TAG,T,D) \
ENTRY void fa3_short_##TAG##_##D(const T* q,const T* k,const T* v,T* y, \
        const int* pages,const int* starts,const int* lengths,int b,int rows,int h,int g,int m, \
        int width,int size,int blocks,int bs,int ts,int hs,float scale) { \
    short_rows<D>(q,k,v,y,pages,starts,lengths,b,rows,h,g,m,width,size,blocks,bs,ts,hs,scale); \
}
SHORT(b16,BF,64)
SHORT(b16,BF,128)
SHORT(f16,H,64)
SHORT(f16,H,128)
