// SPDX-License-Identifier: Apache-2.0
// BSHD and packed attention with independent QK / V widths. The general
// kernel parallelizes over queries, query heads and disjoint KV partitions.
// All score, reduction and gradient arithmetic is FP32.
#include "bf_storage.cuh"
#include <math_constants.h>

namespace {
using I64 = long long;

KD float real(H x) { return __half2float(x); }
KD float real(BF x) { return widen(x); }
KD float real(Byte x) {
    // E4M3FN: only magnitude 0x7f is NaN. The other values, including
    // subnormals and +/-448, are exactly representable in float and half.
    unsigned m=x&127;
    float a=m<8 ? m*(1.f/512.f) :
            m==127 ? CUDART_NAN_F : __uint_as_float((m+120*8)<<20);
    return x&128 ? -a : a;
}

template<class T> KD T cast(float x);
template<> KD H cast<H>(float x) { return __float2half_rn(x); }
template<> KD BF cast<BF>(float x) { return narrow(x); }
template<> KD float cast<float>(float x) { return x; }

struct Mask {
    int left,right,chunk;
    float cap;
    KD void range(int i,int m,int n,int& lo,int& hi) const {
        I64 pos=I64(i)+n-m;
        I64 a=left<0 ? 0 : pos-left;
        I64 z=right<0 ? n : pos+right+1;
        if(chunk) {
            if(pos<0) { lo=hi=0;return; }
            I64 start=pos-pos%chunk;
            a=max(a,start);
            z=min(z,start+chunk);
        }
        lo=int(max(0LL,min(I64(n),a)));
        hi=int(max(0LL,min(I64(n),z)));
    }
    KD float score(float x) const { return cap>0.f ? cap*tanhf(x/cap) : x; }
};

struct Cache {
    const int *table,*starts,*lengths,*leftpad;
    int width,size,blocks;
    int kb,kt,kh,vb,vt,vh;
};

// One warp per row. Packed GQA schedules neighboring queries for the same
// K/V head together. A capped, strided grid can leave room for other work.
template<class T,int D,int V>
KD void rows(const T* q,const T* k,const T* v,const T* qv,
             const float* qs,const float* ks,const float* vs,
             float* out,float* lse, int b,int m,int n,int h,int g,int d,int dv,
             int total,int splits,int pack,float scale,Mask mask,Cache pages) {
    int lane=threadIdx.x%32;
    Size work=Size(b)*m*h*splits;
    for(Size job=Size(blockIdx.x)*4+threadIdx.x/32;job<work;job+=Size(gridDim.x)*4) {
        Size ij=job/(Size(m)*h);
        int batch=int(ij%b),split=int(ij/b);
        int head=pack ? int(job%h) : int(job/m%h);
        int i=pack ? int(job/h%m) : int(job%m);
        int group=head/(h/g);
        int pad=pages.leftpad ? pages.leftpad[batch] : 0;
        int first=pages.starts ? pages.starts[batch] : batch*m;
        int nq=pages.starts ? pages.starts[batch+1]-first : m;
        int nk=pages.lengths ? pages.lengths[batch]-pad : n;
        if(i>=nq || first<0 || I64(first)+nq>total || nk<0 || pad<0 ||
           (pages.table && I64(pad)+nk>I64(pages.width)*pages.size)) continue;
        Size row=Size(first+i)*h+head;
        Size target=Size(split)*total*h+row;
        int lo,hi;
        mask.range(i,nq,nk,lo,hi);
        int extent=max(0,hi-lo);
        hi=lo+int(I64(extent)*(split+1)/splits);
        lo+=int(I64(extent)*split/splits);
        Size index=Size(batch)*g+group;
        float multiplier=scale*(qs ? qs[index] : 1.f)*(ks ? ks[index] : 1.f);
        float value_factor=vs ? vs[index] : 1.f;
        float query[D],extra[V],sum[V]={};
        #pragma unroll
        for(int x=0;x<D;x++) {
            int j=lane+x*32;
            query[x]=j<d ? real(q[row*d+j]) : 0.f;
        }
        #pragma unroll
        for(int x=0;x<V;x++) {
            int j=lane+x*32;
            extra[x]=qv && j<dv ? real(qv[row*dv+j]) : 0.f;
        }
        float peak=-CUDART_INF_F,den=0.f;
        for(int t=lo;t<hi;t++) {
            Size ki,vi;
            if(pages.table) {
                int slot=t+pad;
                int p=pages.table[Size(batch)*pages.width+slot/pages.size];
                if(unsigned(p)>=unsigned(pages.blocks)) continue;
                int token=slot%pages.size;
                ki=Size(p)*pages.kb+Size(token)*pages.kt+Size(group)*pages.kh;
                vi=Size(p)*pages.vb+Size(token)*pages.vt+Size(group)*pages.vh;
            } else {
                Size key=(Size(batch)*n+t)*g+group;
                ki=key*d;
                vi=key*dv;
            }
            float dot=0.f,values[V];
            #pragma unroll
            for(int x=0;x<D;x++) {
                int j=lane+x*32;
                if(j<d)dot=fmaf(query[x],real(k[ki+j]),dot);
            }
            #pragma unroll
            for(int x=0;x<V;x++) {
                int j=lane+x*32;
                values[x]=j<dv ? real(v[vi+j]) : 0.f;
                if(qv)dot=fmaf(extra[x],values[x],dot);
            }
            float score=mask.score(warp_add(dot)*multiplier);
            float next=fmaxf(peak,score);
            float old=__expf(peak-next),weight=__expf(score-next);
            #pragma unroll
            for(int x=0;x<V;x++)sum[x]=fmaf(values[x],weight,old*sum[x]);
            den=fmaf(den,old,weight);
            peak=next;
        }
        if(lse && !lane)lse[target]=den>0.f ? peak+logf(den) : -CUDART_INF_F;
        float norm=den>0.f ? value_factor/den : 0.f;
        #pragma unroll
        for(int x=0;x<V;x++) {
            int j=lane+x*32;
            if(j<dv)out[target*dv+j]=sum[x]*norm;
        }
    }
}

// Combine normalized partials. A -inf LSE is an empty shard. Never read
// its output, since a scheduler may have left its payload uninitialized.
template<class T>
KD void merge(const float* partial,const float* stats,T* out,float* lse,
              int splits,int m,int h,int dv,float* scratch) {
    const int lane=threadIdx.x%32,warp=threadIdx.x/32,tid=threadIdx.x;
    Size total=gridDim.x,row=blockIdx.x;
    float peak=-CUDART_INF_F;
    if(!warp) {
        #pragma unroll
        for(int i=0;i<8;i++) {
            int s=lane+32*i;
            if(s<splits)peak=fmaxf(peak,stats[Size(s)*total+row]);
        }
        peak=warp_max(peak);
        float den=0.f;
        #pragma unroll
        for(int i=0;i<8;i++) {
            int s=lane+32*i;
            if(s<splits) {
                float a=stats[Size(s)*total+row];
                float w=a==-CUDART_INF_F ? 0.f : a==peak ? 1.f : __expf(a-peak);
                scratch[s]=w;
                den+=w;
            }
        }
        den=warp_add(den);
        if(!lane) {
            scratch[256]=den>0.f ? 1.f/den : 0.f;
            if(lse)lse[((row/h/m)*h+row%h)*m+row/h%m]=den>0.f ? peak+logf(den) : -CUDART_INF_F;
        }
    }
    __syncthreads();
    for(int j=tid;j<dv;j+=blockDim.x) {
        float sum=0.f;
        for(int s=0;s<splits;s++) {
            float a=scratch[s];
            if(a!=0.f)sum=fmaf(a,partial[(Size(s)*total+row)*dv+j],sum);
        }
        out[row*dv+j]=cast<T>(sum*scratch[256]);
    }
}

// One writer per gradient row, even for GQA. Recompute probabilities from
// saved LSE. V contributes both to the output and to QV dot V.
template<class T,bool Query>
KD void backward(const T* q,const T* k,const T* v,const T* qv,const T* y,
                 const float* lse,const T* dy,T* dx,T* dz,
                 int m,int n,int h,int g,int d,int dv,float scale,Mask mask) {
    int lane=threadIdx.x%32;
    int i=blockIdx.x*4+threadIdx.x/32;
    if(i>=(Query ? m : n))return;
    int head=blockIdx.y,batch=blockIdx.z;
    int group=Query ? head/(h/g) : head;
    int first=Query ? head : group*(h/g);
    int last=Query ? head+1 : first+h/g;
    float x[8]={},z[16]={};
    for(int a=first;a<last;a++) {
        int lo=0,hi=m;
        if constexpr(Query)mask.range(i,m,n,lo,hi);
        for(int t=lo;t<hi;t++) {
            int u=Query ? i : t,w=Query ? t : i;
            if constexpr(!Query) {
                int begin,end;
                mask.range(u,m,n,begin,end);
                if(w<begin || w>=end)continue;
            }
            Size qi=(Size(batch)*m+u)*h+a,ki=(Size(batch)*n+w)*g+group;
            float dot=0.f,dp=0.f;
            #pragma unroll
            for(int r=0;r<8;r++) {
                int j=lane+32*r;
                if(j<d)dot=fmaf(real(q[qi*d+j]),real(k[ki*d+j]),dot);
            }
            #pragma unroll
            for(int r=0;r<16;r++) {
                int j=lane+32*r;
                if(j<dv) {
                    float val=real(v[ki*dv+j]);
                    if(qv)dot=fmaf(real(qv[qi*dv+j]),val,dot);
                    dp=fmaf(real(dy[qi*dv+j]),val-real(y[qi*dv+j]),dp);
                }
            }
            float score=warp_add(dot)*scale,slope=scale;
            if(mask.cap>0.f) {
                float s=tanhf(score/mask.cap);
                score=s*mask.cap;
                slope*=fmaf(-s,s,1.f);
            }
            float prob=__expf(score-lse[(Size(batch)*h+a)*m+u]);
            float ds=prob*warp_add(dp)*slope;
            #pragma unroll
            for(int r=0;r<8;r++) {
                int j=lane+32*r;
                if(j<d)x[r]=fmaf(ds,Query ? real(k[ki*d+j]) : real(q[qi*d+j]),x[r]);
            }
            #pragma unroll
            for(int r=0;r<16;r++) {
                int j=lane+32*r;
                if(j<dv) {
                    if constexpr(Query) {
                        if(qv)z[r]=fmaf(ds,real(v[ki*dv+j]),z[r]);
                    } else {
                        z[r]=fmaf(prob,real(dy[qi*dv+j]),z[r]);
                        if(qv)z[r]=fmaf(ds,real(qv[qi*dv+j]),z[r]);
                    }
                }
            }
        }
    }
    Size row=(Size(batch)*(Query ? m : n)+i)*(Query ? h : g)+head;
    #pragma unroll
    for(int r=0;r<8;r++) {
        int j=lane+32*r;
        if(j<d)dx[row*d+j]=cast<T>(x[r]);
    }
    #pragma unroll
    for(int r=0;r<16;r++) {
        int j=lane+32*r;
        if(dz && j<dv)dz[row*dv+j]=cast<T>(z[r]);
    }
}
}

#define MASK_ARGS int left,int right,int chunk,float cap
#define MASK Mask{left,right,chunk,cap}

#define FA3_ROWS(NAME,T,D,V) \
ENTRY void fa3_rows_##NAME(const T* q,const T* k,const T* v,const T* qv, \
                           const float* qs,const float* ks,const float* vs, \
                           float* out,float* lse,int b,int m,int n,int h,int g,int d,int dv, \
                           int total,int splits,int pack,float scale,MASK_ARGS, \
                           const int* table,const int* starts,const int* lengths,const int* pad, \
                           int width,int size,int blocks,int kb,int kt,int kh,int vb,int vt,int vh) { \
    rows<T,D,V>(q,k,v,qv,qs,ks,vs,out,lse,b,m,n,h,g,d,dv,total,splits,pack,scale,MASK, \
                Cache{table,starts,lengths,pad,width,size,blocks,kb,kt,kh,vb,vt,vh}); \
}

#define FA3_MERGE(NAME,T) \
ENTRY void fa3_combine_##NAME(const float* partial,const float* stats,T* out,float* lse, \
                              int splits,int m,int h,int dv) { \
    __shared__ float scratch[257]; \
    merge(partial,stats,out,lse,splits,m,h,dv,scratch); \
}

#define FA3_GRAD(NAME,T,Q) \
ENTRY void fa3_grad_##NAME(const T* q,const T* k,const T* v,const T* qv,const T* y, \
                           const float* lse,const T* dy,T* dx,T* dz, \
                           int m,int n,int h,int g,int d,int dv,float scale,MASK_ARGS) { \
    backward<T,Q>(q,k,v,qv,y,lse,dy,dx,dz,m,n,h,g,d,dv,scale,MASK); \
}

FA3_ROWS(f16,H,4,4)
FA3_ROWS(b16,BF,4,4)
FA3_ROWS(e4m3,Byte,4,4)
FA3_ROWS(f16_wide,H,8,16)
FA3_ROWS(b16_wide,BF,8,16)
FA3_ROWS(e4m3_wide,Byte,8,16)
FA3_MERGE(f32,float)
FA3_MERGE(f16,H)
FA3_MERGE(b16,BF)
FA3_GRAD(query_f16,H,true)
FA3_GRAD(query_b16,BF,true)
FA3_GRAD(kv_f16,H,false)
FA3_GRAD(kv_b16,BF,false)
