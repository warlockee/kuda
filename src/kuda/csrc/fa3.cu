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

// Native BSHD prefill. Each warp keeps 16 rows of Q in WMMA fragments.
// One CTA shares 32 pairs of K,V rows. All E4M3FN values are expanded
// in registers. The scales stay in FP32 and never enter a half fragment.
#include <mma.h>
namespace {
namespace wm = nvcuda::wmma;
using Acc = wm::fragment<wm::accumulator,16,16,16,float>;
using Left = wm::fragment<wm::matrix_a,16,16,16,H,wm::row_major>;
using Right = wm::fragment<wm::matrix_b,16,16,16,H,wm::col_major>;
using Prob = wm::fragment<wm::matrix_a,16,16,16,H,wm::col_major>;
using Val = wm::fragment<wm::matrix_b,16,16,16,H,wm::row_major>;

template<class T> struct Vector;
template<> struct Vector<H> {
    uint4 bits;
    KD void read(const H* p) {
        bits=p ? *reinterpret_cast<const uint4*>(p) : make_uint4(0,0,0,0);
    }
    KD void stage(H* p) const { *reinterpret_cast<uint4*>(p)=bits; }
};
template<> struct Vector<Byte> {
    uint2 bits;
    KD void read(const Byte* p) {
        bits=p ? *reinterpret_cast<const uint2*>(p) : make_uint2(0,0);
    }
    KD static unsigned pair(unsigned x) {
        // Two sign-magnitude E4M3 bytes become two binary16 words. All
        // subnormal significands have a zero low byte in binary16.
        unsigned lanes=__byte_perm(x,0,0x4140);
        unsigned mag=lanes&0x007f007f;
        unsigned normal=(mag+0x00400040)<<7;
        unsigned sub=__byte_perm(0x1e1c1800,0x23222120,(x&7)|((x>>4)&0x70));
        unsigned low=__vcmpltu2(mag,0x00080008);
        unsigned nan=__vcmpeq2(mag,0x007f007f);
        return ((lanes&0x00800080)<<8) | (low&__byte_perm(sub,0,0x1404)) |
               (~low&normal) | (nan&0x20002000);
    }
    KD void stage(H* p) const {
        *reinterpret_cast<uint4*>(p)=make_uint4(pair(bits.x),pair(bits.x>>16),
                                                pair(bits.y),pair(bits.y>>16));
    }
};

union __align__(32) Scratch {
    H query[16*16];
    float scores[32*16];
    struct { H weights[32*16]; float rescale[16*16]; } prob;
};

template<int D> struct __align__(32) KV {
    H k[32][D+8],v[32][D+8];
};

// Plain and Double are benchmark controls. Simple specializes Prefetch
// for full and causal attention without extra masks, caps or partitions.
enum Load { Plain, PrefetchKV, Double, Simple };

template<int D,Load Mode> struct __align__(32) Tiles {
    Scratch temp[4];
    KV<D> bank[Mode==Double ? 2 : 1];
};

template<int D,class T> struct Prefetch {
    static constexpr int Num=(D+31)/32;
    Vector<T> k[Num],v[Num];
    KD void read(const T* key,const T* value,Size step,int first,int end) {
        #pragma unroll
        for(int j=0;j<Num;j++) {
            int i=threadIdx.x+128*j,r=i/(D/8),c=i%(D/8)*8;
            int idx=first+r;
            Size offset=Size(idx)*step+c;
            k[j].read(r<32 && idx<end ? key+offset : nullptr);
            v[j].read(r<32 && idx<end ? value+offset : nullptr);
        }
    }
    KD void stage(KV<D>& tile) const {
        #pragma unroll
        for(int j=0;j<Num;j++) {
            int i=threadIdx.x+128*j,r=i/(D/8),c=i%(D/8)*8;
            if(r<32) {
                k[j].stage(&tile.k[r][c]);
                v[j].stage(&tile.v[r][c]);
            }
        }
    }
};

template<int D,Load Mode,class T,class Out>
KD void pipeline(const T* q,const T* k,const T* v,
                 const float* qs,const float* ks,const float* vs,
                 Out* out,float* partial,float* lse,int m,int n,int h,int g,int splits,
                 float scale,Mask mask,Tiles<D,Mode>& storage) {
    const int warp=threadIdx.x/32,lane=threadIdx.x%32,row=lane&15,halfwarp=lane>>4;
    const int pack=h/gridDim.y,job=blockIdx.x/pack;
    const int qtiles=(m+63)/64,split=Mode==Simple ? 0 : job/qtiles;
    const int start=(Mode==Simple ? job : job%qtiles)*64;
    const int head=blockIdx.y*pack+blockIdx.x%pack,batch=blockIdx.z,group=head/(h/g);
    const int qi=start+warp*16+row;
    const int dst=start+warp*16+lane/2;
    const int halfcol=(lane&1)*8;
    const Size index=Size(batch)*g+group;
    const Size qb=Size(batch)*m*h+head,kb=(Size(batch)*n*g+group)*D;
    const Size ob=(Size(split)*gridDim.z+batch)*m*h+head;
    const Size kstep=Size(g)*D;
    float factor=scale*(qs ? qs[index] : 1.f)*(ks ? ks[index] : 1.f);
    float post=vs ? vs[index] : 1.f;
    Scratch& s=storage.temp[warp];
    Left a[D/16];
    Acc acc[D/16];
    #pragma unroll
    for(int x=0;x<D/16;x++) {
        Vector<T> vec;
        vec.read(dst<m ? q+(qb+Size(dst)*h)*D+x*16+halfcol : nullptr);
        vec.stage(&s.query[lane*8]);
        __syncwarp();
        wm::load_matrix_sync(a[x],s.query,16);
        wm::fill_fragment(acc[x],0.f);
        __syncwarp();
    }

    int lo,hi,begin,end,unused;
    if constexpr(Mode==Simple) {
        lo=begin=0;
        hi=mask.right<0 ? n : qi+(n-m)+1;
        end=mask.right<0 ? n : min(n,start+64+(n-m));
    } else {
        mask.range(qi,m,n,lo,hi);
        mask.range(start,m,n,begin,unused);
        mask.range(min(m-1,start+63),m,n,unused,end);
        // Intersect each tile with the current global partition.
        begin=max(begin,int(I64(n)*split/splits));
        end=min(end,int(I64(n)*(split+1)/splits));
    }
    float peak=-CUDART_INF_F,den=0.f;
    int bank=0;
    Prefetch<D,T> next;
    if constexpr(Mode!=Plain) {
        if(begin<end) {
            next.read(k+kb,v+kb,kstep,begin,end);
            next.stage(storage.bank[0]);
            __syncthreads();
        }
    }
    for(int t=begin;t<end;t+=32) {
        KV<D>& tile=storage.bank[bank];
        if constexpr(Mode==Plain) {
            next.read(k+kb,v+kb,kstep,t,end);
            next.stage(tile);
            __syncthreads();
        } else {
            if(t+32<end)next.read(k+kb,v+kb,kstep,t+32,end);
        }
        Acc dots[2];
        wm::fill_fragment(dots[0],0.f);
        wm::fill_fragment(dots[1],0.f);
        #pragma unroll
        for(int x=0;x<D/16;x++) {
            #pragma unroll
            for(int j=0;j<2;j++) {
                Right b;
                wm::load_matrix_sync(b,&tile.k[j*16][x*16],D+8);
                wm::mma_sync(dots[j],a[x],b,dots[j]);
            }
        }
        wm::store_matrix_sync(s.scores,dots[0],16,wm::mem_col_major);
        wm::store_matrix_sync(s.scores+256,dots[1],16,wm::mem_col_major);
        __syncwarp();
        float p[16],local=-CUDART_INF_F;
        #pragma unroll
        for(int j=0;j<16;j++) {
            int z=j*2+halfwarp;
            int token=t+z;
            float dot=s.scores[z*16+row]*factor;
            if constexpr(Mode==Simple)p[j]=token<min(hi,end) ? dot : -CUDART_INF_F;
            else p[j]=token>=lo && token<min(hi,end) ? mask.score(dot) : -CUDART_INF_F;
            local=fmaxf(local,p[j]);
        }
        float high=fmaxf(peak,fmaxf(local,__shfl_xor_sync(0xffffffffu,local,16)));
        float pivot=high==-CUDART_INF_F ? 0.f : high;
        float alpha=__expf(peak-pivot),mass=0.f;
        #pragma unroll
        for(int j=0;j<16;j++) {
            p[j]=__expf(p[j]-pivot);
            mass+=p[j];
        }
        mass+=__shfl_xor_sync(0xffffffffu,mass,16);
        den=fmaf(den,alpha,mass);
        peak=high;
        __syncwarp();
        #pragma unroll
        for(int j=0;j<16;j++)s.prob.weights[(j*2+halfwarp)*16+row]=__float2half_rn(p[j]);
        #pragma unroll
        for(int j=0;j<8;j++)s.prob.rescale[(j*2+halfwarp)*16+row]=alpha;
        __syncwarp();
        if constexpr(Mode==Double) {
            if(t+32<end)next.stage(storage.bank[bank^1]);
        }
        Acc mult;
        wm::load_matrix_sync(mult,s.prob.rescale,16,wm::mem_col_major);
        #pragma unroll
        for(int x=0;x<D/16;x++) {
            #pragma unroll
            for(int j=0;j<Acc::num_elements;j++)acc[x].x[j]*=mult.x[j];
        }
        #pragma unroll
        for(int part=0;part<2;part++) {
            Prob pfrag;
            wm::load_matrix_sync(pfrag,s.prob.weights+part*256,16);
            #pragma unroll
            for(int x=0;x<D/16;x++) {
                Val value;
                wm::load_matrix_sync(value,&tile.v[part*16][x*16],D+8);
                wm::mma_sync(acc[x],pfrag,value,acc[x]);
            }
        }
        __syncthreads();
        if constexpr(Mode==PrefetchKV || Mode==Simple) {
            if(t+32<end) {
                next.stage(tile);
                __syncthreads();
            }
        }
        if constexpr(Mode==Double)bank^=1;
    }
    if(lse && qi<m && !halfwarp)lse[ob+Size(qi)*h]=den>0.f ? peak+logf(den) : -CUDART_INF_F;
    float norm=__shfl_sync(0xffffffffu,den>0.f ? post/den : 0.f,lane/2);
    #pragma unroll
    for(int x=0;x<D/16;x++) {
        wm::store_matrix_sync(s.scores,acc[x],16,wm::mem_row_major);
        __syncwarp();
        if(dst<m) {
            Size offset=(ob+Size(dst)*h)*D+x*16+halfcol;
            if(Mode!=Simple && partial) {
                #pragma unroll
                for(int j=0;j<8;j++)partial[offset+j]=s.scores[lane*8+j]*norm;
            } else {
                alignas(16) Out values[8];
                #pragma unroll
                for(int j=0;j<8;j++)values[j]=cast<Out>(s.scores[lane*8+j]*norm);
                *reinterpret_cast<uint4*>(out+offset)=*reinterpret_cast<uint4*>(values);
            }
        }
        __syncwarp();
    }
}
}

#define FA3_TILE(NAME,T,OUT,D,MODE) \
ENTRY void fa3_##NAME##_##D(const T* q,const T* k,const T* v, \
                         const float* qs,const float* ks,const float* vs, \
                         OUT* out,float* partial,float* lse,int m,int n,int h,int g,int splits, \
                         float scale,MASK_ARGS) { \
    __shared__ Tiles<D,MODE> storage; \
    pipeline(q,k,v,qs,ks,vs,out,partial,lse,m,n,h,g,splits,scale,MASK,storage); \
}

#define ALL_TILES(D) \
FA3_TILE(prefetch_f16,H,H,D,PrefetchKV) \
FA3_TILE(prefetch_e4m3,Byte,BF,D,PrefetchKV)
ALL_TILES(32)
ALL_TILES(64)
ALL_TILES(80)
ALL_TILES(96)
ALL_TILES(128)
FA3_TILE(plain_e4m3,Byte,BF,64,Plain)
FA3_TILE(plain_e4m3,Byte,BF,128,Plain)
FA3_TILE(plain_f16,H,H,64,Plain)
FA3_TILE(plain_f16,H,H,128,Plain)
FA3_TILE(fast_f16,H,H,64,Simple)
FA3_TILE(fast_f16,H,H,128,Simple)
FA3_TILE(fast_e4m3,Byte,BF,64,Simple)
FA3_TILE(fast_e4m3,Byte,BF,128,Simple)
FA3_TILE(double_e4m3,Byte,BF,64,Double)
FA3_TILE(double_e4m3,Byte,BF,128,Double)
FA3_TILE(double_f16,H,H,64,Double)
FA3_TILE(double_f16,H,H,128,Double)

// For D=64 with a wide value head, split the reduction across four warps.
// Each warp owns 16 Q/K channels and a quarter of QV/V. The score tiles
// are summed once, then all warps reuse the same 16x32 probabilities.
namespace {
template<int V> struct __align__(32) WideTile {
    H k[32][72], v[32][V+8];
    union {
        H query[4][16*16];
        float dots[4][16][40];
        struct { H p[16][40]; float alpha[16][24]; } prob;
    };
    float norm[16];
};

template<int V> KD void wide_qv(
        const H* q,const H* k,const H* v,const H* qv,H* out,float* partial,float* lse,
        int m,int n,int h,int g,int splits,float scale,Mask mask,WideTile<V>& s) {
    constexpr int C=V/4;
    int tid=threadIdx.x,lane=tid%32,warp=tid/32;
    int pack=h/gridDim.y,job=blockIdx.x/pack;
    int tiles=(m+15)/16,split=job/tiles,base=job%tiles*16;
    int head=blockIdx.y*pack+blockIdx.x%pack,batch=blockIdx.z,group=head/(h/g);
    int row=tid/8,col=tid%8,token=base+row;
    const Size qb=Size(batch)*m*h+head,kb=Size(batch)*n*g+group;
    const Size ob=(Size(split)*gridDim.z+batch)*m*h+head;
    int dst=base+lane/2,offset=(lane%2)*8;
    Size src=qb+Size(dst)*h;
    Left a,x[C/16];
    Acc acc[C/16];
    Vector<H> vector;
    vector.read(dst<m ? q+src*64+warp*16+offset : nullptr);
    vector.stage(s.query[warp]+lane*8);
    __syncwarp();
    wm::load_matrix_sync(a,s.query[warp],16);
    __syncwarp();
    #pragma unroll
    for(int j=0;j<C/16;j++) {
        if(qv) {
            vector.read(dst<m ? qv+src*V+warp*C+j*16+offset : nullptr);
            vector.stage(s.query[warp]+lane*8);
            __syncwarp();
            wm::load_matrix_sync(x[j],s.query[warp],16);
            __syncwarp();
        }
        wm::fill_fragment(acc[j],0.f);
    }
    int lo,hi,begin,end,unused;
    mask.range(token,m,n,lo,hi);
    mask.range(base,m,n,begin,unused);
    mask.range(min(m-1,base+15),m,n,unused,end);
    begin=max(begin,int(I64(n)*split/splits));
    end=min(end,int(I64(n)*(split+1)/splits));
    float peak=-CUDART_INF_F,den=0.f;
    for(int t=begin;t<end;t+=32) {
        #pragma unroll
        for(int j=0;j<2;j++) {
            int i=tid+j*128,r=i/8,c=(i%8)*8;
            vector.read(t+r<end ? k+(kb+Size(t+r)*g)*64+c : nullptr);
            vector.stage(&s.k[r][c]);
        }
        #pragma unroll
        for(int j=0;j<V/32;j++) {
            int i=tid+j*128,r=i/(V/8),c=(i%(V/8))*8;
            vector.read(t+r<end ? v+(kb+Size(t+r)*g)*V+c : nullptr);
            vector.stage(&s.v[r][c]);
        }
        __syncthreads();
        #pragma unroll
        for(int l=0;l<2;l++) {
            Acc dot;
            Right b;
            wm::fill_fragment(dot,0.f);
            wm::load_matrix_sync(b,&s.k[l*16][warp*16],72);
            wm::mma_sync(dot,a,b,dot);
            if(qv) {
                #pragma unroll
                for(int j=0;j<C/16;j++) {
                    wm::load_matrix_sync(b,&s.v[l*16][warp*C+j*16],V+8);
                    wm::mma_sync(dot,x[j],b,dot);
                }
            }
            wm::store_matrix_sync(&s.dots[warp][0][l*16],dot,40,wm::mem_row_major);
        }
        __syncthreads();
        float scores[4],high=peak;
        #pragma unroll
        for(int j=0;j<4;j++) {
            int c=j*8+col;
            float z=(s.dots[0][row][c]+s.dots[1][row][c])+
                    (s.dots[2][row][c]+s.dots[3][row][c]);
            z=t+c>=lo && t+c<min(hi,end) ? mask.score(z*scale) : -CUDART_INF_F;
            scores[j]=z;
            high=fmaxf(high,z);
        }
        #pragma unroll
        for(int i=4;i;i>>=1)high=fmaxf(high,__shfl_xor_sync(0xffffffffu,high,i,8));
        float pivot=high==-CUDART_INF_F ? 0.f : high;
        float alpha=__expf(peak-pivot),mass=0.f;
        #pragma unroll
        for(int j=0;j<4;j++) {
            scores[j]=__expf(scores[j]-pivot);
            mass+=scores[j];
        }
        #pragma unroll
        for(int i=4;i;i>>=1)mass+=__shfl_xor_sync(0xffffffffu,mass,i,8);
        den=fmaf(den,alpha,mass);
        peak=high;
        __syncthreads();
        #pragma unroll
        for(int j=0;j<4;j++)s.prob.p[row][j*8+col]=__float2half_rn(scores[j]);
        s.prob.alpha[row][col]=s.prob.alpha[row][col+8]=alpha;
        __syncthreads();
        Acc mult;
        wm::load_matrix_sync(mult,&s.prob.alpha[0][0],24,wm::mem_row_major);
        #pragma unroll
        for(int j=0;j<C/16;j++) {
            #pragma unroll
            for(int i=0;i<Acc::num_elements;i++)acc[j].x[i]*=mult.x[i];
        }
        #pragma unroll
        for(int l=0;l<2;l++) {
            Left p;
            wm::load_matrix_sync(p,&s.prob.p[0][16*l],40);
            #pragma unroll
            for(int j=0;j<C/16;j++) {
                Val val;
                wm::load_matrix_sync(val,&s.v[l*16][warp*C+j*16],V+8);
                wm::mma_sync(acc[j],p,val,acc[j]);
            }
        }
        __syncthreads();
    }
    if(!col) {
        s.norm[row]=den>0.f ? 1.f/den : 0.f;
        if(lse && token<m)lse[ob+Size(token)*h]=den>0.f ? peak+logf(den) : -CUDART_INF_F;
    }
    __syncthreads();
    float inv=s.norm[lane/2];
    #pragma unroll
    for(int j=0;j<C/16;j++) {
        wm::store_matrix_sync(&s.dots[warp][0][0],acc[j],40,wm::mem_row_major);
        __syncwarp();
        if(dst<m) {
            Size at=(ob+Size(dst)*h)*V+warp*C+j*16+offset;
            alignas(16) H bits[8];
            #pragma unroll
            for(int i=0;i<8;i++) {
                float z=s.dots[warp][lane/2][offset+i]*inv;
                if(partial)partial[at+i]=z;
                else bits[i]=__float2half_rn(z);
            }
            if(!partial)*reinterpret_cast<uint4*>(out+at)=*reinterpret_cast<uint4*>(bits);
        }
        __syncwarp();
    }
}
}

#define FA3_QV(V) \
ENTRY void fa3_qv_##V(const H* q,const H* k,const H* v,const H* qv, \
                       H* out,float* partial,float* lse, \
                       int m,int n,int h,int g,int splits,float scale,MASK_ARGS) { \
    __shared__ WideTile<V> tile; \
    wide_qv(q,k,v,qv,out,partial,lse,m,n,h,g,splits,scale,MASK,tile); \
}
FA3_QV(256)
FA3_QV(512)

// Short cached queries. A CTA handles one partition for R neighboring
// query heads of the same KV group. Each warp reads every eighth token,
// converts K/V once for all R queries and keeps unnormalized FP32 sums.
// Merge the eight stripes locally before reducing across partitions.
namespace {
template<int C,class T>
KD void unpack_cache(const T* ptr,float (&values)[C]) {
    if constexpr(sizeof(T)>1) {
        #pragma unroll
        for(int j=0;j<C;j++)values[j]=real(ptr[j]);
    } else {
        // Two or four aligned E4M3FN bytes per lane.
        unsigned bits=C==2 ? *reinterpret_cast<const unsigned short*>(ptr)
                           : *reinterpret_cast<const unsigned*>(ptr);
        #pragma unroll
        for(int j=0;j<C;j+=2) {
            unsigned pair=Vector<Byte>::pair(bits>>(8*j));
            values[j]=__half2float(__ushort_as_half(pair));
            values[j+1]=__half2float(__ushort_as_half(pair>>16));
        }
    }
}

template<int D,int R,int W,class T>
KD void cache_step(const T* q,const T* k,const T* v,
             const float* qs,const float* ks,const float* vs,
             float* out,float* lse,int b,int m,int h,int g,int total,int splits,
             float scale,Mask mask,Cache pages,float (&state)[W][R][D+4]) {
    constexpr int C=D/32;
    const int lane=threadIdx.x%32,warp=threadIdx.x/32;
    const int head=(blockIdx.x%(h/R))*R,group=head/(h/g);
    const int job=blockIdx.x/(h/R),i=job%m,batch=job/m%b,split=job/m/b;
    const int pad=pages.leftpad ? pages.leftpad[batch] : 0;
    // A dense read without indirection needs no identity table, offsets
    // or per-request lengths when every row has the same active prefix.
    const int first=pages.starts ? pages.starts[batch] : batch*m;
    const int nq=pages.starts ? pages.starts[batch+1]-first : m;
    const int nk=(pages.lengths ? pages.lengths[batch] : pages.size)-pad;
    if(i>=nq || first<0 || I64(first)+nq>total || nk<0 || pad<0 ||
       I64(pad)+nk>I64(pages.width)*pages.size)return;
    const Size row=Size(first+i)*h+head;
    const Size target=Size(split)*total*h+row;
    int lo,hi;
    mask.range(i,nq,nk,lo,hi);
    int extent=max(0,hi-lo);
    hi=lo+int(I64(extent)*(split+1)/splits);
    lo+=int(I64(extent)*split/splits);
    Size index=Size(batch)*g+group;
    float multiplier=scale,value_factor=1.f;
    if constexpr(sizeof(T)==1) {
        multiplier*=(qs ? qs[index] : 1.f);
        multiplier*=(ks ? ks[index] : 1.f);
        value_factor=vs ? vs[index] : 1.f;
    }
    float query[R][C],sum[R][C]={},peak[R],den[R]={};
    #pragma unroll
    for(int r=0;r<R;r++) {
        unpack_cache(q+(row+r)*D+lane*C,query[r]);
        peak[r]=-CUDART_INF_F;
    }
    // NVCC overlaps the loads of adjacent stripes with this hint. Clang
    // chooses its own loop form for the page bounds check.
#if defined(__NVCC__)
    #pragma unroll 2
#endif
    for(unsigned t=unsigned(lo)+warp;t<unsigned(hi);t+=W) {
        const int slot=int(t)+pad;
        const int page=pages.width==1 ? 0 : slot/pages.size;
        const int block=pages.table ? pages.table[Size(batch)*pages.width+page] : batch;
        if(unsigned(block)>=unsigned(pages.blocks))continue;
        const int token=slot-page*pages.size;
        const Size ki=Size(block)*pages.kb+Size(token)*pages.kt+Size(group)*pages.kh;
        const Size vi=Size(block)*pages.vb+Size(token)*pages.vt+Size(group)*pages.vh;
        float key[C],val[C];
        unpack_cache(k+ki+lane*C,key);
        unpack_cache(v+vi+lane*C,val);
        #pragma unroll
        for(int r=0;r<R;r++) {
            float dot=0.f;
            #pragma unroll
            for(int x=0;x<C;x++)dot=fmaf(query[r][x],key[x],dot);
            float score=mask.score(warp_add(dot)*multiplier);
            float next=fmaxf(peak[r],score);
            float old=__expf(peak[r]-next),weight=__expf(score-next);
            #pragma unroll
            for(int x=0;x<C;x++)sum[r][x]=fmaf(val[x],weight,old*sum[r][x]);
            den[r]=fmaf(den[r],old,weight);
            peak[r]=next;
        }
    }
    #pragma unroll
    for(int r=0;r<R;r++) {
        float* dst=&state[warp][r][lane*C];
        if constexpr(C==4) {
            *reinterpret_cast<float4*>(dst)=make_float4(sum[r][0],sum[r][1],sum[r][2],sum[r][3]);
        } else {
            *reinterpret_cast<float2*>(dst)=make_float2(sum[r][0],sum[r][1]);
        }
        if(!lane) {
            state[warp][r][D]=peak[r];
            state[warp][r][D+1]=den[r];
        }
    }
    __syncthreads();
    for(int dest=threadIdx.x;dest<D*R;dest+=W*32) {
        int r=dest/D,x=dest%D;
        float p=-CUDART_INF_F,s=0.f,acc=0.f;
        #pragma unroll
        for(int w=0;w<W;w++)p=fmaxf(p,state[w][r][D]);
        float pivot=p==-CUDART_INF_F ? 0.f : p;
        #pragma unroll
        for(int w=0;w<W;w++) {
            float alpha=__expf(state[w][r][D]-pivot);
            acc=fmaf(alpha,state[w][r][x],acc);
            s=fmaf(alpha,state[w][r][D+1],s);
        }
        out[(target+r)*D+x]=s>0.f ? acc*(value_factor/s) : 0.f;
        if(lse && !x)lse[target+r]=s>0.f ? p+logf(s) : -CUDART_INF_F;
    }
}
}

#define FA3_CACHE(TAG,T,D,R) \
ENTRY void fa3_cache_##TAG##_##D##_##R(const T* q,const T* k,const T* v, \
                         const float* qs,const float* ks,const float* vs,float* out,float* lse, \
                         int b,int m,int h,int g,int total,int splits,float scale,MASK_ARGS, \
                         const int* table,const int* starts,const int* lengths,const int* pad, \
                         int width,int size,int blocks,int kb,int kt,int kh,int vb,int vt,int vh) { \
    __shared__ __align__(16) float state[8][R][D+4]; \
    cache_step<D,R,8>(q,k,v,qs,ks,vs,out,lse,b,m,h,g,total,splits,scale,MASK, \
                      Cache{table,starts,lengths,pad,width,size,blocks,kb,kt,kh,vb,vt,vh},state); \
}

#define CACHE_GROUPS(TAG,T,D) \
FA3_CACHE(TAG,T,D,1) \
FA3_CACHE(TAG,T,D,2) \
FA3_CACHE(TAG,T,D,4)
CACHE_GROUPS(f16,H,64)
CACHE_GROUPS(f16,H,128)
CACHE_GROUPS(b16,BF,64)
CACHE_GROUPS(b16,BF,128)
CACHE_GROUPS(e4m3,Byte,64)
CACHE_GROUPS(e4m3,Byte,128)
