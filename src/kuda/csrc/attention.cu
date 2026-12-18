// SPDX-License-Identifier: Apache-2.0
// Volta-compatible attention. Four warps share 32 K/V rows. Each warp owns 16 queries.
// There is no sequence by sequence storage, cp.async, TMA, or private WMMA
// fragment-lane mapping. A replicated row factor is loaded through WMMA.
#include "bf_storage.cuh"
#include <mma.h>
#include <cuda_bf16.h>
#include <math_constants.h>
using namespace nvcuda;
using Acc = wmma::fragment<wmma::accumulator,16,16,16,float>;

template<class T> union WarpScratch {
    float scores[32*16];
    struct { T p[32*16]; float factor[16*16]; } probabilities;
};

template<int D, class T=H> struct AttentionTile {
    T q[64][D+8];
    T k[32][D+8];
    T v[32][D+8];
    WarpScratch<T> warp[4];
};

// Page strides are in elements. The token/head order can differ between
// engines. All table lookups stay on device, including during graph replay.
struct PageMap {
    const int *table;
    int width, size, count, stride, token, head, pad=0;
    KD int physical(int b, int idx) const {
        return table[Size(b)*width+(idx+pad)/size];
    }
    KD Size address(int block, int idx, int h) const {
        return Size(block)*stride+Size((idx+pad)%size)*token+Size(h)*head;
    }
};
template<class T> KD T round16(float);
template<> KD H round16<H>(float x) { return __float2half_rn(x); }
#if __CUDA_ARCH__ >= 800
template<> KD __nv_bfloat16 round16<__nv_bfloat16>(float x) { return __float2bfloat16_rn(x); }
#endif

// A half-open key interval per query. The inverse interval gives the
// queries that contribute to a key gradient. Both axes use key coordinates,
// including the lower-right shift for unequal sequence lengths.
struct Span {
    int begin, end;
};
struct ScoreRule {
    int left, right, chunk;
    float cap;
    KD static int clip(long long x, int n) {
        return x<=0 ? 0 : (x>=n ? n : int(x));
    }
    template<bool Inverse=false>
    KD Span span(int row, int shift, int n) const {
        const long long pos=Inverse ? row : static_cast<long long>(row)+shift;
        const long long origin=Inverse ? shift : 0;
        const int before=Inverse ? right : left, after=Inverse ? left : right;
        long long lo=before<0 ? origin : pos-before;
        long long hi=after<0 ? origin+n : pos+after+1;
        if(chunk>0) {
            // A negative aligned query is in a chunk before the first key.
            if(pos<0)return {0,0};
            const long long first=pos-pos%chunk;
            if(lo<first)lo=first;
            if(hi>first+chunk)hi=first+chunk;
        }
        return {clip(lo-origin,n),clip(hi-origin,n)};
    }
    KD float score(float z) const { return cap>0.f ? cap*tanhf(z/cap) : z; }
};
#define RULE_ARGS int left,int right,int chunk,float cap
#define LOCAL_RULE ScoreRule{left,right,chunk,cap}

template<int D, bool Paged=false, class T=H, bool Local=false>
KD void attention(const T* q, const T* k, const T* v, T* out, float* lse,
                       int nq, int nk, int heads, int kvheads, int causal_offset,
                       float scale, AttentionTile<D,T>& s, PageMap pages={}, int first=0,
                       ScoreRule rule={}) {
    constexpr int stride=D+8;
    const int tid=threadIdx.x, lane=tid%32, warp=tid/32;
    const int q0=64*blockIdx.x, h=blockIdx.y, b=blockIdx.z;
    const Size qbase=Paged ? Size(first)*heads+h : Size(b*heads+h)*nq;
    const int qstep=Paged ? heads : 1;
    const Size kbase=Size(b*kvheads+h/(heads/kvheads))*nk;
    const int row=lane&15, halfwarp=lane>>4;
    const int qi=q0+16*warp+row;
    WarpScratch<T>& temp=s.warp[warp];
    for(int i=tid; i<64*(D/8); i+=128) {
        int r=i/(D/8),c=(i%(D/8))*8;
        uint4 value=make_uint4(0,0,0,0);
        if(q0+r<nq) value=*reinterpret_cast<const uint4*>(q+(qbase+Size(q0+r)*qstep)*D+c);
        *reinterpret_cast<uint4*>(&s.q[r][c])=value;
    }
    int begin=0, bound=nk;
    Span visible={0,nk};
    if constexpr(Local) {
        const int shift=causal_offset>=0 ? causal_offset : nk-nq;
        visible=rule.span(qi,shift,nk);
        // Endpoints move monotonically across the query tile. Skip entire
        // K/V tiles on either side before reading global memory.
        begin=rule.span(q0,shift,nk).begin;
        bound=rule.span(q0+min(nq-q0-1,63),shift,nk).end;
    } else if(causal_offset>=0) bound=int(min(unsigned(nk),unsigned(q0)+64+causal_offset));
    // Never dereference an invalid block, even for unchecked engine metadata.
    if constexpr(Paged) {
        bool bad=false;
        if constexpr(Local) if(bound<=begin)return; // output and LSE are preinitialized
        const int first_col=(pages.pad+begin)/pages.size;
        const int last_col=(pages.pad+(Local ? bound : nk)-1)/pages.size;
        for(unsigned col=unsigned(tid)+first_col;col<=unsigned(last_col);col+=128) {
            int page=pages.table[Size(b)*pages.width+col];
            bad |= unsigned(page)>=unsigned(pages.count);
        }
        if(__syncthreads_or(bad))return;
    }
    Acc acc[D/16];
    #pragma unroll
    for(int col=0;col<D/16;col++) wmma::fill_fragment(acc[col],0.f);
    float maximum=-CUDART_INF_F,den=0.f;
    for (unsigned kb=begin;kb<unsigned(bound);kb+=32) {
        for(int i=tid;i<32*(D/8);i+=128) {
            int r=i/(D/8),c=(i%(D/8))*8;
            uint4 key=make_uint4(0,0,0,0),value=key;
            if(kb+r<unsigned(Local ? bound : nk)) {
                Size pos;
                if constexpr(Paged) {
                    int page=pages.physical(b,kb+r);
                    pos=pages.address(page,kb+r,h/(heads/kvheads))+c;
                } else pos=(kbase+kb+r)*D+c;
                key=*reinterpret_cast<const uint4*>(k+pos);
                value=*reinterpret_cast<const uint4*>(v+pos);
            }
            *reinterpret_cast<uint4*>(&s.k[r][c])=key;
            *reinterpret_cast<uint4*>(&s.v[r][c])=value;
        }
        __syncthreads();
        Acc dot[2];
        wmma::fill_fragment(dot[0],0.f);
        wmma::fill_fragment(dot[1],0.f);
        #pragma unroll
        for(int d=0;d<D;d+=16) {
            wmma::fragment<wmma::matrix_a,16,16,16,T,wmma::row_major> qa;
            wmma::load_matrix_sync(qa,&s.q[warp*16][d],stride);
            #pragma unroll
            for(int i=0;i<2;i++) {
                wmma::fragment<wmma::matrix_b,16,16,16,T,wmma::col_major> kbfrag;
                wmma::load_matrix_sync(kbfrag,&s.k[16*i][d],stride);
                wmma::mma_sync(dot[i],qa,kbfrag,dot[i]);
            }
        }
        wmma::store_matrix_sync(temp.scores,dot[0],16,wmma::mem_col_major);
        wmma::store_matrix_sync(temp.scores+256,dot[1],16,wmma::mem_col_major);
        __syncwarp();
        float p[16];
        float local=-CUDART_INF_F;
        #pragma unroll
        for(int i=0;i<16;i++){
            int col=2*i+halfwarp;
            unsigned key=kb+col;
            float z=temp.scores[col*16+row]*scale;
            if constexpr(Local)
                p[i]=key>=unsigned(visible.begin) && key<unsigned(visible.end) ? rule.score(z) : -CUDART_INF_F;
            else
                p[i]=(key<unsigned(nk) && (causal_offset<0 || key<=unsigned(qi)+causal_offset)) ? z : -CUDART_INF_F;
            local=fmaxf(local,p[i]);
        }
        float next=fmaxf(maximum,fmaxf(local,__shfl_xor_sync(0xffffffff,local,16)));
        // A later query can have no visible key in early tiles, or at all.
        // Keep zero mass until a finite score enters the running reduction.
        const float pivot=Local && next==-CUDART_INF_F ? 0.f : next;
        float alpha=__expf(maximum-pivot);
        float mass=0.f;
        #pragma unroll
        for(int i=0;i<16;i++){
            p[i]=__expf(p[i]-pivot);
            mass+=p[i];
        }
        mass+=__shfl_xor_sync(0xffffffff,mass,16);
        den=fmaf(den,alpha,mass);
        maximum=next;
        __syncwarp();
        #pragma unroll
        for(int i=0;i<16;i++)
            temp.probabilities.p[(2*i+halfwarp)*16+row]=round16<T>(p[i]);
        #pragma unroll
        for(int i=0;i<8;i++) temp.probabilities.factor[(2*i+halfwarp)*16+row]=alpha;
        __syncwarp();
        Acc factor;
        wmma::load_matrix_sync(factor,temp.probabilities.factor,16,wmma::mem_col_major);
        #pragma unroll
        for(int col=0;col<D/16;col++){
            #pragma unroll
            for(int i=0;i<Acc::num_elements;i++) acc[col].x[i]*=factor.x[i];
        }
        #pragma unroll
        for(int r=0;r<2;r++){
            wmma::fragment<wmma::matrix_a,16,16,16,T,wmma::col_major> pf;
            wmma::load_matrix_sync(pf,temp.probabilities.p+256*r,16);
            #pragma unroll
            for(int col=0;col<D/16;col++){
                wmma::fragment<wmma::matrix_b,16,16,16,T,wmma::row_major> vf;
                wmma::load_matrix_sync(vf,&s.v[16*r][16*col],stride);
                wmma::mma_sync(acc[col],pf,vf,acc[col]);
            }
        }
        __syncthreads();
    }
    if(lse && qi<nq && !halfwarp) lse[qbase+Size(qi)*qstep]=maximum+logf(den);
    float inv=Local && den==0.f ? 0.f : 1.f/den;
    #pragma unroll
    for(int j=0;j<D/16;j++) {
        wmma::store_matrix_sync(temp.scores,acc[j],16,wmma::mem_col_major);
        __syncwarp();
        if (qi<nq) {
            #pragma unroll
            for(int i=0;i<8;i++){
                int d=2*i+halfwarp;
                out[(qbase+Size(qi)*qstep)*D+16*j+d]=round16<T>(temp.scores[d*16+row]*inv);
            }
        }
        __syncwarp();
    }
}

// A different schedule for streaming autoregressive decoding. Each warp
// processes a disjoint subset of the visible prefix, then merges its state.
template<int D, bool Multi=false, typename Out> KD void decode(const H* q,const H* k,const H* v,const int *pos,
                    Out *out,int heads,int kvheads,int capacity,float scale,
                    float (&partial)[8][D+2]) {
    int tid=threadIdx.x,lane=tid&31,warp=tid>>5, b=blockIdx.y,h=blockIdx.x;
    const int j0=Multi?blockIdx.z:0;
    int last=pos[b];
    if(Multi)last=(last>=0 && last<capacity-j0)?last+j0:-1;
    const Size out_base=(Size(b*heads+h)*(Multi?gridDim.z:1)+j0)*D;
    Size cache=Size(b*kvheads+h/(heads/kvheads))*capacity*D;
    // Partition the keys by groups of eight. Interleaving balances work
    // even while the populated prefix is much shorter than the capacity.
    const int start=Multi?0:blockIdx.z*8;
    const Size dest=((out_base/D)*gridDim.z+blockIdx.z)*(D+2);
    if(last<start || last>=capacity){
        if constexpr(sizeof(Out)==4) {
            if(tid<D+2) out[dest+tid]=(tid==D ? -CUDART_INF_F : 0.f);
        } else if(tid<D) out[out_base+tid]=__float2half_rn(0.f);
        return;
    }
    constexpr int R=(D+31)/32;
    float sums[R]={},qr[R];
    #pragma unroll
    for(int j=0;j<R;j++) qr[j]=lane+32*j<D ? __half2float(q[out_base+lane+32*j]) : 0.f;
    float maximum=-CUDART_INF_F,den=0.f;
    for(int idx=start+warp;idx<=last;idx+=Multi?8:8*gridDim.z) {
        float dot=0.f;
        Size p=cache+Size(idx)*D;
        #pragma unroll
        for(int j=0;j<R;j++) if(lane+32*j<D)
            dot=fmaf(qr[j],__half2float(k[p+lane+32*j]),dot);
        dot=warp_add(dot)*scale;
        float next=fmaxf(dot,maximum),alpha=__expf(maximum-next),pnew=__expf(dot-next);
        #pragma unroll
        for(int j=0;j<R;j++) if(lane+32*j<D)
            sums[j]=fmaf(pnew,__half2float(v[p+lane+32*j]),sums[j]*alpha);
        den=den*alpha+pnew; maximum=next;
    }
    #pragma unroll
    for(int j=0;j<R;j++) if(lane+32*j<D) partial[warp][lane+32*j]=sums[j];
    if(!lane){partial[warp][D]=maximum;partial[warp][D+1]=den;}
    __syncthreads();
    if(tid<D) {
        float maxall=-CUDART_INF_F;
        #pragma unroll
        for(int i=0;i<8;i++) maxall=fmaxf(maxall,partial[i][D]);
        float num=0.f,total=0.f;
        #pragma unroll
        for(int i=0;i<8;i++){
            float a=__expf(partial[i][D]-maxall);
            num+=partial[i][tid]*a; total+=partial[i][D+1]*a;
        }
        if constexpr(sizeof(Out)==4) {
            out[dest+tid]=num;
            if(tid==0){out[dest+D]=maxall;out[dest+D+1]=total;}
        } else out[out_base+tid]=__float2half_rn(num/total);
    }
}

ENTRY void merge_decode(const float *parts,H *out,int count,int d) {
    const int j=threadIdx.x;
    if(j>=d)return;
    parts+=Size(blockIdx.x)*count*(d+2);
    float maximum=-CUDART_INF_F;
    for(int i=0;i<count;i++)maximum=fmaxf(maximum,parts[i*(d+2)+d]);
    float den=0.f,num=0.f;
    for(int i=0;i<count;i++,parts+=d+2) {
        if(parts[d+1]==0.f)continue;
        float a=__expf(parts[d]-maximum);
        den=fmaf(a,parts[d+1],den);
        num=fmaf(a,parts[j],num);
    }
    out[Size(blockIdx.x)*d+j]=__float2half_rn(den ? num/den : 0.f);
}

#define ATTENTION(D) \
ENTRY void block_decode_##D(const H* q,const H* k,const H* v,const int* pos,H* out,int h,int kv,int n,float scale){ \
    __shared__ float part[8][D+2];decode<D,true>(q,k,v,pos,out,h,kv,n,scale,part); \
} \
ENTRY void split_decode_##D(const H* q,const H* k,const H* v,const int* pos,float* out,int h,int kv,int n,float scale){ \
    __shared__ float part[8][D+2];decode<D>(q,k,v,pos,out,h,kv,n,scale,part); \
} \
ENTRY void decode_##D(const H* q,const H* k,const H* v,const int* pos,H* out,int h,int kv,int n,float scale){ \
    __shared__ float part[8][D+2];decode<D>(q,k,v,pos,out,h,kv,n,scale,part); \
}
ATTENTION(32)
ATTENTION(64)
ATTENTION(80)
ATTENTION(96)
ATTENTION(128)


// Backward recomputes probabilities from saved logsumexp values in FP32.
// One warp owns a complete output-gradient row. Separate dQ and dK/dV
// ownership avoids both atomics across query heads and a quadratic buffer.
template<int D,bool Query,class T,bool Local=false>
KD void backward_core(const T *q,const T *k,const T *v,const T *dout,
                      const float *lse,const float *delta,T *dq,T *dk,T *dv,
                      int nq,int nk,int heads,int kvheads,int off,float scale,ScoreRule rule={}){
    const int b=blockIdx.z, h=blockIdx.y;
    const int row=blockIdx.x*(blockDim.x/32)+threadIdx.x/32;
    const int lane=threadIdx.x%32, groups=heads/kvheads;
    if(row>=(Query?nq:nk))return;
    const int kh=Query?h/groups:h;
    const Size kv0=Size(b*kvheads+kh)*nk;
    constexpr int R=(D+31)/32;
    float a[R]={},z[R]={};
    const int head0=Query ? h : kh*groups;
    const int head1=Query ? h+1 : (kh+1)*groups;
    int start=(Query || off<0) ? 0 : max(0,row-off);
    int end=Query ? (off<0 ? nk : min(nk,row+off+1)) : nq;
    if constexpr(Local) {
        const Span bounds=rule.span<!Query>(row,off>=0 ? off : nk-nq,Query ? nk : nq);
        start=bounds.begin;
        end=bounds.end;
    }
    for(int gh=head0;gh<head1;gh++) {
        const Size q0=Size(b*heads+gh)*nq;
        for(int i=start;i<end;i++){
            const Size qi=q0+(Query?row:i),ki=kv0+(Query?i:row);
            float qk=0.f,dp=0.f;
            float x[R],y[R],g[R];
            #pragma unroll
            for(int j=0;j<R;j++){
                int col=lane+32*j;
                if(col<D){
                    x[j]=float(q[qi*D+col]);
                    y[j]=float(k[ki*D+col]);
                    g[j]=float(dout[qi*D+col]);
                    qk=fmaf(x[j],y[j],qk);
                    dp=fmaf(g[j],float(v[ki*D+col]),dp);
                }
            }
            float score=warp_add(qk)*scale, slope=scale;
            if constexpr(Local) {
                if(rule.cap>0.f) {
                    float u=tanhf(score/rule.cap);
                    score=rule.cap*u;
                    slope*=fmaf(-u,u,1.f);
                }
            }
            float p=__expf(score-lse[qi]);
            float ds=p*(warp_add(dp)-delta[qi])*slope;
            #pragma unroll
            for(int j=0;j<R;j++) if(lane+32*j<D){
                a[j]=fmaf(ds,Query?y[j]:x[j],a[j]);
                if constexpr(!Query) z[j]=fmaf(p,g[j],z[j]);
            }
        }
    }
    #pragma unroll
    for(int j=0;j<R;j++) if(lane+32*j<D){
        int col=lane+32*j;
        if constexpr(Query) dq[(Size(b*heads+h)*nq+row)*D+col]=round16<T>(a[j]);
        else {
            dk[(kv0+row)*D+col]=round16<T>(a[j]);
            dv[(kv0+row)*D+col]=round16<T>(z[j]);
        }
    }
}
template<class T>
KD void row_delta(const T *out,const T *dout,float *delta,int rows,int d){
    int id=blockIdx.x*(blockDim.x/32)+threadIdx.x/32,lane=threadIdx.x%32;
    if (id>=rows) return;
    float sum=0.f;
    for(int i=lane;i<d;i+=32){
        Size off=Size(id)*d+i;
        sum=fmaf(float(out[off]),float(dout[off]),sum);
    }
    sum=warp_add(sum);
    if(!lane) delta[id]=sum;
}
#define DENSE(D,T,NAME) \
ENTRY void NAME##_##D(const T* q,const T* k,const T* v,T* out,float* lse,int nq,int nk,int h,int kv,int offset,float scale){ \
    __shared__ __align__(32) AttentionTile<D,T> tile; \
    attention<D>(q,k,v,out,lse,nq,nk,h,kv,offset,scale,tile); \
}
#define BACK(D,T,NAME,N,Q) \
ENTRY void NAME##_##N##_##D(const T *q,const T *k,const T *v,const T *g,const float *l,const float *t, \
                           T *a,T *b,T *c,int nq,int nk,int h,int kv,int off,float scale){ \
    backward_core<D,Q>(q,k,v,g,l,t,a,b,c,nq,nk,h,kv,off,scale); \
}
#define TRAIN(D,T,NAME) DENSE(D,T,NAME) BACK(D,T,NAME,dq,true) BACK(D,T,NAME,dkv,false)
#define TRAIN_DIMS(T,NAME) \
ENTRY void NAME##_delta(const T *out,const T *dout,float *delta,int rows,int d) { \
    row_delta(out,dout,delta,rows,d); \
} \
TRAIN(32,T,NAME) TRAIN(64,T,NAME) TRAIN(80,T,NAME) TRAIN(96,T,NAME) TRAIN(128,T,NAME)
TRAIN_DIMS(H,attn)
#if __CUDA_ARCH__ >= 800
TRAIN_DIMS(__nv_bfloat16,attn_bf16)
#endif

// Scatter [token, group, dimension] K/V into arbitrary physical cache slots.
// -1 is padding. Slot assignments must be unique within a write operation.
ENTRY void cache_write(const H* k, const H* v, H* keys, H* values, const long long* slots,
                       int tokens, int groups, int d, int size, int count, int stride,
                       int token, int head, int kstep, int vstep) {
    const int row=blockIdx.x;
    if(row>=tokens)return;
    const long long slot=slots[row];
    if(slot<0 || slot>=static_cast<long long>(count)*size)return;
    const Size base=Size(slot/size)*stride+Size(slot%size)*token;
    for(int i=threadIdx.x;i<groups*(d/8);i+=blockDim.x) {
        const Size target=base+Size(i/(d/8))*head+(i%(d/8))*8;
        *reinterpret_cast<uint4*>(keys+target)=*reinterpret_cast<const uint4*>(k+Size(row)*kstep+8*i);
        *reinterpret_cast<uint4*>(values+target)=*reinterpret_cast<const uint4*>(v+Size(row)*vstep+8*i);
    }
}

template<int D, bool Split=false, class T,bool Local=false>
KD void paged_step(const T* q, const T* k, const T* v, T* out, float* lse, PageMap map,
                   int row, int end, int heads, int groups, float scale, float (&state)[8][D+2],
                   float *parts=nullptr, int splits=1, int begin=0, ScoreRule rule={}) {
    const int tid=threadIdx.x, lane=tid&31, warp=tid/32;
    const int h=blockIdx.y, b=blockIdx.z, g=h/(heads/groups);
    const Size dest=Size(row)*heads+h;
    const int partition=Split ? blockIdx.x%splits : 0;
    const Size slot=(dest*splits+partition)*(D+2);
    if constexpr(Split) {
        // Scratch starts at zero. A zero denominator marks an empty shard.
        if(8*partition>=end-begin)return;
    }
    constexpr int R=(D+31)/32;
    float qr[R], sums[R]={};
    #pragma unroll
    for(int i=0;i<R;i++) {
        int j=lane+32*i;
        qr[i]=j<D ? float(q[dest*D+j]) : 0.f;
    }
    float maximum=-CUDART_INF_F,den=0.f;
    bool bad=false;
    for(unsigned idx=unsigned(begin)+8*partition+warp;idx<unsigned(end);idx+=8*splits) {
        int block=map.physical(b,idx);
        if(unsigned(block)>=unsigned(map.count)){bad=true;break;}
        Size off=map.address(block,idx,g);
        float dot=0.f;
        #pragma unroll
        for(int i=0;i<R;i++) {
            int j=lane+32*i;
            if(j<D)dot=fmaf(qr[i],float(k[off+j]),dot);
        }
        dot=warp_add(dot)*scale;
        if constexpr(Local)dot=rule.score(dot);
        float next=fmaxf(dot,maximum), alpha=__expf(maximum-next), p=__expf(dot-next);
        #pragma unroll
        for(int i=0;i<R;i++) {
            int j=lane+32*i;
            if(j<D)sums[i]=fmaf(p,float(v[off+j]),alpha*sums[i]);
        }
        den=fmaf(den,alpha,p);
        maximum=next;
    }
    #pragma unroll
    for(int i=0;i<R;i++)if(lane+32*i<D)state[warp][lane+32*i]=sums[i];
    if(!lane){state[warp][D]=maximum;state[warp][D+1]=den;}
    if(__syncthreads_or(bad)) {
        if constexpr(Split) if(!tid)parts[slot+D+1]=-1.f;
        return;
    }
    if(tid<D) {
        float m=-CUDART_INF_F;
        #pragma unroll
        for(int w=0;w<8;w++)m=fmaxf(m,state[w][D]);
        float sum=0.f,z=0.f;
        #pragma unroll
        for(int w=0;w<8;w++) {
            float a=__expf(state[w][D]-m);
            z=fmaf(a,state[w][D+1],z);
            sum=fmaf(a,state[w][tid],sum);
        }
        if constexpr(Split) {
            parts[slot+tid]=sum;
            if(!tid){parts[slot+D]=m;parts[slot+D+1]=z;}
        } else {
            out[dest*D+tid]=round16<T>(sum/z);
            if(lse && !tid)lse[dest]=m+logf(z);
        }
    }
}

// Reduce independent online-softmax states. Empty partitions (including
// graph padding) must not perturb the maximum even if all logits are negative.
template<class T>
KD void paged_merge(const float* parts,T* out,float* lse,int splits,int d) {
    int j=threadIdx.x;
    if(j>=d)return;
    Size row=Size(blockIdx.x)*gridDim.y+blockIdx.y;
    parts+=row*splits*(d+2);
    float maximum=-CUDART_INF_F;
    for(int i=0;i<splits;i++) {
        const float* p=parts+i*(d+2);
        if(p[d+1]<0.f)return; // a shard encountered an out-of-range physical page
        if(p[d+1]>0.f)maximum=fmaxf(maximum,p[d]);
    }
    float sum=0.f,den=0.f;
    for(int i=0;i<splits;i++) {
        const float* p=parts+i*(d+2);
        if(p[d+1]==0.f)continue;
        float a=__expf(p[d]-maximum);
        sum=fmaf(a,p[j],sum);
        den=fmaf(a,p[d+1],den);
    }
    if(den>0.f) {
        out[row*d+j]=round16<T>(sum/den);
        if(!j && lse)lse[row]=maximum+logf(den);
    }
}

// Tile prefill queries over the same page table used by short decode. Both
// kernels see the new tokens after the preceding stream-ordered cache write.
#define PAGE_ARGS(T) const T* q, const T* k, const T* v, T* out, float* lse, \
    const int* table, const int* starts, const int* lengths, int tokens, int heads, \
    int groups, int width, int size, int count, int stride, int token, int head, int causal, float scale
#define PAGE_METADATA \
    int b=blockIdx.z, first=starts[b], last=starts[b+1], nk=lengths[b]; \
    if(first<0 || last<=first || last>tokens || nk<=0 || nk>width*size)return; \
    int nq=last-first; \
    PageMap map={table,width,size,count,stride,token,head};
#define PAGE_ROW \
    PAGE_METADATA \
    if(nk<nq)return;
// With left padding only [pad, lengths[b]) holds live keys. Absolute
// positions drive physical addressing. Visibility uses logical positions.
#define LOCAL_ROW \
    PAGE_METADATA \
    if(leftpad){ \
        map.pad=leftpad[b]; \
        if(map.pad<0 || map.pad>=nk)return; \
        nk-=map.pad; \
    }
#define PAGE_KERNELS(D,T,TAG) \
ENTRY void paged_prefill_##TAG##_##D(PAGE_ARGS(T)) { \
    PAGE_ROW \
    if(blockIdx.x*64>=unsigned(nq))return; \
    __shared__ __align__(32) AttentionTile<D,T> tile; \
    attention<D,true>(q,k,v,out,lse,nq,nk,heads,groups,causal?nk-nq:-1,scale,tile,map,first); \
} \
ENTRY void paged_decode_##TAG##_##D(PAGE_ARGS(T)) { \
    PAGE_ROW \
    if(blockIdx.x>=unsigned(nq))return; \
    __shared__ float state[8][D+2]; \
    paged_step<D>(q,k,v,out,lse,map,first+blockIdx.x,causal?nk-nq+blockIdx.x+1:nk,heads,groups,scale,state); \
} \
ENTRY void paged_split_##TAG##_##D(PAGE_ARGS(T),float* parts,int splits) { \
    PAGE_ROW \
    int j=blockIdx.x/splits; \
    if(j>=nq)return; \
    __shared__ float state[8][D+2]; \
    paged_step<D,true>(q,k,v,out,lse,map,first+j,causal?nk-nq+j+1:nk,heads,groups,scale,state,parts,splits); \
}
#define PAGE_DIMS(T,TAG) \
    ENTRY void paged_merge_##TAG(const float* parts,T* out,float* lse,int splits,int d) { \
        paged_merge(parts,out,lse,splits,d); \
    } \
    PAGE_KERNELS(32,T,TAG) PAGE_KERNELS(64,T,TAG) PAGE_KERNELS(80,T,TAG) \
    PAGE_KERNELS(96,T,TAG) PAGE_KERNELS(128,T,TAG)
PAGE_DIMS(H,f16)
#if __CUDA_ARCH__ >= 800
PAGE_DIMS(__nv_bfloat16,bf16)
#endif

// Keep the original dense and scheduler entry points independent of the
// policy arguments. Only a non-default request pays for span or cap logic.
#define LOCAL_BACK(D,T,NAME,N,Q) \
ENTRY void NAME##_local_##N##_##D(const T *q,const T *k,const T *v,const T *g,const float *l,const float *t, \
    T *a,T *b,T *c,int nq,int nk,int h,int kv,int off,float scale,RULE_ARGS){ \
    backward_core<D,Q,T,true>(q,k,v,g,l,t,a,b,c,nq,nk,h,kv,off,scale,LOCAL_RULE); \
}
#define LOCAL_KERNELS(D,T,NAME,TAG) \
ENTRY void NAME##_local_##D(const T* q,const T* k,const T* v,T* out,float* lse, \
    int nq,int nk,int h,int kv,int off,float scale,RULE_ARGS){ \
    __shared__ __align__(32) AttentionTile<D,T> tile; \
    attention<D,false,T,true>(q,k,v,out,lse,nq,nk,h,kv,off,scale,tile,{},0,LOCAL_RULE); \
} \
LOCAL_BACK(D,T,NAME,dq,true) LOCAL_BACK(D,T,NAME,dkv,false) \
ENTRY void paged_local_prefill_##TAG##_##D(PAGE_ARGS(T),RULE_ARGS,const int* leftpad) { \
    LOCAL_ROW \
    if(blockIdx.x*64>=unsigned(nq))return; \
    __shared__ __align__(32) AttentionTile<D,T> tile; \
    attention<D,true,T,true>(q,k,v,out,lse,nq,nk,heads,groups,causal?nk-nq:-1,scale,tile,map,first,LOCAL_RULE); \
} \
LOCAL_PAGED(D,T,TAG)
#define LOCAL_PAGED(D,T,TAG) \
ENTRY void paged_local_decode_##TAG##_##D(PAGE_ARGS(T),RULE_ARGS,const int* leftpad) { \
    LOCAL_ROW \
    if(blockIdx.x>=unsigned(nq))return; \
    const Span keys=LOCAL_RULE.span(blockIdx.x,nk-nq,nk); \
    if(keys.begin>=keys.end)return; \
    __shared__ float state[8][D+2]; \
    paged_step<D,false,T,true>(q,k,v,out,lse,map,first+blockIdx.x,keys.end,heads,groups,scale,state, \
                              nullptr,1,keys.begin,LOCAL_RULE); \
} \
ENTRY void paged_local_split_##TAG##_##D(PAGE_ARGS(T),float* parts,int splits,RULE_ARGS,const int* leftpad) { \
    LOCAL_ROW \
    int j=blockIdx.x/splits; \
    if(j>=nq)return; \
    const Span keys=LOCAL_RULE.span(j,nk-nq,nk); \
    if(keys.begin>=keys.end)return; \
    __shared__ float state[8][D+2]; \
    paged_step<D,true,T,true>(q,k,v,out,lse,map,first+j,keys.end,heads,groups,scale,state, \
                             parts,splits,keys.begin,LOCAL_RULE); \
}
#define LOCAL_DIMS(T,NAME,TAG) \
    LOCAL_KERNELS(32,T,NAME,TAG) LOCAL_KERNELS(64,T,NAME,TAG) LOCAL_KERNELS(80,T,NAME,TAG) \
    LOCAL_KERNELS(96,T,NAME,TAG) LOCAL_KERNELS(128,T,NAME,TAG)
LOCAL_DIMS(H,attn,f16)
#if __CUDA_ARCH__ >= 800
LOCAL_DIMS(__nv_bfloat16,attn_bf16,bf16)
#else
// BF16 on Volta and Turing. Read two bytes per element, widen in a
// register, accumulate in FP32, and round once per stored output. Neither
// an expanded cache nor a full attention matrix is required.
struct Wide {
    BF bits;
    KD operator float() const { return widen(bits); }
};
static_assert(sizeof(Wide)==2, "Expected BF16 storage");
template<> KD Wide round16<Wide>(float x) { return Wide{narrow(x)}; }

// One warp per dense query. Unlike the paged kernel there is no block
// reduction or page-table lookup in the inner loop.
template<int D>
KD void local_wide(const Wide* q,const Wide* k,const Wide* v,Wide* out,float* lse,
                    int nq,int nk,int heads,int groups,int off,float scale,ScoreRule rule){
    int row=4*blockIdx.x+threadIdx.x/32, lane=threadIdx.x%32;
    if(row>=nq)return;
    int h=blockIdx.y, b=blockIdx.z;
    Size dest=Size(b*heads+h)*nq+row;
    Size base=Size(b*groups+h/(heads/groups))*nk;
    Span keys=rule.span(row,off>=0 ? off : nk-nq,nk);
    constexpr int R=(D+31)/32;
    float qr[R], sums[R]={};
    #pragma unroll
    for(int i=0;i<R;i++){
        int d=lane+i*32;
        qr[i]=d<D ? float(q[dest*D+d]) : 0.f;
    }
    float maximum=-CUDART_INF_F,den=0.f;
    for(int idx=keys.begin;idx<keys.end;idx++){
        Size offset=(base+idx)*D;
        float z=0.f;
        #pragma unroll
        for(int i=0;i<R;i++)if(lane+32*i<D)z=fmaf(qr[i],k[offset+lane+32*i],z);
        z=rule.score(warp_add(z)*scale);
        float next=fmaxf(maximum,z), alpha=__expf(maximum-next), p=__expf(z-next);
        #pragma unroll
        for(int i=0;i<R;i++)if(lane+32*i<D)
            sums[i]=fmaf(p,v[offset+lane+32*i],alpha*sums[i]);
        den=fmaf(den,alpha,p);
        maximum=next;
    }
    if(lse && !lane)lse[dest]=maximum+logf(den);
    #pragma unroll
    for(int i=0;i<R;i++)if(lane+32*i<D)
        out[dest*D+lane+32*i]=round16<Wide>(den>0.f ? sums[i]/den : 0.f);
}
ENTRY void attn_wide_delta(const Wide *out,const Wide *g,float *delta,int n,int d){
    row_delta(out,g,delta,n,d);
}
ENTRY void paged_merge_wide(const float* parts,Wide* out,float* lse,int splits,int d) {
    paged_merge(parts,out,lse,splits,d);
}
#define WIDE_LOCAL(D) \
ENTRY void attn_wide_local_##D(const Wide* q,const Wide* k,const Wide* v,Wide* out,float* lse, \
    int nq,int nk,int h,int kv,int off,float scale,RULE_ARGS){ \
    local_wide<D>(q,k,v,out,lse,nq,nk,h,kv,off,scale,LOCAL_RULE); \
} \
LOCAL_BACK(D,Wide,attn_wide,dq,true) LOCAL_BACK(D,Wide,attn_wide,dkv,false) \
LOCAL_PAGED(D,Wide,wide)
WIDE_LOCAL(32)
WIDE_LOCAL(64)
WIDE_LOCAL(80)
WIDE_LOCAL(96)
WIDE_LOCAL(128)
#endif
