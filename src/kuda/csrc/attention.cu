// SPDX-License-Identifier: Apache-2.0
// Volta attention. Four warps share 32 K/V rows. Each warp owns 16 queries.
// There is no sequence by sequence storage, cp.async, TMA, or private WMMA
// fragment-lane mapping. A replicated row factor is loaded through WMMA.
#include "base.cuh"
#include <mma.h>
#include <math_constants.h>
using namespace nvcuda;
using Acc = wmma::fragment<wmma::accumulator,16,16,16,float>;

union WarpScratch {
    float scores[32*16];
    struct { H p[32*16]; float factor[16*16]; } probabilities;
};

template<int D> struct AttentionTile {
    H q[64][D+8];
    H k[32][D+8];
    H v[32][D+8];
    WarpScratch warp[4];
};

template<int D> KD void attention(const H* q, const H* k, const H* v, H* out, float* lse,
                       int nq, int nk, int heads, int kvheads, int causal_offset,
                       float scale, AttentionTile<D>& s) {
    constexpr int stride=D+8;
    const int tid=threadIdx.x, lane=tid%32, warp=tid/32;
    const int q0=64*blockIdx.x, h=blockIdx.y, b=blockIdx.z;
    const Size qbase=Size(b*heads+h)*nq;
    const Size kbase=Size(b*kvheads+h/(heads/kvheads))*nk;
    const int row=lane&15, halfwarp=lane>>4;
    const int qi=q0+16*warp+row;
    WarpScratch& temp=s.warp[warp];
    for(int i=tid; i<64*(D/8); i+=128) {
        int r=i/(D/8),c=(i%(D/8))*8;
        uint4 value=make_uint4(0,0,0,0);
        if(q0+r<nq) value=*reinterpret_cast<const uint4*>(q+(qbase+q0+r)*D+c);
        *reinterpret_cast<uint4*>(&s.q[r][c])=value;
    }
    Acc acc[D/16];
    #pragma unroll
    for(int col=0;col<D/16;col++) wmma::fill_fragment(acc[col],0.f);
    float maximum=-CUDART_INF_F,den=0.f;
    int bound=nk;
    if(causal_offset>=0) bound=min(nk,q0+64+causal_offset);
    for (int kb=0;kb<bound;kb+=32) {
        for(int i=tid;i<32*(D/8);i+=128) {
            int r=i/(D/8),c=(i%(D/8))*8;
            uint4 key=make_uint4(0,0,0,0),value=key;
            if(kb+r<nk) {
                Size pos=(kbase+kb+r)*D+c;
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
            wmma::fragment<wmma::matrix_a,16,16,16,H,wmma::row_major> qa;
            wmma::load_matrix_sync(qa,&s.q[warp*16][d],stride);
            #pragma unroll
            for(int i=0;i<2;i++) {
                wmma::fragment<wmma::matrix_b,16,16,16,H,wmma::col_major> kbfrag;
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
            int col=2*i+halfwarp, key=kb+col;
            float z=temp.scores[col*16+row]*scale;
            p[i]=(key<nk && (causal_offset<0 || key<=qi+causal_offset)) ? z : -CUDART_INF_F;
            local=fmaxf(local,p[i]);
        }
        float next=fmaxf(maximum,fmaxf(local,__shfl_xor_sync(0xffffffff,local,16)));
        float alpha=__expf(maximum-next);
        float mass=0.f;
        #pragma unroll
        for(int i=0;i<16;i++){
            p[i]=__expf(p[i]-next);
            mass+=p[i];
        }
        mass+=__shfl_xor_sync(0xffffffff,mass,16);
        den=fmaf(den,alpha,mass);
        maximum=next;
        __syncwarp();
        #pragma unroll
        for(int i=0;i<16;i++)
            temp.probabilities.p[(2*i+halfwarp)*16+row]=__float2half_rn(p[i]);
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
            wmma::fragment<wmma::matrix_a,16,16,16,H,wmma::col_major> pf;
            wmma::load_matrix_sync(pf,temp.probabilities.p+256*r,16);
            #pragma unroll
            for(int col=0;col<D/16;col++){
                wmma::fragment<wmma::matrix_b,16,16,16,H,wmma::row_major> vf;
                wmma::load_matrix_sync(vf,&s.v[16*r][16*col],stride);
                wmma::mma_sync(acc[col],pf,vf,acc[col]);
            }
        }
        __syncthreads();
    }
    if(lse && qi<nq && !halfwarp) lse[qbase+qi]=maximum+logf(den);
    float inv=1.f/den;
    #pragma unroll
    for(int j=0;j<D/16;j++) {
        wmma::store_matrix_sync(temp.scores,acc[j],16,wmma::mem_col_major);
        __syncwarp();
        if (qi<nq) {
            #pragma unroll
            for(int i=0;i<8;i++){
                int d=2*i+halfwarp;
                out[(qbase+qi)*D+16*j+d]=__float2half_rn(temp.scores[d*16+row]*inv);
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
ENTRY void attn_##D(const H* q,const H* k,const H* v,H* out,float* lse,int nq,int nk,int h,int kv,int offset,float scale){ \
    __shared__ __align__(32) AttentionTile<D> tile; attention<D>(q,k,v,out,lse,nq,nk,h,kv,offset,scale,tile); \
} \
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
template<int D,bool Query>
KD void backward_core(const H *q,const H *k,const H *v,const H *dout,
                      const float *lse,const float *delta,H *dq,H *dk,H *dv,
                      int nq,int nk,int heads,int kvheads,int off,float scale){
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
    const int start=(Query || off<0) ? 0 : max(0,row-off);
    const int end=Query ? (off<0 ? nk : min(nk,row+off+1)) : nq;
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
                    x[j]=__half2float(q[qi*D+col]);
                    y[j]=__half2float(k[ki*D+col]);
                    g[j]=__half2float(dout[qi*D+col]);
                    qk=fmaf(x[j],y[j],qk);
                    dp=fmaf(g[j],__half2float(v[ki*D+col]),dp);
                }
            }
            float p=__expf(warp_add(qk)*scale-lse[qi]);
            float ds=p*(warp_add(dp)-delta[qi])*scale;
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
        if constexpr(Query) dq[(Size(b*heads+h)*nq+row)*D+col]=__float2half_rn(a[j]);
        else {
            dk[(kv0+row)*D+col]=__float2half_rn(a[j]);
            dv[(kv0+row)*D+col]=__float2half_rn(z[j]);
        }
    }
}
ENTRY void attn_delta(const H *out,const H *dout,float *delta,int rows,int d){
    int id=blockIdx.x*(blockDim.x/32)+threadIdx.x/32,lane=threadIdx.x%32;
    if (id>=rows) return;
    float sum=0.f;
    for(int i=lane;i<d;i+=32){
        Size off=Size(id)*d+i;
        sum=fmaf(__half2float(out[off]),__half2float(dout[off]),sum);
    }
    sum=warp_add(sum);
    if(!lane) delta[id]=sum;
}
#define BACK(D,N,Q) \
ENTRY void attn_##N##_##D(const H *q,const H *k,const H *v,const H *g,const float *l,const float *t, \
                           H *a,H *b,H *c,int nq,int nk,int h,int kv,int off,float scale){ \
    backward_core<D,Q>(q,k,v,g,l,t,a,b,c,nq,nk,h,kv,off,scale); \
}
#define BW(D) BACK(D,dq,true) BACK(D,dkv,false)
BW(32)
BW(64)
BW(80)
BW(96)
BW(128)

