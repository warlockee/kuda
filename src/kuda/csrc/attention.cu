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
template<int D> KD void decode(const H* q,const H* k,const H* v,const int *pos,
                    H *out,int heads,int kvheads,int capacity,float scale,
                    float (&partial)[8][D+2]) {
    int tid=threadIdx.x,lane=tid&31,warp=tid>>5, b=blockIdx.y,h=blockIdx.x;
    int last=pos[b];
    Size out_base=Size(b*heads+h)*D;
    Size cache=Size(b*kvheads+h/(heads/kvheads))*capacity*D;
    if(last<0 || last>=capacity){
        if(tid<D)out[out_base+tid]=__float2half_rn(0.f);
        return;
    }
    constexpr int R=(D+31)/32;
    float sums[R]={},qr[R];
    #pragma unroll
    for(int j=0;j<R;j++) qr[j]=lane+32*j<D ? __half2float(q[out_base+lane+32*j]) : 0.f;
    float maximum=-CUDART_INF_F,den=0.f;
    for(int idx=warp;idx<=last;idx+=8) {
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
        out[out_base+tid]=__float2half_rn(num/total);
    }
}

#define ATTENTION(D) \
ENTRY void attn_##D(const H* q,const H* k,const H* v,H* out,float* lse,int nq,int nk,int h,int kv,int offset,float scale){ \
    __shared__ __align__(32) AttentionTile<D> tile; attention<D>(q,k,v,out,lse,nq,nk,h,kv,offset,scale,tile); \
} \
ENTRY void decode_##D(const H* q,const H* k,const H* v,const int* pos,H* out,int h,int kv,int n,float scale){ \
    __shared__ float part[8][D+2];decode<D>(q,k,v,pos,out,h,kv,n,scale,part); \
}
ATTENTION(32)
ATTENTION(64)
ATTENTION(80)
ATTENTION(96)
ATTENTION(128)

