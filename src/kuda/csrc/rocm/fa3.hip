// SPDX-License-Identifier: Apache-2.0
// Appended after the shared FA3 row, split-merge and backward definitions.
namespace {
template<int C, class T>
KD void unpack_cache(const T* ptr, float (&values)[C]) {
    #pragma unroll
    for (int i=0; i<C; ++i) values[i] = real(ptr[i]);
}
}

// One wave32 computes a 16-query tile, with transposed QK and PV.
// Lanes j and j+16 own the even and odd keys of query j. Both lanes
// keep the same FP32 normalizer and exchange only rounded probabilities.
namespace {
using Acc = float __attribute__((ext_vector_type(8)));
using Halfs = _Float16 __attribute__((ext_vector_type(16)));
using Brain = short __attribute__((ext_vector_type(16)));

template<class T> struct Input;
template<> struct Input<H> {
    using Row = Halfs;
    KD static Acc mma(Row a, Row b, Acc c) {
        return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
    }
};
template<> struct Input<BF> {
    using Row = Brain;
    KD static Acc mma(Row a, Row b, Acc c) {
        return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
    }
};

template<class T>
KD typename Input<T>::Row load16(const T *p) {
    typename Input<T>::Row row;
    __builtin_memcpy(&row, p, sizeof(row));
    return row;
}

template<class T, int D>
KD void rdna_tile(const T *q, const T *k, const T *v, T *out, float *lse,
                  int m, int n, int h, int g, int total, float scale, Mask mask,
                  Cache pages) {
    union Transpose {
        unsigned kv[8][D+4];
        T output[16][D+4];
    };
    __shared__ Transpose shared;
    auto &stored = shared.kv;
    using Tile = Input<T>;
    using Row = typename Tile::Row;
    constexpr int Chunks = D/16;
    const int lane = threadIdx.x, col = lane & 15, odd = lane >> 4;
    const int b = blockIdx.z, head = blockIdx.y, t0 = blockIdx.x*16;
    const int group = head/(h/g);
    const int first = pages.starts ? pages.starts[b] : b*m;
    const int end = pages.starts ? pages.starts[b+1] : first+m;
    const int nk = pages.lengths ? pages.lengths[b] : n;
    if (first<0 || end<=first || end>total || end-first>m || nk<0 ||
        (pages.table && (I64(nk)>I64(pages.width)*pages.size || pages.size%16))) return;
    const int nq = end-first;
    if (t0>=nq) return;
    const Size base = Size(first+t0)*h+head;
    const int qrow = min(col, nq-t0-1);
    Row query[Chunks];
    Acc acc[Chunks] = {};
    #pragma unroll
    for (int j=0; j<Chunks; ++j)
        query[j] = load16(q+(base+Size(qrow)*h)*D+j*16);

    int lo, hi, min_k, max_k, unused;
    mask.range(t0,nq,nk,min_k,unused);
    mask.range(min(t0+15,nq-1),nq,nk,unused,max_k);
    mask.range(t0+qrow,nq,nk,lo,hi);
    float peak = -CUDART_INF_F, den = 0.f;
    for (I64 pos=I64(min_k/16)*16; pos<max_k; pos+=16) {
        int t = int(pos);
        Size kb, vb, ks, vs;
        if (pages.table) {
            int page = pages.table[Size(b)*pages.width+t/pages.size];
            if (unsigned(page)>=unsigned(pages.blocks)) continue;
            kb = Size(page)*pages.kb+Size(t%pages.size)*pages.kt+Size(group)*pages.kh;
            vb = Size(page)*pages.vb+Size(t%pages.size)*pages.vt+Size(group)*pages.vh;
            ks = pages.kt;
            vs = pages.vt;
        } else {
            kb = vb = ((Size(b)*nk+t)*g+group)*D;
            ks = vs = Size(g)*D;
        }
        Acc dot = {};
        int valid = min(16,nk-t);
        #pragma unroll
        for (int j=0; j<Chunks; ++j) {
            Row key = load16(k+kb+min(col,valid-1)*ks+j*16);
            dot = Tile::mma(key,query[j],dot);
        }
        #pragma unroll
        for (int j=0; j<Chunks; j+=2) {
            int pair = lane/4, chan = j*16 + (lane%4)*8;
            T a[8], b[8];
            __builtin_memcpy(a,v+vb+min(2*pair,valid-1)*vs+chan,sizeof(a));
            __builtin_memcpy(b,v+vb+min(2*pair+1,valid-1)*vs+chan,sizeof(b));
            unsigned packed[8];
            #pragma unroll
            for (int i=0; i<8; ++i) {
                T two[] = {a[i], b[i]};
                packed[i] = __builtin_bit_cast(unsigned,two);
            }
            __builtin_memcpy(&stored[pair][chan],packed,sizeof(packed));
        }
        float top = peak;
        #pragma unroll
        for (int u=0; u<8; ++u) {
            const int key = t+2*u+odd;
            dot[u] = (key>=lo && key<hi) ? mask.score(dot[u]*scale) : -CUDART_INF_F;
            top = fmaxf(top,dot[u]);
        }
        top = fmaxf(top,__shfl_xor_sync(0xffffffffULL,top,16));
        float pivot = top == -CUDART_INF_F ? 0.f : top;
        float alpha = __expf(peak-pivot), sum = 0.f;
        T local[8];
        #pragma unroll
        for (int u=0; u<8; ++u) {
            float w = __expf(dot[u]-pivot);
            local[u] = cast<T>(w);
            sum += w;
        }
        den = fmaf(den,alpha,sum+__shfl_xor_sync(0xffffffffULL,sum,16));
        peak = top;
        unsigned other[4];
        #pragma unroll
        for (int u=0; u<4; ++u) {
            unsigned bits;
            __builtin_memcpy(&bits,&local[u*2],sizeof(bits));
            other[u] = __shfl_xor_sync(0xffffffffULL,bits,16);
        }
        T remote[8], weights[16];
        __builtin_memcpy(remote,other,sizeof(other));
        #pragma unroll
        for (int i=0; i<8; ++i) {
            weights[i*2] = odd ? remote[i] : local[i];
            weights[i*2+1] = odd ? local[i] : remote[i];
        }
        Row p = __builtin_bit_cast(Row,weights);
        __syncthreads();
        #pragma unroll
        for (int j=0; j<Chunks; ++j) {
            unsigned values[8];
            #pragma unroll
            for (int i=0; i<8; ++i)
                values[i] = stored[i][j*16+col];
            Row value = __builtin_bit_cast(Row,values);
            acc[j] = Tile::mma(value,p,acc[j]*alpha);
        }
        __syncthreads();
    }
    if (t0+col<nq) {
        Size row = base+Size(col)*h;
        float inv = den>0.f ? 1.f/den : 0.f;
        #pragma unroll
        for (int j=0; j<Chunks; ++j) {
            #pragma unroll
            for (int u=0; u<8; ++u)
                shared.output[col][j*16+2*u+odd] = cast<T>(acc[j][u]*inv);
        }
        if (lse && !odd) lse[row] = den>0.f ? peak+logf(den) : -CUDART_INF_F;
    }
    __syncthreads();
    if (t0+col<nq) {
        Size row = base+Size(col)*h;
        #pragma unroll
        for (int j=0; j<Chunks; j+=2) {
            auto segment = (j+odd)*16;
            __builtin_memcpy(out+row*D+segment,&shared.output[col][segment],sizeof(Row));
        }
    }
}
}

#define RDNA_ATTENTION(TAG,T,D) \
ENTRY __launch_bounds__(32) void fa3_rdna_##TAG##_##D(const T* q,const T* k,const T* v,T* out,float* lse, \
              int m,int n,int h,int g,int total,float scale,MASK_ARGS, \
              const int* table,const int* starts,const int* lengths, \
              int width,int size,int blocks,int kb,int kt,int kh,int vb,int vt,int vh) { \
    rdna_tile<T,D>(q,k,v,out,lse,m,n,h,g,total,scale,MASK, \
                    Cache{table,starts,lengths,nullptr,width,size,blocks,kb,kt,kh,vb,vt,vh}); \
}
#define RDNA_PAIR(D) RDNA_ATTENTION(f16,H,D) RDNA_ATTENTION(b16,BF,D)
RDNA_PAIR(64)
RDNA_PAIR(128)

// An invalid visible page invalidates every split. The scheduler may already
// have reclaimed earlier pages outside the sliding window. Compute the union
// of visible ranges in logical coordinates before adding physical padding.
ENTRY void fa3_page_lengths(const int *table, const int *counts, const int *pads,
                            const int *starts, int *checked, int width, int size,
                            int blocks, int bound, int total, MASK_ARGS) {
    int b = blockIdx.x, n = counts[b], pad = pads ? pads[b] : 0;
    int first = starts[b], last = starts[b+1];
    bool bad = pad<0 || n<pad || n>width*size || first<0 || last<first ||
               last>total || I64(last)-first>bound;
    if (!bad && pad<n && first<last) {
        int lo,hi,unused,nq=last-first;
        Mask mask=MASK;
        mask.range(0,nq,n-pad,lo,unused);
        mask.range(nq-1,nq,n-pad,unused,hi);
        if (lo<hi) {
            unsigned end = unsigned(pad+hi-1)/size+1;
            for (unsigned j=unsigned(pad+lo)/size+threadIdx.x; j<end; j+=blockDim.x)
                bad |= unsigned(table[Size(b)*width+j]) >= unsigned(blocks);
        }
    }
    int fail = __syncthreads_or(bad);
    if (!threadIdx.x) checked[b] = fail ? 0 : n;
}
