// SPDX-License-Identifier: Apache-2.0
#include "pack.cuh"

ENTRY void swiglu(const H *a,const H *b,H *out,int n,int stride,int width) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n){
        Size offset=Size(i/width)*stride+i%width;
        float g=__half2float(a[offset]),u=__half2float(b[offset]);
        out[i]=__float2half_rn(silu_f32(g)*u);
    }
}

ENTRY void swiglu_grad(const H *a,const H *b,const H *grad,H *da,H *db,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n){
        float x=__half2float(a[i]),u=__half2float(b[i]),g=__half2float(grad[i]);
        float z=__expf(-fabsf(x)),sig=(x>=0.f ? 1.f : z)/(1.f+z);
        da[i]=__float2half_rn(g*u*sig*(1.f+x*(1.f-sig)));
        db[i]=__float2half_rn(g*x*sig);
    }
}

// Optionally add a residual and emit its rounded value alongside normalization.
ENTRY void norm_fused(const H *x,const H *res,const float *w,H *out,H *sum,int k,float eps){
    __shared__ float sh[8];
    int tx=threadIdx.x;
    Size start=Size(blockIdx.x)*k;
    float acc=0.f;
    for(int i=tx;i<k;i+=256) {
        int j=i; Size p=start+j;
        H v=x[p];
        if (res) {
            v=__hadd(v,res[p]);
            sum[p]=v;
        }
        float z=__half2float(v);
        acc=fmaf(z,z,acc);
    }
    float inv=rsqrtf(block_add(acc,sh)/k+eps);
    for(int i=tx;i<k;i+=256){
        float z=__half2float((res ? sum:x)[start+i]);
        out[start+i]=__float2half_rn(z*inv*w[i]);
    }
}

// Rotate a whole prompt, or append several proposed tokens to a live
// cache for verification. Only the query block uses relative indexing.
ENTRY void rope_prefill(const H* packed,const float *cs,H *q,H *k,H *v,
                        int m,int heads,int kv,int d,int capacity,const int* position) {
    int j=blockIdx.x, b=blockIdx.z, h=blockIdx.y, i=threadIdx.x;
    int start=position?position[b]:0;
    if(start<0 || start>=capacity-j){
        if(h<heads && i<d/2){
            Size id=((Size(b)*heads+h)*m+j)*d+i;
            q[id]=q[id+d/2]=__float2half_rn(0.f);
        }
        return;
    }
    int t=start+j;
    if(i>=d/2)return;
    Size off=(Size(b)*m+j)*((heads+2*kv)*d)+h*d+i;
    float a=__half2float(packed[off]),z=__half2float(packed[off+d/2]);
    float c=cs[Size(t)*d+i],s=cs[Size(t)*d+i+d/2];
    float u=a*c-z*s,r=a*s+z*c;
    if(h<heads){
        Size id=((Size(b)*heads+h)*m+j)*d+i;
        q[id]=__float2half_rn(u);q[id+d/2]=__float2half_rn(r);
    } else {
        Size id=((Size(b)*kv+h-heads)*capacity+t)*d+i;
        k[id]=__float2half_rn(u);k[id+d/2]=__float2half_rn(r);
        v[id]=packed[off+kv*d];v[id+d/2]=packed[off+kv*d+d/2];
    }
}

ENTRY void rope_step(const H *packed,const float *cs,const int *pos,H *q,H *k,H *v,
                      int heads,int kv,int d,int capacity) {
    int b=blockIdx.y, h=blockIdx.x, i=threadIdx.x, t=pos[b];
    if(i>=d/2)return;
    if(t<0 || t>=capacity){
        if(h<heads) {
            Size id=(Size(b)*heads+h)*d+i;
            q[id]=q[id+d/2]=__float2half_rn(0.f);
        }
        return;
    }
    Size off=Size(b)*((heads+2*kv)*d)+h*d+i;
    float a=__half2float(packed[off]),z=__half2float(packed[off+d/2]);
    float c=cs[Size(t)*d+i],s=cs[Size(t)*d+i+d/2];
    H l=__float2half_rn(a*c-z*s),r=__float2half_rn(a*s+z*c);
    if(h<heads) {
        Size id=(Size(b)*heads+h)*d+i;
        q[id]=l;q[id+d/2]=r;
    } else {
        Size id=((Size(b)*kv+h-heads)*capacity+t)*d+i;
        k[id]=l;k[id+d/2]=r;
        v[id]=packed[off+kv*d];v[id+d/2]=packed[off+kv*d+d/2];
    }
}

// Each CTA normalizes a single activation vector in shared memory, then
// computes pairs of projected rows. Pairing the split halves avoids an
// intermediate Q/K projection buffer and a second RoPE launch.
template<int F,int FV>
KD void qkv_step(const H *x, const float* norm_w,
            const Byte *wq,const void *tq,const Byte *wk,const void *tk,
            const Byte *wv,const void *tv,const float *bias,const float *cs,
            const int *pos,H *q,H *k,H *v,int heads,int kv,int d,int capacity,int width,float eps,
            H *normalized,float *sh) {
    const int b=blockIdx.y, tx=threadIdx.x, t=pos[b];
    const int pair=blockIdx.x*8+tx/32;
    if(t<0 || t>=capacity) {
        if(!(tx%32) && pair<heads*(d/2)){
            int j=(pair/(d/2))*d+pair%(d/2);
            q[Size(b)*heads*d+j]=q[Size(b)*heads*d+j+d/2]=__float2half_rn(0.f);
        }
        return;
    }
    float acc=0.f;
    for(int j=tx;j<width;j+=256){
        float y=__half2float(x[Size(b)*width+j]);
        acc=fmaf(y,y,acc);
    }
    float inv=rsqrtf(block_add(acc,sh)/width+eps);
    for(int j=tx;j<width;j+=256)
        normalized[j]=__float2half_rn(__half2float(x[Size(b)*width+j])*inv*norm_w[j]);
    __syncthreads();
    int h=pair/(d/2), i=pair%(d/2);
    if(h>=heads+2*kv) return;
    const int proj=(h<heads ? 0 : h<heads+kv ? 1 : 2);
    const int head=(proj==0 ? h : proj==1 ? h-heads : h-heads-kv);
    const int row=head*d+i;
    float l[1],r[1];
    if(proj==2) {
        gemv_row<FV,1>(wv,tv,normalized,row,width,l);
        gemv_row<FV,1>(wv,tv,normalized,row+d/2,width,r);
    } else {
        const Byte *w=proj?wk:wq;
        const void *table=proj?tk:tq;
        gemv_row<F,1>(w,table,normalized,row,width,l);
        gemv_row<F,1>(w,table,normalized,row+d/2,width,r);
    }
    if(tx%32)return;
    const int j=h*d+i;
    float a=__half2float(__float2half_rn(l[0]+(bias?bias[j]:0.f)));
    float z=__half2float(__float2half_rn(r[0]+(bias?bias[j+d/2]:0.f)));
    Size id=proj==0 ? Size(b)*heads*d+row : ((Size(b)*kv+head)*capacity+t)*d+i;
    if(proj==2) {
        v[id]=__float2half_rn(a);v[id+d/2]=__float2half_rn(z);
    } else {
        float c=cs[Size(t)*d+i],s=cs[Size(t)*d+i+d/2];
        H *dest=proj==0?q:k;
        dest[id]=__float2half_rn(a*c-z*s);dest[id+d/2]=__float2half_rn(a*s+z*c);
    }
}

#define QKV(F,V) ENTRY void qkv_##F##_##V(const H *x,const float *norm_w,const Byte *wq,const void *tq, \
    const Byte *wk,const void *tk,const Byte *wv,const void *tv,const float *bias,const float *cs,const int *pos, \
    H *q,H *k,H *v,int heads,int kv,int d,int capacity,int width,float eps){ \
    extern __shared__ __align__(16) H dynamic_x[]; __shared__ float sums[8]; \
    qkv_step<F,V>(x,norm_w,wq,tq,wk,tk,wv,tv,bias,cs,pos,q,k,v,heads,kv,d,capacity,width,eps,dynamic_x,sums); \
}
QKV(4,4)
QKV(5,5)
QKV(5,8)
QKV(6,6)
QKV(8,8)
QKV(41,41)
QKV(44,44)
QKV(41,61)
QKV(61,61)
QKV(42,42)
QKV(42,62)
QKV(62,62)


QKV(43,43)
QKV(43,62)

// Qwen3 normalizes each Q and K head before rotary encoding. A warp
// handles both halves of a head, including uneven tails. Reuse the
// register values after reducing squares so there is no normalized QK
// buffer. V bypasses both normalization and rotation.
ENTRY void rope_norm(const H* packed,const float* cs,H *q,H *k,H *v,int m,
                     int heads,int kv,int d,int capacity,const int* pos,
                     const float* qweight,const float* kweight,float eps) {
    int lane=threadIdx.x, b=blockIdx.z, h=blockIdx.y, j=blockIdx.x;
    int start=pos?pos[b]:0;
    int half_d=d/2;
    Size qi=((Size(b)*heads+h)*m+j)*d;
    if(start<0 || start>=capacity-j){
        if(h<heads)for(int i=lane;i<d;i+=32)q[qi+i]=__float2half_rn(0.f);
        return;
    }
    int t=start+j;
    const H* src=packed+(Size(b)*m+j)*((heads+2*kv)*d)+h*d;
    const float* weight=h<heads?qweight:kweight;
    float a[4]={},z[4]={},ss=0.f;
    #pragma unroll
    for(int u=0;u<4;u++){
        int i=lane+u*32;
        if(i<half_d){
            a[u]=__half2float(src[i]); z[u]=__half2float(src[i+half_d]);
            ss=fmaf(a[u],a[u],fmaf(z[u],z[u],ss));
        }
    }
    float scale=rsqrtf(warp_add(ss)/d+eps);
    Size ki=h<heads?0:((Size(b)*kv+h-heads)*capacity+t)*d;
    H* out=h<heads?q+qi:k+ki;
    #pragma unroll
    for(int u=0;u<4;u++){
        int i=lane+u*32;
        if(i<half_d){
            float left=__half2float(__float2half_rn(a[u]*scale*weight[i]));
            float right=__half2float(__float2half_rn(z[u]*scale*weight[i+half_d]));
            float c=cs[Size(t)*d+i],s=cs[Size(t)*d+i+half_d];
            out[i]=__float2half_rn(left*c-right*s);
            out[i+half_d]=__float2half_rn(left*s+right*c);
            if(h>=heads){
                v[ki+i]=src[kv*d+i]; v[ki+i+half_d]=src[kv*d+i+half_d];
            }
        }
    }
}

// Keep several values per thread in registers for small row counts.
// 32 warps form one block and the whole row fits without a second read.
ENTRY void norm_registers(const H *x,const H *res,const float* w,H* out,H* sum,int k,float eps){
    constexpr int T=1024;
    __shared__ float sh[32];
    const int tx=threadIdx.x;
    Size start=Size(blockIdx.x)*k;
    float acc=0.f,z[4096/T];
    #pragma unroll
    for(int j=0;j<4096/T;j++){
        int i=tx+T*j;
        z[j]=0.f;
        if(i<k){
            H v=x[start+i];
            if(res) {
                v=__hadd(v,res[start+i]);
                sum[start+i]=v;
            }
            z[j]=__half2float(v);
            acc=fmaf(z[j],z[j],acc);
        }
    }
    float inv=rsqrtf(block_add(acc,sh)/k+eps);
    #pragma unroll
    for(int j=0;j<4096/T;j++){
        int i=tx+T*j;
        if(i<k)out[start+i]=__float2half_rn(z[j]*inv*w[i]);
    }
}
