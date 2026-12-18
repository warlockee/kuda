// SPDX-License-Identifier: Apache-2.0
// Convert the GGML block layout directly to the KUDA lane layout on GPU.
// No dense matrix, no re-quantization. K-block factors can be kept compact.
#include "pack.cuh"

KD float fp16_le(const Byte *p) {
    return __half2float(__ushort_as_half(unsigned(p[0])|(unsigned(p[1])<<8)));
}

template<int F>
KD void convert_block(const Byte *raw,Byte *dst,void *meta,int n,int k) {
    constexpr int bits=(F==41 || F==42) ? 4 : F==52 ? 5 : (F==61 || F==62) ? 6 : F;
    constexpr int elems=F>=40 ? 256 : 32;
    constexpr int bytes=(F==41 || F==42) ? 144 : F==52 ? 176 : (F==61 || F==62) ? 210 : F==4 ? 18 : F==5 ? 22 : 34;
    Size idx=Size(blockIdx.x)*blockDim.x+threadIdx.x;
    if(idx>=Size(n)*(k/16)) return;
    int row=idx/(k/16),group=idx%(k/16);
    int start=idx%(elems/16)*16;
    const Byte *p=raw+(idx/(elems/16))*bytes;
    Byte *r=dst+Size(row)*(Size(k)*bits/8);
    if constexpr(F==42 || F==52) {
        if(!start){
            uint4 x=make_uint4(0,0,0,0);
            x.x=unsigned(p[0])|(unsigned(p[1])<<8)|(unsigned(p[2])<<16)|(unsigned(p[3])<<24);
            const Byte *s=p+4;
            #pragma unroll
            for(int g=0;g<8;g++){
                unsigned sc=g<4 ? s[g]&63 : ((s[g+4]&15)|((s[g-4]>>6)<<4));
                unsigned mn=g<4 ? s[g+4]&63 : ((s[g+4]>>4)|((s[g]>>6)<<4));
                unsigned val=(sc|((mn&48)<<2))<<((g&3)*8);
                if(g<4)x.y|=val; else x.z|=val;
                x.w|=(mn&15)<<(4*g);
            }
            static_cast<uint4*>(meta)[idx/16]=x;
        }
    } else if constexpr(F==62) {
        Byte* dest=static_cast<Byte*>(meta)+Size(row)*(k/256)*18;
        dest[group]=p[192+start/16];
        if(!start) {
            dest[k/16+2*(group/16)]=p[208];
            dest[k/16+2*(group/16)+1]=p[209];
        }
    } else if constexpr(F==41) {
        if (!(start&16)) {
            int g=start/32;
            const Byte* s=p+4;
            unsigned sc=g<4 ? s[g]&63 : ((s[g+4]&15)|((s[g-4]>>6)<<4));
            unsigned mn=g<4 ? s[g+4]&63 : ((s[g+4]>>4)|((s[g]>>6)<<4));
            static_cast<float2*>(meta)[idx/2]=make_float2(fp16_le(p)*sc,-fp16_le(p+2)*mn);
        }
    } else if constexpr(F==61) {
        static_cast<float*>(meta)[idx]=fp16_le(p+208)*int(reinterpret_cast<const signed char*>(p+192)[start/16]);
    } else if (!start) {
        static_cast<H*>(meta)[idx/2]=__float2half_rn(fp16_le(p));
    }
    unsigned vals[4]={},hi=0;
    #pragma unroll
    for (int i=0;i<16;i++){
        int j=start+i;
        unsigned q;
        if constexpr (F==41 || F==42) {
            q=(p[16+32*(j/64)+j%32]>>((j/32%2)*4))&15u;
        } else if constexpr (F==52) {
            // Q5_K shares Q4_K's affine header. Byte j%32 contains one
            // high bit from each of the eight groups of 32 values.
            unsigned lo=(p[48+32*(j/64)+j%32]>>((j/32%2)*4))&15u;
            q=lo|(((p[16+j%32]>>(j/32))&1u)<<4);
        } else if constexpr (F==61 || F==62) {
            unsigned ql=(p[(j/128)*64+j%64]>>((j/64%2)*4))&15u;
            unsigned qh=(p[128+(j/128)*32+j%32]>>((j/32%4)*2))&3u;
            q=ql|(qh<<4);
        } else if constexpr(F==4) {
            q=(p[2+j%16]>>(4*(j/16)))&15u;
        } else if constexpr(F==5) {
            // GGML Q5_0 stores one FP16 scale, 4 high-bit bytes, then 16
            // pairs of nibbles. Preserve the signed code shifted by 16.
            q=((p[6+j%16]>>(4*(j/16)))&15u)|(((p[2+j/8]>>(j%8))&1u)<<4);
        } else {
            q=unsigned(p[2+j])^128u;
        }
        int pos=(i%2)*16;
        if constexpr(bits==8) vals[i/4]|=q<<(pos+(i/2%2)*8);
        else{
            vals[i/8]|=(q&15u)<<(pos+(i/2%4)*4);
            if constexpr(bits==5) hi|=(q>>4)<<(pos+i/2);
            if constexpr(bits==6) hi|=(q>>4)<<(pos+(i/2)*2);
        }
    }
    if constexpr(bits==8) reinterpret_cast<uint4*>(r)[group]=make_uint4(vals[0],vals[1],vals[2],vals[3]);
    else if constexpr(bits==5) store5(r,k,group,vals[0],vals[1],hi);
    else {
        reinterpret_cast<uint2*>(r)[group]=make_uint2(vals[0],vals[1]);
        if constexpr(bits==6) reinterpret_cast<unsigned*>(r+k/2)[group]=hi;
    }
}
#define CONVERT(F) ENTRY void gguf_##F(const Byte *src,Byte *dst,void *meta,int n,int k) {convert_block<F>(src,dst,meta,n,k);}
CONVERT(42)
CONVERT(52)
CONVERT(62)
CONVERT(41)
CONVERT(61)
CONVERT(4)
CONVERT(5)
CONVERT(8)
