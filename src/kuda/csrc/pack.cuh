// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "base.cuh"

// Five bits per code with one scale per 32 weights. A row of 32n codes
// occupies 20n bytes. An odd n guarantees only four-byte alignment, so
// read and write the low plane as uint32 rather than assuming uint2 alignment.
// Each byte of the high plane contains the high bits of eight even or odd codes.
KD void store5(Byte* row, int k, int g, unsigned a, unsigned b, unsigned high) {
    unsigned *lo=reinterpret_cast<unsigned*>(row)+2*g;
    lo[0]=a; lo[1]=b;
    reinterpret_cast<unsigned short*>(row+k/2)[g]=(high&255u)|((high>>8)&0xff00u);
}

// A lane decodes sixteen contiguous weights. In a 32-bit word the two
// halves hold even and odd components. Q6 appends a separate 2-bit plane.
// The half mantissa trick encodes both components as 1024+q in one word.
// Formats 41 and 61 keep the FP32 group coefficients of Q4_K and Q6_K.
KD float2 q4_affine(const void* table,Size index,int g) {
        // Q4_K. Six-bit scale and minimum per 32 weights. The top two
        // bits of each scale byte carry the two high bits of its minimum.
        uint4 block=static_cast<const uint4*>(table)[index/16];
        unsigned u=((g&8) ? block.z : block.y)>>((g&6)*4);
        unsigned sc=u&63, mn=((u&192)>>2)|((block.w>>((g&14)*2))&15);
        float2 d=__half22float2(as_h2(block.x));
        return make_float2(d.x*sc,-d.y*mn);
}

template<int F> KD void decode16(const Byte* __restrict__ data, const void* __restrict__ table,
                                 Size row, int k, int g, H16& result) {
    constexpr int Bits = (F==41 || F==42 || F==44) ? 4 : F==52 ? 5 : (F==61 || F==62) ? 6 : F;
    constexpr unsigned center = (F==41 || F==42 || F==44 || F==52) ? 0 : 1u << (Bits-1);
    constexpr unsigned base = 0x64006400u;
    const Byte *p = data + row*(Size(k)*Bits/8);
    const Size index = row*(k/16)+g;
    uint4 val;
    if constexpr (Bits==8) {
        val = reinterpret_cast<const uint4*>(p)[g];
    } else if constexpr (Bits==5) {
        const unsigned *lo=reinterpret_cast<const unsigned*>(p)+2*g;
        const unsigned high=reinterpret_cast<const unsigned short*>(p+k/2)[g];
        val.x=lo[0]; val.y=lo[1]; val.z=(high&255u)|((high&0xff00u)<<8);
    } else {
        uint2 lo = reinterpret_cast<const uint2*>(p)[g];
        val.x=lo.x; val.y=lo.y;
        if constexpr (Bits==6) val.z=reinterpret_cast<const unsigned*>(p+k/2)[g];
    }
    H2 scale;
    float a=0.f,b=0.f;
    if constexpr (F==42 || F==52) {
        float2 pair=q4_affine(table,index,g);
        a=pair.x; b=pair.y;
    } else if constexpr (F==62) {
        // Q6_K. One signed coefficient per group and one binary16 base
        // per block of 256, in separate planes within each row.
        const signed char *m=static_cast<const signed char*>(table)+row*(Size(k)/256*18);
        float d=__half2float(reinterpret_cast<const H*>(m+k/16)[g/16]);
        a=d*int(m[g]);
    } else if constexpr (F==41 || F==44) {
        float2 ab=static_cast<const float2*>(table)[index/(F==44 ? 8 : 2)];
        a=ab.x; b=ab.y;
    } else if constexpr (F==61) {
        a=static_cast<const float*>(table)[index];
    } else {
        scale=__half2half2(static_cast<const H*>(table)[Bits==6 ? index : index/2]);
    }
    #pragma unroll
    for (int i=0;i<8;i++) {
        unsigned u;
        if constexpr (Bits==8) {
            unsigned word = i<2 ? val.x : i<4 ? val.y : i<6 ? val.z : val.w;
            u=(word>>(8*(i&1))) & 0x00ff00ffu;
        } else {
            unsigned word = i<4 ? val.x : val.y;
            u=(word>>(4*(i&3))) & 0x000f000fu;
            if constexpr (Bits==5) u |= ((val.z>>i)&0x00010001u)<<4;
            if constexpr (Bits==6) u |= ((val.z>>(2*i)) & 0x00030003u)<<4;
        }
        H2 quant = __hsub2(as_h2(base|u),as_h2(base+(center*0x00010001u)));
        if constexpr (F>=40) {
            float2 v=__half22float2(quant);
            // Q6_K has no offset. Adding +0 loses the sign of exact -0.
            if constexpr (Bits==6)
                result.v[i]=__floats2half2_rn(v.x*a, v.y*a);
            else
                result.v[i]=__floats2half2_rn(v.x*a+b, v.y*a+b);
        } else {
            result.v[i]=__hmul2(quant,scale);
        }
    }
}

template<int F, int B> KD void gemv_row(const Byte* __restrict__ w, const void* table,
                    const H* __restrict__ input, int row,int k,float (&sum)[B]) {
    int lane=threadIdx.x&31;
    #pragma unroll
    for (int b=0;b<B;b++) sum[b]=0.f;
    for (int g=lane;g<k/16;g+=32) {
        if constexpr(F==43 || F==44) {
            // The same Q4_K bits as 42. Expand directly to FP32 and use
            // the unrounded weight in the dot product. This avoids an
            // FP32 -> FP16 -> FP32 conversion per weight in narrow GEMV.
            Size idx=Size(row)*(k/16)+g;
            uint2 bits=reinterpret_cast<const uint2*>(w)[idx];
            float2 coeff;
            if constexpr(F==43) coeff=q4_affine(table,idx,g);
            else coeff=static_cast<const float2*>(table)[idx/8];
            #pragma unroll
            for(int b=0;b<B;b++) {
                H16 x;
                x.load(input+Size(b)*k+g*16);
                float v[4]={};
                #pragma unroll
                for(int i=0;i<8;i++){
                    unsigned word=(i<4?bits.x:bits.y)>>((i&3)*4);
                    float2 f=__half22float2(x.v[i]);
                    float a=fmaf(float(word&15),coeff.x,coeff.y);
                    float c=fmaf(float((word>>16)&15),coeff.x,coeff.y);
                    v[(i&1)*2]+=a*f.x;
                    v[(i&1)*2+1]+=c*f.y;
                }
                sum[b]+=(v[0]+v[1])+(v[2]+v[3]);
            }
        } else {
            H16 weight;
            decode16<F>(w,table,row,k,g,weight);
            #pragma unroll
            for (int b=0;b<B;b++) {
                H16 x;
                x.load(input+Size(b)*k+g*16);
                sum[b]+=dot16(x,weight);
            }
        }
    }
    #pragma unroll
    for (int b=0;b<B;b++) {
        #pragma unroll
        for (int d=16;d;d>>=1) sum[b]+=__shfl_down_sync(0xffffffffu,sum[b],d);
    }
}
