// SPDX-License-Identifier: Apache-2.0
// One warp per row. Header-free for offline compilation with old NVRTC.
// The scalar branch is used only by the host reference checks.
typedef unsigned char Byte;
typedef unsigned long long Index;
#ifdef KUDA_SCALAR_TEST
#include <cmath>
#include <cstring>
#define INLINE inline
#define ENTRY extern "C"
#define ROWS(i, n) for (int i = 0; i < (n); ++i)
#define ITEMS(i, n) ROWS(i, n)
enum { W = 1, lane = 0 };
INLINE float sum_warp(float x) { return x; }
INLINE float from_half(unsigned short bits) {
    _Float16 x;
    std::memcpy(&x, &bits, 2);
    return float(x);
}
INLINE float from_uint(unsigned bits) {
    float x;
    std::memcpy(&x, &bits, 4);
    return x;
}
INLINE unsigned to_uint(float x) {
    unsigned bits;
    std::memcpy(&bits, &x, 4);
    return bits;
}
#else
#define INLINE __device__ __forceinline__
#define ENTRY extern "C" __global__
#define ROWS(i, n) for (int i = int(blockIdx.x * blockDim.x + threadIdx.x) / W; i < (n); i += int(blockDim.x * gridDim.x) / W)
#define ITEMS(i, n) for (int i = int(blockIdx.x * blockDim.x + threadIdx.x); i < (n); i += int(blockDim.x * gridDim.x))
enum { W = 32 };
#define lane (int(threadIdx.x) & 31)
INLINE float sum_warp(float x) {
    #pragma unroll
    for (int mask = 16; mask; mask >>= 1)
        x += __shfl_xor_sync(0xffffffffu, x, mask);
    return x;
}
INLINE float from_half(unsigned short bits) {
    float x;
    asm("cvt.f32.f16 %0, %1;" : "=f"(x) : "h"(bits));
    return x;
}
INLINE float from_uint(unsigned bits) { return __uint_as_float(bits); }
INLINE unsigned to_uint(float x) { return __float_as_uint(x); }
#endif

INLINE unsigned short u16(const Byte *p) {
    return (unsigned short)(unsigned(p[0]) | (unsigned(p[1]) << 8));
}
INLINE float unpack(const Byte *w, int kind, Index i) {
    if (kind == 0) return reinterpret_cast<const float*>(w)[i];
    if (kind == 1) return from_half(u16(w + 2*i));
    if (kind == 30) return from_uint(unsigned(u16(w + 2*i)) << 16);
    if (kind == 8) {
        const Byte *p = w + 34*(i/32);
        return from_half(u16(p)) * int((signed char)p[2+(i&31)]);
    }
    if (kind == 2) {
        const Byte *p = w + 18*(i/32);
        int q = (p[2+(i&15)] >> (int((i>>4)&1)*4)) & 15;
        return from_half(u16(p)) * (q-8);
    }
    int j = int(i&255);
    if (kind == 12) {
        const Byte *p = w + 144*(i/256);
        const Byte *s = p+4;
        int g = j/32;
        unsigned sc = g < 4 ? s[g]&63 : (s[g+4]&15)|((s[g-4]>>6)<<4);
        unsigned mn = g < 4 ? s[g+4]&63 : (s[g+4]>>4)|((s[g]>>6)<<4);
        int q = (p[16+(j/64)*32+(j&31)] >> ((g&1)*4)) & 15;
        return from_half(u16(p)) * float(sc*q) - from_half(u16(p+2))*mn;
    }
    // The host checks the format before upload. The last case is Q6_K.
    const Byte *p = w + 210*(i/256);
    int lo = (p[(j/128)*64+(j&63)] >> (((j/64)&1)*4)) & 15;
    int hi = (p[128+(j/128)*32+(j&31)] >> (((j/32)&3)*2)) & 3;
    int scale = int((signed char)p[192+j/16]);
    return from_half(u16(p+208)) * float(scale * ((lo|(hi<<4))-32));
}

ENTRY void kp_bf16(const float *x, unsigned short *bits, int n) {
    ITEMS(i, n) {
        unsigned u = to_uint(x[i]);
        // Round to nearest even. Keep NaNs distinct from infinities.
        unsigned t = ((u&0x7fffffffu)>0x7f800000u)
            ? ((u>>16) | 0x40u) : ((u+0x7fffu+((u>>16)&1))>>16);
        bits[i] = (unsigned short)t;
    }
}

ENTRY void kp_gather(const Byte *w, float *out, int kind, int row, int width) {
    ITEMS(i, width) out[i] = unpack(w, kind, Index(row)*width+i);
}

ENTRY void kp_gemv(const Byte *w, const float *x, const float *bias, float *out,
                   int kind, int n, int k, int residual) {
    ROWS(row, n) {
        float acc = 0.f;
        for (int col=lane; col<k; col+=W)
            acc = fmaf(x[col], unpack(w, kind, Index(row)*k+col), acc);
        acc = sum_warp(acc);
        if (lane == 0) {
            if (bias) acc += bias[row];
            if (residual) acc += out[row];
            out[row] = acc;
        }
    }
}

ENTRY void kp_rms(const float *x, const float *weight, float *y, int rows, int d, float eps) {
    ROWS(r, rows) {
        float norm = 0.f;
        for (int i=lane; i<d; i+=W) {
            float v = x[r*d+i];
            norm = fmaf(v, v, norm);
        }
        float inv = 1.f / sqrtf(sum_warp(norm) / d + eps);
        for (int i=lane; i<d; i+=W) y[r*d+i] = x[r*d+i] * inv * weight[i];
    }
}

ENTRY void kp_swiglu(float *gate, const float *up, int n) {
    ITEMS(i, n) {
        float v = gate[i];
        gate[i] = (v / (1.f+expf(-v))) * up[i];
    }
}

ENTRY void kp_rope(float *q, const float *k, const float *v, float *keys, float *values,
                   int pos, int h, int g, int d, float theta, int paired) {
    ITEMS(i, (h+g)*(d/2)) {
        int head = i/(d/2), t = i%(d/2);
        int a = paired ? 2*t : t;
        int b = paired ? a+1 : t+d/2;
        float rad = pos * powf(theta, -2.f*t/d);
        float c = cosf(rad), s = sinf(rad);
        if (head<h) {
            float *p = q+head*d;
            float x = p[a], y = p[b];
            p[a] = x*c-y*s;
            p[b] = x*s+y*c;
        } else {
            int base = (head-h)*d;
            Index dest = Index(pos)*g*d+base;
            float x = k[base+a], y = k[base+b];
            keys[dest+a] = x*c-y*s;
            keys[dest+b] = x*s+y*c;
            values[dest+a] = v[base+a];
            values[dest+b] = v[base+b];
        }
    }
}

// Queries in THD order, one request. Optional logical-to-physical page map.
// All lanes visit the same keys. No score matrix, no Tensor Core instructions.
ENTRY void kp_attention(const float *q, const float *k, const float *v,
                        const int *table, float *out, float *lse,
                        int m, int length, int h, int g, int d,
                        int page, int causal, float scale) {
    ROWS(row, m*h) {
        int group = (row%h)/(h/g);
        int end = causal ? length-m+(row/h)+1 : length;
        float total = 0.f, biggest = 0.f;
        float acc[128/W] = {};
        for (int t=0; t<end; ++t) {
            Index token = table ? Index(table[t/page])*page + t%page : Index(t);
            Index start = (token*g+group)*d;
            float dot = 0.f;
            for (int j=lane; j<d; j+=W)
                dot = fmaf(q[Index(row)*d+j], k[start+j], dot);
            float score = sum_warp(dot)*scale;
            float top = t ? fmaxf(biggest,score) : score;
            float keep = t ? expf(biggest-top) : 0.f;
            float p = expf(score-top);
            total = total*keep+p;
            biggest = top;
            for (int j=lane; j<d; j+=W)
                acc[j/W] = fmaf(p, v[start+j], acc[j/W]*keep);
        }
        for (int j=lane; j<d; j+=W)
            out[Index(row)*d+j] = end>0 ? acc[j/W]/total : 0.f;
        if (lane==0 && lse)
            lse[row] = end>0 ? biggest+logf(total) : from_uint(0xff800000u);
    }
}
