/* Standalone GGUF decoder for tests. The GGML block layouts are documented
 * in llama.cpp ggml/src/ggml-common.h. No production decoder is included. */
#ifndef PACKED_REF_H
#define PACKED_REF_H

#include <math.h>
#include <stddef.h>
#include <stdint.h>

enum { REF_Q8_0 = 8, REF_Q5_K = 13 };

static inline int ref_block_width(int type) { return type == REF_Q8_0 ? 32 : 256; }
static inline int ref_block_bytes(int type) { return type == REF_Q8_0 ? 34 : 176; }

static inline float ref_half(const uint8_t *p)
{
    int sign = p[1] & 128;
    int exp = (p[1] / 4) & 31;
    int fraction = (p[1] & 3) * 256 + p[0];
    float value = exp == 31 ? (fraction ? NAN : INFINITY) :
        (exp ? ldexpf(1024 + fraction, exp - 25) : ldexpf(fraction, -24));
    return sign ? -value : value;
}

static inline void ref_unpack(int type, const uint8_t *p, float *out)
{
    float d = ref_half(p);
    if (type == REF_Q8_0) {
        for (int i = 0; i < 32; i++) {
            int code = p[2 + i];
            out[i] = d * (code < 128 ? code : code - 256);
        }
        return;
    }
    float dmin = ref_half(p + 2);
    int scale[8], min[8];
    /* Four pairs of low-six-bit fields, followed by four bytes holding
     * nibbles. The high two bits of the first eight bytes complete them. */
    for (int i = 0; i < 4; i++) {
        unsigned a = p[4 + i], b = p[8 + i], c = p[12 + i];
        scale[i] = a % 64;
        min[i] = b % 64;
        scale[i + 4] = (a / 64) * 16 + c % 16;
        min[i + 4] = (b / 64) * 16 + c / 16;
    }
    for (int i = 0; i < 256; i++) {
        int group = i / 32;
        int packed = p[48 + 32 * (i / 64) + i % 32];
        int nibble = (i % 64 < 32) ? packed % 16 : packed / 16;
        int high = (p[16 + i % 32] / (1 << group)) % 2;
        out[i] = (d * scale[group]) * (nibble + 16 * high) - dmin * min[group];
    }
}

static inline uint32_t ref_rand(uint32_t *seed)
{
    *seed ^= *seed << 13;
    *seed ^= *seed >> 17;
    *seed ^= *seed << 5;
    return *seed;
}

static inline void ref_fill(int type, uint8_t *p, size_t blocks, uint32_t *seed)
{
    static const uint16_t halves[] = { 0, 1, 0x8001, 0x0400, 0x1400,
                                       0x19a1, 0x9bff, 0x2000 };
    int bytes = ref_block_bytes(type);
    for (size_t b = 0; b < blocks; b++, p += bytes) {
        for (int i = 0; i < bytes; i++)
            p[i] = (uint8_t)(ref_rand(seed) >> 24);
        uint16_t d = halves[b % 8], dm = halves[(b / 3 + 4) % 8] & 0x7fff;
        p[0] = (uint8_t)d;
        p[1] = d >> 8;
        if (type == REF_Q5_K) {
            p[2] = (uint8_t)dm;
            p[3] = dm >> 8;
        } else {
            p[2] = 128;
            p[3] = 127;
        }
    }
}

static inline float ref_input(uint32_t *seed)
{
    return (float)((int)(ref_rand(seed) % 2001) - 1000) / 997.0f;
}

#endif
