#!/usr/bin/env python3
"""Independent CPU dequantization and reference dot products for Q4_K and Q6_K."""
import math
import random
import struct
import sys
from kuda_volta import Session

def make_block(bits, r):
    d = r.choice([1/64,1/128,-1/128])
    if bits == 4:
        sc = r.randbytes(12)
        q = r.randbytes(128)
        m = 1/32
        values = []
        for j in range(8):
            if j < 4:
                scale, minimum = sc[j]&63, sc[j+4]&63
            else:
                scale = (sc[j+4]&15) + 16*(sc[j-4]>>6)
                minimum = (sc[j+4]>>4) + 16*(sc[j]>>6)
            for l in range(32):
                value = (q[(j//2)*32+l] >> (4*(j%2))) & 15
                values.append(d*scale*value-m*minimum)
        return struct.pack('<ee',d,m)+sc+q, values
    low, high = r.randbytes(128), r.randbytes(64)
    sc = [r.randrange(-128,128) for _ in range(16)]
    values = []
    for i in range(256):
        half, pos = divmod(i,128)
        group, lane = divmod(pos,32)
        lower = (low[half*64 + pos%64] >> ((group//2)*4)) & 15
        upper = (high[half*32 + lane] >> (2*group)) & 3
        values.append(d*sc[i//16]*(lower + upper*16 - 32))
    return low + high + struct.pack('<16be',*sc,d), values

def case(gpu, bits, n, k, seed):
    r = random.Random(seed)
    x = [r.randrange(-4096,4097)/4096 for _ in range(k)]
    w, ref = bytearray(), []
    for row in range(n):
        a = []
        for _ in range(k//256):
            b, values = make_block(bits,r)
            w.extend(b)
            a.extend(values)
        ref.append(math.fsum(v*f for v,f in zip(a,x)))
    weights, vec, result = gpu.upload(w), gpu.floats(x), gpu.empty(n*4)
    kernel = f"q{bits}k_gemv"
    gpu.run(kernel,weights,vec,result,n,k,grid=4,block=256)
    actual = result.floats()
    err = max(abs(a-b) for a,b in zip(actual,ref))
    print(f"{kernel} N={n} K={k} max_abs={err:.6g}", flush=True)
    for i,(a,b) in enumerate(zip(actual,ref)):
        if not math.isclose(a,b,rel_tol=3e-5,abs_tol=0.002):
            raise AssertionError((kernel, i, a, b))
    for buf in (weights,vec,result):
        buf.free()

if __name__=='__main__':
    with Session(int(sys.argv[1])) as gpu:
        for bits in (4,6):
            for n,k in ((37,512),(130,768),(7,256*33)):
                case(gpu,bits,n,k,n+k+bits)
    print("PASS signed/unsigned integer GEMV against independent CPU unpacking")
