#!/usr/bin/env python3
"""Seeded, independent numerical tests of GPU kernels. No NumPy needed."""
import math
import random
import struct
import sys
from kuda_volta import Session

seen = set()
rng = random.Random(37923)
def data(n):
    return [rng.randrange(-16,17)/16 for _ in range(n)]

def check(name, got, expected, atol=1e-5):
    if not len(got) == len(expected) > 0:
        raise AssertionError((len(got),len(expected)))
    diff = [abs(a-b) for a,b in zip(got,expected)]
    print(f'{name:24} n={len(got):5}  max_abs={max(diff):.6g}',flush=True)
    for i,d in enumerate(diff):
        if not math.isfinite(d) or d > atol:
            raise AssertionError((name,i,got[i],expected[i]))
    seen.add(name.split()[0])

def linear(g):
    n = 1051
    a,b = data(n),data(n)
    a[751] = a[920] = 5.125
    x,y,z = g.floats(a),g.floats(b),g.empty(n*4)
    for name, fn in (
        ('vec_add', lambda a,b: a+b),
        ('vec_mul', lambda a,b: a*b),
        ('silu_mul', lambda a,b: a*b/(1+math.exp(-a))),
        ('gelu_mul', lambda a,b: 0.5*a*b*(1+math.tanh(0.7978845608*a*(1+0.044715*a*a))))):
        g.run(name,x,y,z,n,grid=(n+127)//128)
        check(name,z.floats(),[fn(i,j) for i,j in zip(a,b)])
    arg = g.empty(4)
    g.run('argmax_f32',x,n,arg,grid=1,block=256)
    check('argmax_f32',struct.unpack('<i',arg.read()),[a.index(max(a))],0)
    try:
        g.run('vec_mul',x,y,z,grid=1)
    except TypeError:
        pass
    else:
        raise AssertionError("accepted malformed parameters")

def probs(a):
    m = max(a)
    s = [math.exp(x-m) for x in a]
    t = math.fsum(s)
    return [x/t for x in s]

def norms(g):
    for cols in (67,256):
        rows,eps=7,1e-5
        a,w,b=data(rows*cols),data(cols),data(cols)
        a[0:cols]=[0.0]*cols
        x,gamma,beta,y=g.floats(a),g.floats(w),g.floats(b),g.empty(len(a)*4)
        rms,ln,soft=[],[],[]
        for i in range(rows):
            r=a[i*cols:(i+1)*cols]
            mu = sum(r)/cols
            rs = math.sqrt(sum(v*v for v in r)/cols+eps)
            sd = math.sqrt(sum((v-mu)**2 for v in r)/cols+eps)
            rms.extend(v*s/rs for v,s in zip(r,w))
            ln.extend((v-mu)*s/sd+o for v,s,o in zip(r,w,b))
            soft.extend(probs(r))
        g.run('softmax',x,y,rows,cols,grid=rows)
        check('softmax',y.floats(),soft)
        g.run('rmsnorm',x,gamma,y,rows,cols,eps,grid=rows)
        check('rmsnorm',y.floats(),rms)
        g.run('layernorm',x,gamma,beta,y,rows,cols,eps,grid=rows)
        check('layernorm',y.floats(),ln)

def attention(g):
    h,d,t=3,32,51
    q,k,v=data(h*d),data(t*h*d),data(t*h*d)
    scale=1/math.sqrt(d)
    ref=[]
    for head in range(h):
        qh=q[head*d:(head+1)*d]
        idx=[(p*h+head)*d for p in range(t)]
        weights=probs([scale*sum(x*y for x,y in zip(qh,k[j:j+d])) for j in idx])
        ref.extend(sum(w*v[j+c] for j,w in zip(idx,weights)) for c in range(d))
    out=g.empty(h*d*4)
    g.run('attention_decode',g.floats(q),g.floats(k),g.floats(v),out,h,d,t,t,scale,
          grid=h,block=128)
    check('attention_decode',out.floats(),ref)

def matmul(g,m,n,k,wmma):
    # Exact dyadic inputs are also representable in binary16.
    a,b,bias = data(m*k),data(k*n),data(n)
    ref=[bias[j]+sum(a[i*k+p]*b[p*n+j] for p in range(k)) for i in range(m) for j in range(n)]
    out = g.empty(4*m*n)
    def pack(v):
        return g.upload(struct.pack(f'<{len(v)}e',*v)) if wmma else g.floats(v)
    args=pack(a),pack(b),g.floats(bias),out,m,n,k
    if wmma:
        for block,tile in ((32,16),(128,64),(256,128)):
            result = g.empty(4*m*n)
            g.run('wmma_gemm',*args[:3],result,m,n,k,grid=((n+tile-1)//tile,(m+tile-1)//tile),block=block)
            check(f'wmma_gemm block={block}',result.floats(),ref,0)
    else:
        g.run('gemm',*args,grid=(m*n+127)//128)
        check('gemm',out.floats(),ref,0)
        g.run('tiled_gemm',*args,grid=((n+15)//16,(m+15)//16),block=(16,16))
        check('tiled_gemm',out.floats(),ref,0)
        for block,tile in ((64,64),(256,128)):
            result = g.empty(4*m*n)
            g.run('tiled_gemm',*args[:3],result,m,n,k,
                  grid=((n+tile-1)//tile,(m+tile-1)//tile),block=block)
            check(f'tiled_gemm block={block}',result.floats(),ref,0)

if __name__ == '__main__':
    with Session(int(sys.argv[1])) as gpu:
        linear(gpu)
        norms(gpu)
        attention(gpu)
        matmul(gpu,37,29,45,False)
        matmul(gpu,144,144,32,False)
        matmul(gpu,144,80,48,True)
    print(f"PASS {len(seen)} operator names, including FP16 Tensor Core GEMM")
