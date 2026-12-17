#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compare the 50 operators not exercised by the upstream opseq matrix."""
import math
from pathlib import Path
import random
import struct
import sys
from dataclasses import dataclass
from kuda_volta import Session

@dataclass
class Buf:
    data: bytes
    kind: str = 'in'

def floats(values, kind='in'):
    return Buf(struct.pack(f'<{len(values)}f',*values),kind)

def out(n,kind='out'):
    return Buf(struct.pack('<I',0x7fc01234)*n,kind)

def cases():
    rng = random.Random(7919)
    def f(n,kind='in'):
        return floats([rng.randrange(-63,64)/64 for _ in range(n)],kind)
    def w(n):
        # Finite nonzero half scales even for interleaved quant layouts.
        return Buf(bytes(rng.randint(48,59) for _ in range(n)))
    def add(name, *args, grid=1, block=128):
        if name in all_cases:
            raise ValueError(name)
        all_cases[name]=(args,grid,block)
    all_cases={}
    r,n,eps=4,64,1e-5
    add('add_rmsnorm',f(n),f(n),out(n),f(n),out(n),n,eps,block=256)
    for suffix in ('','_norm'):
        args=[f(n*r),f(n),f(n*r),floats([0.75]),out(n*r)]
        if suffix:
            args += [f(n),out(n*r)]
        add('rms_add_scale'+suffix,*args,r,n,eps,grid=r)
    for name,extra in [('rope',[]),('rope_neox_part',[32]),
                       ('rope_neox_scaled',[floats([1.5]*32)]),
                       ('rope_scaled',[floats([1.5]*32)])]:
        add(name,f(r*n,'edit'),r,n,2,7,10000.,*extra)
    add('route_topk',f(67),67,8,out(8,'int'),out(8),block=32)
    add('idx_pool',f(4*8*32),f(32),out(4*32),32,8,16,0,4,10000.,eps)
    add('idx_scores',f(4*32),f(32),out(4*32),f(37*32),out(37),32,4,16,9,37,
        10000.,eps,1/math.sqrt(32),block=32)
    t,c,k=3,64,4
    add('ssm_conv_silu',f(t*c),f(c*(k-1),'edit'),f(c*k),out(t*c),
        out((t-1)*c*(k-1)),t,c,k)
    hk,hv,s=2,4,16
    add('gdn_step',f(t*(2*hk+hv)*s),f(t*hv),f(t*hv),f(hv),floats([-0.5]*hv),
        f(hv*s*s,'edit'),out(t*hv*s),out((t-1)*hv*s*s),t,hk,hv,s,eps)
    h,kv,d,plen=4,2,32,21
    add('attention_decode',f(h*d),f(h*d*plen),f(h*d*plen),out(h*d),h,d,plen,plen,
        1/math.sqrt(d),grid=h)
    q,keys,values=f(h*d),f(kv*d*plen),f(kv*d*plen)
    for name,grid in [('attention_decode_gqa',h),('attention_decode_gqa3',kv)]:
        add(name,q,keys,values,out(h*d),h,kv,d,plen,plen,1/math.sqrt(d),grid=grid)
    for name,grid,block in [('gemm',8,128),('tiled_gemm',(2,2),(16,16)),('wmma_gemm',(2,2),32)]:
        def mat():
            if name == 'wmma_gemm':
                return Buf(struct.pack('<1024e',*(rng.randrange(-8,9)/8 for _ in range(1024))))
            return f(1024)
        add(name,mat(),mat(),f(32),out(1024),32,32,32,grid=grid,block=block)
    # IQ codebooks are synthetic. This tests ABI and compiler parity, not
    # any particular model's weights or model quality.
    n,k=16,256
    codebook=Buf(rng.randbytes(16384))
    signs=Buf(rng.randbytes(128))
    for typ,stride in [('iq1m',56),('iq1s',50),('iq2s',82),('iq2xs',74),('iq2xxs',66),
                       ('iq3s',110),('iq3xxs',98),('iq4nl',18*8),('iq4xs',136)]:
        extra = [signs] if typ in ('iq2xs','iq2xxs','iq3xxs') else []
        add(typ+'_gemv',w(n*stride),f(k),out(n),n,k,codebook,*extra)
    add('iq2s_gemv_group',w(2*n*82),Buf(struct.pack('<II',0,n*82)),f(2*k),
        Buf(struct.pack('<II',0,k*4)),out(2*n),n,k,2,codebook)
    for typ,stride in [('q4_0',18*8),('q5k',176),('q8_0',34*8)]:
        weights=w(n*stride)
        add(typ+'_gemv',weights,f(k),out(n),n,k,block=128,grid=4)
        add(typ+'_row',weights,out(k),3,k,grid=2)
    for typ,stride in [('q4k',144),('q6k',210)]:
        add(typ+'_rowr',w(n*stride),out(k),7,k)
        for suffix,nt in ([('3r',3),('6r',6),('7r',7),('8r2',8)] if typ=='q4k' else [('7r',7)]):
            add(typ+'_gemvc'+suffix,w(n*stride),f(nt*k),out(nt*n),n,k,block=256)
    def triple(a,b,c):
        return (w(a*n),out(n),n,w(b*n),out(n),n,w(c*n),out(n),n)
    for typ in ('q6k_gemv3','q6k_gemv3r'):
        add(typ,*triple(210,210,210),f(k),k,block=256,grid=3)
    cs=floats([0.8,0.6]*8)
    add('q4q6k_gemv3r',*triple(144,144,210),f(k),k,block=256,grid=2)
    add('q4q6k_gemv3r_rope',*triple(144,144,210),f(k),k,cs,16,block=256,grid=2)
    for prefix,c in [('q4k',144),('q4q6k',210)]:
        for tail in ('','_2560'):
            add(prefix+'_gemv3r_rope_an'+tail,*triple(144,144,c),
                f(k),f(k),out(k),f(k),k,eps,cs,16,block=256,grid=3)
    add('q4k_ffn_an_2560',w(n*144),w(n*144),out(n),n,f(k),f(k),out(k),f(k),k,eps,
        block=256,grid=2)
    return all_cases

def collect(ordinal,source,inputs):
    results={}
    tail=bytes(range(64))
    with Session(ordinal,reference_module=source) as gpu:
        for name,(args,grid,block) in inputs.items():
            params=[gpu.upload(p.data+tail) if isinstance(p,Buf) else p for p in args]
            gpu.run(name,*params,grid=grid,block=block)
            outputs=[]
            for i,(spec,buf) in enumerate(zip(args,params)):
                if not isinstance(spec,Buf):
                    continue
                full=buf.read()
                value=full[:-len(tail)]
                if full[-len(tail):]!=tail or (spec.kind=='in' and value!=spec.data):
                    raise AssertionError(f"{name} changed input or canary #{i}")
                if spec.kind!='in':
                    if value==spec.data:
                        raise AssertionError(f"{name} left output #{i} unchanged")
                    if spec.kind!='int' and not all(math.isfinite(x) for x, in struct.iter_unpack('<f',value)):
                        raise AssertionError(f"{name} nonfinite or untouched output #{i}")
                    outputs.append(value)
                buf.free()
            if not outputs:
                raise AssertionError(name)
            results[name]=outputs
    return results

if __name__=='__main__':
    i, ref = int(sys.argv[1]), sys.argv[2]
    inputs=cases()
    a=collect(i,ref,inputs)
    b=collect(i,None,inputs)
    repeat=collect(i,None,inputs)
    bad=[]
    for name in inputs:
        if b[name]!=repeat[name]:
            raise AssertionError(f"{name} unstable")
        if a[name]!=b[name]:
            bad.append(name)
            print('mismatch',name,flush=True)
            for x,y in zip(a[name],b[name]):
                if x!=y:
                    values=[(l,r) for (l,),(r,) in zip(struct.iter_unpack('<f',x),struct.iter_unpack('<f',y))]
                    print(len(values),'max_abs',max(abs(l-r) for l,r in values))
        else:
            print('PASS',name)
    if bad:
        raise AssertionError(bad)
    print(f"PASS {len(a)} additional operators with canaries against nvcc")
