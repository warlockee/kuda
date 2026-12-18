#!/usr/bin/env python3
"""Validate the compiled addon before importing any PyTorch library."""
import ctypes as c
import sysconfig
from pathlib import Path
import numpy as np

so = c.CDLL(str(Path(sysconfig.get_path("platlib"))/"volta_ops/libvolta_ops.so"))
cu = c.CDLL("libcudart.so.12")
P, I, S = c.c_void_p, c.c_int, c.c_size_t
cu.cudaGetErrorString.argtypes = [I]
cu.cudaGetErrorString.restype = c.c_char_p
so.kv_swiglu.argtypes = [P]*5 + [S,I,P]
so.kv_metadata.argtypes = [P,P]
cu.cudaMemcpy.argtypes = [P,P,S,I]
cu.cudaMalloc.argtypes = [c.POINTER(P), S]
cu.cudaFree.argtypes = [P]
def check(status):
    if status:
        raise RuntimeError(cu.cudaGetErrorString(status).decode())

rng = np.random.default_rng(17)
devices=I()
check(cu.cudaGetDeviceCount(c.byref(devices)))
assert devices.value>0
for idx in range(devices.value):
    major, minor=I(),I()
    check(cu.cudaDeviceGetAttribute(c.byref(major),75,idx))
    check(cu.cudaDeviceGetAttribute(c.byref(minor),76,idx))
    expected = 100*major.value + 10*minor.value
    assert expected in (700,750,800,860,870,890),expected
    check(cu.cudaSetDevice(idx))
    stream = P()
    check(cu.cudaStreamCreateWithFlags(c.byref(stream), 1))
    n = 1048595
    buf = [P() for _ in range(6)]
    for p in buf:
        check(cu.cudaMalloc(c.byref(p), n*4))
    try:
        meta = np.empty(4, dtype=np.int32)
        check(so.kv_metadata(buf[0], stream))
        check(cu.cudaStreamSynchronize(stream))
        check(cu.cudaMemcpy(meta.ctypes.data, buf[0], meta.nbytes, 2))
        print(f"GPU {idx} SM, device headers, CCCL, pi: {meta.tolist()}", flush=True)
        assert meta.tolist() == [expected,13050,3005000,3141592]
        for dt in [np.float32, np.float16]:
            x = rng.standard_normal((3,n)).astype(dt)
            x[0,:9] = [-100,-50,-20,-1,0,1,20,50,100]
            for p,t in zip(buf,x):
                check(cu.cudaMemcpy(p, t.ctypes.data, t.nbytes, 1))
            check(so.kv_swiglu(buf[0],buf[1],None,buf[3],None,n,int(dt==np.float16),stream))
            check(so.kv_swiglu(buf[0],buf[1],buf[2],buf[4],buf[5],n,int(dt==np.float16),stream))
            check(cu.cudaStreamSynchronize(stream))
            y = np.empty_like(x)
            for p,t in zip(buf[3:],y):
                check(cu.cudaMemcpy(t.ctypes.data,p,t.nbytes,2))
            a,b,g = x.astype(np.float64)
            s = 1/(1+np.exp(-a))
            ref = np.array([a*s*b, g*b*s*(1+a*(1-s)), g*a*s], dtype=dt)
            tol = 2e-6 if dt==np.float32 else 0.001
            np.testing.assert_allclose(y, ref, atol=tol, rtol=tol)
            print("PASS", dt.__name__, n, "max abs errors output,dgate,dup", np.abs(y-ref).max(axis=1).tolist(), flush=True)
    finally:
        for p in buf:
            check(cu.cudaFree(p))
        check(cu.cudaStreamDestroy(stream))
