# SPDX-License-Identifier: Apache-2.0
"""Synchronous bindings for the installed KUDA-Volta kernels. Standard library only."""
import ctypes as C
import json
import operator
import struct
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
P, I, U, H, S, F = C.c_void_p, C.c_int, C.c_uint, C.c_uint64, C.c_size_t, C.c_float
ref = C.byref
lib = C.CDLL(str(ROOT/'lib/libkuda.so'))
types = {
    'Init':[U], 'DeviceGet':[P,I], 'DeviceComputeCapability':[P,P,I], 'DeviceGetName':[P,I,I],
    'CtxCreate_v2':[P,U,I], 'CtxDestroy_v2':[P], 'CtxSynchronize':[], 'CtxGetCurrent':[P],
    'ModuleLoad':[P,C.c_char_p], 'ModuleGetFunction':[P,P,C.c_char_p],
    'MemAlloc_v2':[P,S], 'MemFree_v2':[H], 'MemcpyHtoD_v2':[H,P,S],
    'MemcpyDtoH_v2':[P,H,S], 'LaunchKernel':[P,U,U,U,U,U,U,U,P,P,P],
    'GetErrorString':[I,P]
}
for key, values in types.items():
    func = getattr(lib, 'ku'+key)
    func.restype, func.argtypes = I, values

def _ku(name, *args):
    r = getattr(lib, 'ku'+name)(*args)
    if r:
        msg = C.c_char_p()
        lib.kuGetErrorString(r, ref(msg))
        raise RuntimeError(f"ku{name} ({r}): {(msg.value or b'unknown error').decode()}")

def _dim(dims):
    dims = (dims,) if isinstance(dims, int) else tuple(map(operator.index,dims))
    if not 1 <= len(dims) <= 3 or not all(0 < d <= 2**31-1 for d in dims):
        raise ValueError('grid/block must have 1 to 3 positive integer dimensions')
    return dims + (1,)*(3-len(dims))

class Buffer:
    def __init__(self, session, size):
        self.session, self.size, self.ptr = session, operator.index(size), H()
        if not 0 < self.size < 2**63:
            raise ValueError('invalid allocation size')
        session._check()
        _ku('MemAlloc_v2', ref(self.ptr), self.size)

    def _value(self):
        self.session._check()
        if not self.ptr.value:
            raise ValueError("buffer released")
        return self.ptr

    def read(self):
        host = C.create_string_buffer(self.size)
        _ku('MemcpyDtoH_v2',host,self._value(),self.size)
        return host.raw

    def floats(self):
        return [v for v, in struct.iter_unpack('<f',self.read())]

    def free(self):
        _ku('MemFree_v2', self._value())
        self.ptr.value = 0

class Session:
    """Use as a context manager. Buffers and functions live on this thread and context.

    run checks ABI types, not operator shapes. Read the kernel's source before
    using a new layout. All allocations are released at context destruction.
    """
    def __init__(self, device=0, *, reference_module=None):
        _ku('Init',0)
        dev, major, minor = I(), I(), I()
        _ku('DeviceGet',ref(dev),operator.index(device))
        _ku('DeviceComputeCapability',ref(major),ref(minor),dev)
        self.sm = 10*major.value + minor.value
        name = C.create_string_buffer(160)
        _ku('DeviceGetName',name,len(name),dev)
        self.name = name.value.decode()
        self.signatures = json.loads((ROOT/'share/ops.json').read_text())
        self._owner = threading.get_ident()
        self._ctx, self._mod = P(), P()
        self._functions = {}
        _ku('CtxCreate_v2',ref(self._ctx),4,dev)  # Blocking waits on the host.
        try:
            path = ROOT/f'share/ops.sm_{self.sm}.cubin'
            if reference_module is not None:
                path = Path(reference_module)
            if not path.is_file():
                raise RuntimeError(f'{self.name} needs {path.name}')
            _ku('ModuleLoad',ref(self._mod),str(path).encode())
        except BaseException:
            self.close()
            raise

    def _check(self):
        if not self._ctx.value or threading.get_ident() != self._owner:
            raise RuntimeError('session closed or called on another thread')
        now = P()
        _ku('CtxGetCurrent',ref(now))
        if now.value != self._ctx.value:
            raise RuntimeError('another CUDA context is current')

    def __enter__(self):
        return self

    def __exit__(self,*exc):
        self.close()

    def close(self):
        if self._ctx.value:
            self._check()
            _ku('CtxDestroy_v2', self._ctx)
            self._ctx.value = None

    def empty(self, nbytes):
        return Buffer(self, nbytes)

    def upload(self, raw):
        raw = bytes(raw)
        obj = self.empty(len(raw))
        _ku('MemcpyHtoD_v2',obj.ptr,raw,len(raw))
        return obj

    def floats(self, values):
        return self.upload(struct.pack(f'<{len(values)}f',*values))

    def _param(self, kind, x):
        if kind == 'p':
            if x is None:
                return H(0)
            if not isinstance(x,Buffer) or x.session is not self:
                raise TypeError('expected a buffer from this session or None')
            return x._value()
        if kind == 'i':
            n = operator.index(x)
            if not -2**31 <= n < 2**31:
                raise OverflowError("kernel argument does not fit int32")
            return I(n)
        if kind == 'f':
            return F(x)
        raise TypeError(kind)

    def run(self, name, *args, grid, block=128, shared=0):
        self._check()
        sig = self.signatures[name]
        if len(args) != len(sig):
            raise TypeError(f"{name} expects {len(sig)} arguments ({sig})")
        if not 0 <= shared < 2**31:
            raise ValueError("invalid shared memory size")
        params = [self._param(t,x) for t,x in zip(sig,args)]
        pointers = (P*len(params))(*(C.addressof(p) for p in params))
        if name not in self._functions:
            fn = P()
            _ku('ModuleGetFunction',ref(fn),self._mod,name.encode())
            self._functions[name] = fn
        _ku('LaunchKernel',self._functions[name],*_dim(grid),*_dim(block),
            operator.index(shared),None,pointers,None)
        _ku('CtxSynchronize')
