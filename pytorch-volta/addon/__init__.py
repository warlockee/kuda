"""Small PyTorch integration for KUDA-Volta 1.0 on Volta, Turing and Ampere.

swiglu(gate, up) = silu(gate) * up, using a kvcc-built forward and backward.
vec_add and wmma_mm use a KUDA module in PyTorch's context, without copying through the CPU.
"""
import ctypes as C
import importlib.util
import os
import threading
from pathlib import Path

import torch
from torch import Tensor

__all__ = ["swiglu", "vec_add", "wmma_mm", "device_metadata"]
_root = Path(os.environ.get("KUDA_HOME", Path.home()/".local/opt/kuda-volta"))
_spec = importlib.util.spec_from_file_location("_kv_driver", _root/"python/kuda_volta.py")
_driver = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_driver)

_ptr = C.c_void_p
_so = C.CDLL(str(Path(__file__).with_name("libvolta_ops.so")))
_so.kv_swiglu.argtypes = [_ptr]*5 + [C.c_size_t, C.c_int, _ptr]
_so.kv_swiglu.restype = C.c_int
_so.kv_metadata.argtypes = [_ptr, _ptr]
_so.kv_metadata.restype = C.c_int
_so.kv_error.argtypes = [C.c_int]
_so.kv_error.restype = C.c_char_p


def _check(err):
    if err:
        raise RuntimeError(f"CUDA {err}: {_so.kv_error(err).decode()}")


def _arch(device):
    cap = torch.cuda.get_device_capability(device)
    if cap not in ((7, 0), (7, 5), (8, 0), (8, 6), (8, 7), (8, 9)) or f"sm_{cap[0]}{cap[1]}" not in torch.cuda.get_arch_list():
        raise RuntimeError(f"No KUDA-Volta image for sm_{cap[0]}{cap[1]}")
    return cap[0]*10 + cap[1]


def _validate(a, *others, fp16=True):
    if a.dtype != torch.float32 and not (fp16 and a.dtype == torch.float16):
        raise TypeError("Expected CUDA float32" + (" or float16" if fp16 else ""))
    for x in (a, *others):
        if not x.is_cuda or x.device != a.device or x.layout != torch.strided:
            raise ValueError("Use strided tensors on the same CUDA device")
        if x.dtype != a.dtype or x.shape != a.shape:
            raise ValueError("Inputs must have matching shape and dtype")
    return _arch(a.device)


def device_metadata(device=None):
    """Read back device code constants. Only this diagnostic synchronizes."""
    device = torch.cuda.current_device() if device is None else device
    with torch.cuda.device(device):
        _arch(device)
        meta = torch.empty(4, device="cuda", dtype=torch.int32)
        _check(_so.kv_metadata(meta.data_ptr(), torch.cuda.current_stream().cuda_stream))
        return dict(zip(("arch", "device_headers", "cccl", "pi_x_1e6"), meta.tolist()))


def _materialize(x):
    return x.resolve_neg().contiguous()


def _call_swiglu(gate, up, grad=None):
    args = (gate, up) if grad is None else (gate, up, grad)
    _validate(*args)
    with torch.cuda.device(gate.device):
        ins = tuple(_materialize(x) for x in args)
        out = torch.empty_like(ins[0], memory_format=torch.contiguous_format)
        dup = torch.empty_like(out) if grad is not None else None
        _check(_so.kv_swiglu(
            ins[0].data_ptr(), ins[1].data_ptr(),
            None if grad is None else ins[2].data_ptr(), out.data_ptr(),
            None if dup is None else dup.data_ptr(), gate.numel(),
            int(gate.dtype == torch.float16), torch.cuda.current_stream().cuda_stream))
        return out if grad is None else (out, dup)


@torch.library.custom_op("kuda_volta::swiglu", mutates_args=(), device_types="cuda")
def swiglu(gate: Tensor, up: Tensor) -> Tensor:
    """Fused silu(gate) * up. FP16/FP32, no broadcasting, first-order gradients."""
    return _call_swiglu(gate, up)


@swiglu.register_fake
def _fake_swiglu(gate, up):
    return torch.empty_like(gate, memory_format=torch.contiguous_format)


@torch.library.custom_op("kuda_volta::swiglu_backward", mutates_args=(), device_types="cuda")
def _swiglu_backward(gate: Tensor, up: Tensor, grad: Tensor) -> tuple[Tensor, Tensor]:
    return _call_swiglu(gate, up, grad)


@_swiglu_backward.register_fake
def _fake_backward(gate, up, grad):
    return _fake_swiglu(gate, up), _fake_swiglu(gate, up)


def _save_inputs(ctx, inputs, output):
    ctx.save_for_backward(*inputs)


def _backward(ctx, grad):
    return _swiglu_backward(*ctx.saved_tensors, grad)


swiglu.register_autograd(_backward, setup_context=_save_inputs)


# Keep the module alive for the CUDA primary context's lifetime.
_cache = {}
_lock = threading.Lock()


def _kernel(sm, name):
    call = _driver._ku
    call("Init", 0)
    ctx = _ptr()
    call("CtxGetCurrent", C.byref(ctx))
    if not ctx.value:
        raise RuntimeError("Missing PyTorch CUDA context")
    key = (ctx.value, sm)
    with _lock:
        if key not in _cache:
            mod = _ptr()
            path = _root/f"share/ops.sm_{sm}.cubin"
            call("ModuleLoad", C.byref(mod), os.fsencode(path))
            _cache[key] = mod, {}
        mod, functions = _cache[key]
        if name not in functions:
            fn = _ptr()
            call("ModuleGetFunction", C.byref(fn), mod, name)
            functions[name] = fn
        return functions[name]


@torch.library.custom_op("kuda_volta::vec_add", mutates_args=(), device_types="cuda")
def vec_add(a: Tensor, b: Tensor) -> Tensor:
    """KUDA's vec_add on the caller's stream, FP32, no broadcasting."""
    sm = _validate(a, b, fp16=False)
    n = a.numel()
    # The upstream kernel has signed 32-bit indices, including the final increment.
    if n > 2**31 - 1 - 65536:
        raise OverflowError("KUDA vec_add uses int32 indexing")
    with torch.cuda.device(a.device):
        x, y = _materialize(a), _materialize(b)
        z = torch.empty_like(x, memory_format=torch.contiguous_format)
        if n:
            fn = _kernel(sm, b"vec_add")
            vals = [C.c_uint64(t.data_ptr()) for t in (x, y, z)] + [C.c_int(n)]
            argv = (_ptr*len(vals))(*(C.addressof(v) for v in vals))
            _driver._ku("LaunchKernel", fn, min(256, (n+255)//256), 1, 1,
                        256, 1, 1, 0, torch.cuda.current_stream().cuda_stream, argv, None)
        return z


@vec_add.register_fake
def _fake_vec_add(a, b):
    return torch.empty_like(a, memory_format=torch.contiguous_format)


def _add_backward(ctx, grad):
    return grad, grad


vec_add.register_autograd(_add_backward)



def _aligned_half(t):
    t = _materialize(t)
    if t.data_ptr() % 32:
        t = t.clone(memory_format=torch.contiguous_format)
    return t


@torch.library.custom_op("kuda_volta::wmma_mm", mutates_args=(), device_types="cuda")
def wmma_mm(a: Tensor, b: Tensor) -> Tensor:
    """KUDA FP16 x FP16 with FP32 accumulation/output. M, N and K must be multiples of 16."""
    if not a.is_cuda or a.device != b.device or a.layout != torch.strided or b.layout != torch.strided:
        raise ValueError("Use two strided CUDA tensors on one GPU")
    if a.dtype != torch.float16 or b.dtype != torch.float16:
        raise TypeError("wmma_mm requires FP16 inputs")
    if a.ndim != 2 or b.ndim != 2 or a.size(1) != b.size(0):
        raise ValueError("Use [M,K] and [K,N] matrices")
    m, k = a.shape
    n = b.size(1)
    if (m | k | n) & 15:
        raise ValueError("M, N and K must be multiples of 16")
    if max(m*k, k*n, m*n, m, n, k) >= 2**31 or m > 65535*64:
        raise OverflowError("Matrix too large for this KUDA launch")
    sm = _arch(a.device)
    with torch.cuda.device(a.device):
        if not (m and k and n):
            return torch.zeros((m,n),device=a.device,dtype=torch.float32)
        x, y = _aligned_half(a), _aligned_half(b)
        out = torch.empty((m,n),device=a.device,dtype=torch.float32)
        fn = _kernel(sm, b"wmma_gemm")
        vals = [C.c_uint64(x.data_ptr()),C.c_uint64(y.data_ptr()),C.c_uint64(0),
                C.c_uint64(out.data_ptr()),C.c_int(m),C.c_int(n),C.c_int(k)]
        argv = (_ptr*len(vals))(*(C.addressof(v) for v in vals))
        _driver._ku("LaunchKernel",fn,(n+63)//64,(m+63)//64,1,128,1,1,0,
                    torch.cuda.current_stream().cuda_stream,argv,None)
        return out


@wmma_mm.register_fake
def _fake_mm(a,b):
    return torch.empty((a.shape[0],b.shape[1]),dtype=torch.float32,device=a.device)


def _mm_backward(ctx, grad):
    a,b = ctx.saved_tensors
    with torch.autocast("cuda", enabled=False):
        return (grad @ b.float().T).to(a.dtype), (a.float().T @ grad).to(b.dtype)


wmma_mm.register_autograd(_mm_backward, setup_context=_save_inputs)
