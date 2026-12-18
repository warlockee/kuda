"""KUDA driver bindings. Use the PyTorch primary context, stream and allocator."""

import ctypes as C
import functools
import hashlib
import json
import os
import threading

import torch

from ._arch import SUPPORTED
from ._paths import bridge_path, target

P, Int32, U = C.c_void_p, C.c_int, C.c_uint
_lock = threading.RLock()
_modules = {}
# Keep the choice stable for the lifetime of captured CUDA graphs.
GQA7_ENABLED = os.environ.get("KUDA_VLLM_FA3_GQA7") == "1"


def _missing(sm):
    raise RuntimeError(f"Missing native KUDA image. Run python -m kuda.build --arch {sm}")


@functools.lru_cache(maxsize=1)
def _lib():
    path = bridge_path()
    if not path.is_file():
        raise RuntimeError("Build the KUDA driver bridge first with python -m kuda.build")
    lib = C.CDLL(str(path))
    for name, args in {
        "Init": [U],
        "CtxGetCurrent": [P],
        "ModuleLoadData": [P, P],
        "ModuleGetFunction": [P, P, C.c_char_p],
        "FuncGetAttribute": [P, Int32, P],
        "LaunchKernel": [P, U, U, U, U, U, U, U, P, P, P],
        "GetErrorString": [Int32, P],
    }.items():
        fn = getattr(lib, "ku" + name)
        fn.argtypes, fn.restype = args, Int32
    lib.kudaLaunchPaged.argtypes = [P] * 5 + [Int32] + [P] * 10 + [Int32] * 15 + [C.c_float]
    lib.kudaLaunchPaged.restype = Int32
    lib.kudaLaunchFA3Cache.argtypes = [P] * 17 + [Int32] * 20 + [C.c_float] * 2
    lib.kudaLaunchFA3Cache.restype = Int32
    _check(lib.kuInit(0), lib)
    return lib


def _check(err, lib):
    if err:
        msg = C.c_char_p()
        lib.kuGetErrorString(err, C.byref(msg))
        raise RuntimeError(f"KUDA driver error {err}: {(msg.value or b'unknown').decode()}")


def capability(device):
    a, b = torch.cuda.get_device_capability(device)
    return 10 * a + b


def _module(lib, sm, name):
    if sm not in SUPPORTED:
        raise RuntimeError(f"Unsupported CUDA target sm_{sm}. KUDA supports {SUPPORTED}")
    ctx = P()
    _check(lib.kuCtxGetCurrent(C.byref(ctx)), lib)
    if not ctx.value:
        # Autograd workers can inherit a CUDA stream without a current driver
        # context. Bind the runtime's primary context on this thread, never
        # create a private driver context for another allocator's tensors.
        runtime = C.CDLL("libcudart.so." + torch.version.cuda.split(".")[0])
        runtime.cudaSetDevice.argtypes = [Int32]
        runtime.cudaSetDevice.restype = Int32
        status = runtime.cudaSetDevice(torch.cuda.current_device())
        if status:
            raise RuntimeError(f"Cannot activate the CUDA runtime context ({status})")
        _check(lib.kuCtxGetCurrent(C.byref(ctx)), lib)
        if not ctx.value:
            raise RuntimeError("No CUDA primary context after cudaSetDevice")
    key = (ctx.value, sm, name)
    if key not in _modules:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Warm up the KUDA operators before CUDA graph capture")
        path = target(name, sm)
        if not path.is_file() or not path.with_suffix(".json").is_file():
            if name == "fa3_gqa7":
                raise RuntimeError(
                    "Missing optional Volta image. Run python -m kuda.build --arch 70 "
                    "--only fa3_gqa7 or unset KUDA_VLLM_FA3_GQA7 before starting the worker"
                )
            _missing(sm)
        data = path.read_bytes()
        meta = json.loads(path.with_suffix(".json").read_text())
        if hashlib.sha256(data).hexdigest() != meta["sha256"] or meta["arch"] != sm:
            raise RuntimeError(f"Rebuild corrupted KUDA image {path.name}")
        mod = P()
        _check(lib.kuModuleLoadData(C.byref(mod), C.c_char_p(data)), lib)
        _modules[key] = (mod, {})
    return _modules[key]


def preload(
    device,
    modules=("quant", "attention", "fusion", "prefill", "gguf", "bf16", "speech"),
):
    with torch.cuda.device(device), _lock:
        torch.empty(1, device="cuda")
        sm = capability(device)
        for name in modules:
            _module(_lib(), sm, name)
            if name == "fa3" and GQA7_ENABLED and sm == 70:
                _module(_lib(), sm, "fa3_gqa7")


def _function(lib, sm, mod, fns, kernel):
    if kernel not in fns:
        fn = P()
        _check(lib.kuModuleGetFunction(C.byref(fn), mod, kernel.encode("ascii")), lib)
        version = Int32()
        _check(lib.kuFuncGetAttribute(C.byref(version), 6, fn), lib)
        if version.value != sm:
            raise RuntimeError(f"Expected sm_{sm}, got {version.value}")
        fns[kernel] = fn
    return fns[kernel]


def launch_paged(kernel, tensors, scalars, scale, tag, parts):
    """Internal paired launch for a prevalidated vLLM batch, with strided K/V."""
    dev = tensors[0].device
    if torch.is_grad_enabled() and any(t.requires_grad for t in tensors):
        raise RuntimeError("Paged attention is inference only")
    with torch.cuda.device(dev):
        sm = capability(dev)
        lib = _lib()
        with _lock:
            mod, fns = _module(lib, sm, "attention")
            write = _function(lib, sm, mod, fns, "cache_write")
            attend = _function(lib, sm, mod, fns, kernel)
            merge = None if parts is None else _function(lib, sm, mod, fns, "paged_merge_" + tag)
        stream = torch.cuda.current_stream(dev).cuda_stream
        _check(
            lib.kudaLaunchPaged(
                stream,
                write,
                attend,
                merge,
                parts.data_ptr() if parts is not None else None,
                parts.size(2) if parts is not None else 1,
                *(t.data_ptr() for t in tensors),
                *scalars,
                scale,
            ),
            lib,
        )


def launch_fa3_cache(kernel, tag, tensors, scalars, scale, cap):
    """Launch a prevalidated grouped KV read and its FP32 partition merge."""
    dev = tensors[0].device
    with torch.cuda.device(dev):
        sm = capability(dev)
        lib = _lib()
        with _lock:
            module = "fa3_gqa7" if kernel == "fa3_cache_f16_128_7" else "fa3"
            mod, fns = _module(lib, sm, module)
            attend = _function(lib, sm, mod, fns, kernel)
            combine = _function(lib, sm, mod, fns, "fa3_combine_" + tag)
        stream = torch.cuda.current_stream(dev).cuda_stream
        _check(
            lib.kudaLaunchFA3Cache(
                stream,
                attend,
                combine,
                *(None if t is None else t.data_ptr() for t in tensors),
                *scalars,
                scale,
                cap,
            ),
            lib,
        )


def launch(module, kernel, grid, block, args, shared=0):
    """Internal entry. Scalar ABI is int32 or FP32. Wrappers validate shape and dtype."""
    tensors = [v for v in args if isinstance(v, torch.Tensor)]
    dev = tensors[0].device
    if dev.type != "cuda" or any(t.device != dev or not t.is_contiguous() for t in tensors):
        raise ValueError("KUDA requires contiguous tensors on the same CUDA device")
    if any(t.requires_grad for t in tensors) and torch.is_grad_enabled():
        raise RuntimeError("Inference-only native operator. Use no_grad or the differentiable API.")

    def parameter(x):
        if isinstance(x, torch.Tensor):
            return P(x.data_ptr())
        if x is None:
            return P()
        if isinstance(x, float):
            return C.c_float(x)
        if isinstance(x, int) and -(1 << 31) <= x < 1 << 31:
            return Int32(x)
        raise ValueError(f"Invalid kernel scalar {x!r}")

    with torch.cuda.device(dev):
        sm = capability(dev)
        lib = _lib()
        with _lock:
            mod, fns = _module(lib, sm, module)
            fn = _function(lib, sm, mod, fns, kernel)
        values = [parameter(x) for x in args]
        params = (P * len(values))(*(C.addressof(x) for x in values))
        if isinstance(grid, int):
            grid = (grid, 1, 1)
        if isinstance(block, int):
            block = (block, 1, 1)
        stream = torch.cuda.current_stream(dev).cuda_stream
        _check(lib.kuLaunchKernel(fn, *grid, *block, shared, stream, params, None), lib)
