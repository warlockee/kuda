"""Experimental wave32 HIP code objects. Offline compilation and stream-local launch."""

import ctypes as C
import functools
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path

ARCH = "gfx1102"
MODULES = ("fusion", "quant", "gguf", "attention", "prefill")
FLAGS = (
    "-x",
    "hip",
    "-std=c++20",
    "-O3",
    "--cuda-device-only",
    "--no-gpu-bundle-output",
    "--offload-arch=" + ARCH,
)
SRC = Path(__file__).with_name("csrc")
P, I, U = C.c_void_p, C.c_int, C.c_uint
_lock = threading.RLock()


def _replace(source, old, new, count=1):
    if source.count(old) != count:
        raise RuntimeError(f"Review HIP source mapping for {old!r}")
    return source.replace(old, new)


def sources():
    """Adapt private copies only. CUDA source hashes and cubin paths stay intact."""
    names = ["base.cuh", "pack.cuh", *(m + ".cu" for m in MODULES if m != "prefill")]
    units = {n: (SRC / n).read_text(encoding="utf-8") for n in names}
    units["prefill.cu"] = (SRC / "rocm" / "prefill.hip").read_text(encoding="utf-8")
    base = _replace(units["base.cuh"], "<cuda_runtime.h>", "<hip/hip_runtime.h>")
    base = _replace(base, "<cuda_fp16.h>", "<hip/hip_fp16.h>")
    # HIP takes 64-bit lane masks. The data layout and reductions require exactly 32 lanes.
    units["base.cuh"] = _replace(
        base, "__shfl_xor_sync(0xffffffffu,", "__shfl_xor_sync(0xffffffffULL,", 2
    )
    units["pack.cuh"] = _replace(
        units["pack.cuh"], "__shfl_down_sync(0xffffffffu,", "__shfl_down_sync(0xffffffffULL,"
    )
    # Keep the online decode templates and their entry points. The surrounding
    # CUDA WMMA prefill and backward implementations cannot be compiled for HIP.
    source = units["attention.cu"]
    start = "template<int D, bool Multi=false, typename Out> KD void decode("
    end = "ATTENTION(128)"
    if (
        source.count(start) != 1
        or source.count(end) != 1
        or source.index(start) > source.index(end)
    ):
        raise RuntimeError("Review the HIP decode section in attention.cu")
    body = source[source.index(start) : source.index(end) + len(end)]
    units["attention.cu"] = (
        '// SPDX-License-Identifier: Apache-2.0\n#include "base.cuh"\n'
        "#define CUDART_INF_F __builtin_inff()\n" + body + "\n"
    )
    return units


def fingerprint(units):
    data = json.dumps([1, ARCH, FLAGS, units], sort_keys=True).encode()
    return hashlib.sha256(data).hexdigest()


def cache():
    default = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "kuda-rocm"
    return Path(os.environ.get("KUDA_ROCM_CACHE", default)).expanduser().resolve()


def _digest(image):
    # hipModuleLoadData expects an AMDGPU ELF here, not a Clang offload bundle.
    if len(image) < 64 or image[:6] != b"\x7fELF\x02\x01" or image[18:20] != b"\xe0\x00":
        raise RuntimeError("Expected a 64-bit little-endian AMDGPU code object")
    return hashlib.sha256(image).hexdigest()


def build():
    """Compile each module once. Never invoke a compiler from the inference path."""
    compiler = shutil.which("amdclang++")
    if not compiler:
        raise RuntimeError("Activate ROCm first. amdclang++ is required for the offline build.")
    units = sources()
    source_id = fingerprint(units)
    folder = cache() / source_id
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    images = {}
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        work = Path(tmp)
        for name, text in units.items():
            (work / name).write_text(text, encoding="utf-8")
        for name in MODULES:
            out = name + ".hsaco"
            subprocess.run([compiler, *FLAGS, name + ".cu", "-o", out], cwd=work, check=True)
            images[name] = _digest((work / out).read_bytes())
        manifest = {"arch": ARCH, "source": source_id, "images": images}
        (work / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        for name in (*[m + ".hsaco" for m in MODULES], "manifest.json"):
            os.replace(work / name, folder / name)
    return manifest


@functools.lru_cache(maxsize=1)
def _source_id():
    return fingerprint(sources())


def _image(module):
    if module not in MODULES:
        raise NotImplementedError(f"KUDA HIP has no {module} module")
    key = _source_id()
    folder = cache() / key
    try:
        info = json.loads((folder / "manifest.json").read_bytes())
        image = (folder / (module + ".hsaco")).read_bytes()
        if (
            info["arch"] != ARCH
            or info["source"] != key
            or info["images"][module] != _digest(image)
        ):
            raise ValueError("HIP image or source mismatch")
    except (OSError, KeyError, ValueError, TypeError, RuntimeError) as exc:
        raise RuntimeError(f"Missing or invalid {module}. Run python -m kuda.rocm build") from exc
    return image


def _validate_target(props):
    arch = getattr(props, "gcnArchName", "").split(":")[0]
    if arch != ARCH or getattr(props, "warp_size", None) != 32:
        raise RuntimeError(f"KUDA HIP currently requires {ARCH} wave32, got {arch!r}")


@functools.cache
def device_info(device):
    import torch

    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError("Use a ROCm PyTorch environment with a visible AMD GPU")
    if any(k.startswith("HSA_OVERRIDE_GFX_VERSION") for k in os.environ):
        raise RuntimeError("Remove HSA_OVERRIDE_GFX_VERSION before qualifying this GPU")
    props = torch.cuda.get_device_properties(device)
    _validate_target(props)
    return props


@functools.lru_cache(maxsize=1)
def _runtime():
    lib = C.CDLL("libamdhip64.so")
    lib.hipGetErrorString.restype = C.c_char_p
    lib.hipGetErrorString.argtypes = [I]
    lib.hipModuleLoadData.argtypes = [C.POINTER(P), P]
    lib.hipModuleGetFunction.argtypes = [C.POINTER(P), P, C.c_char_p]
    lib.hipModuleLaunchKernel.argtypes = [P, *([U] * 7), P, C.POINTER(P), P]
    return lib


def _check(status):
    if status:
        detail = _runtime().hipGetErrorString(status)
        raise RuntimeError(f"HIP error {status}: {detail!r}")


@functools.cache
def _module(device, module):
    device_info(device)
    handle = P()
    image = _image(module)
    _check(_runtime().hipModuleLoadData(C.byref(handle), C.c_char_p(image)))
    return handle


def preload(device, modules=MODULES):
    """Check all requested code objects on the selected HIP device before capture."""
    import torch

    with torch.cuda.device(device), _lock:
        dev = torch.device("cuda", torch.cuda.current_device())
        torch.empty(1, device=dev)
        for name in modules:
            _module(dev, name)


@functools.cache
def _function(device, module, kernel):
    if module == "attention" and not kernel.startswith(
        ("decode_", "merge_decode", "split_decode_", "block_decode_")
    ):
        raise NotImplementedError("KUDA HIP currently implements decode attention only")
    mod = _module(device, module)
    fn = P()
    _check(_runtime().hipModuleGetFunction(C.byref(fn), mod, kernel.encode("ascii")))
    return fn


def _parameter(x, tensor):
    if isinstance(x, tensor):
        return P(x.data_ptr())
    if x is None:
        return P()
    if isinstance(x, float):
        return C.c_float(x)
    if isinstance(x, int) and -(1 << 31) <= x < 1 << 31:
        return I(x)
    raise ValueError(f"Invalid kernel scalar {x!r}")


def launch(module, kernel, grid, block, args, shared=0):
    """Internal launch only. Public wrappers check dtype, layout and dimensions."""
    import torch

    tensors = [x for x in args if isinstance(x, torch.Tensor)]
    dev = tensors[0].device
    if dev.type != "cuda" or any(t.device != dev or not t.is_contiguous() for t in tensors):
        raise ValueError("Use contiguous tensors on one HIP device")
    if torch.is_grad_enabled() and any(t.requires_grad for t in tensors):
        raise RuntimeError("Inference-only native operator. Use no_grad or the differentiable API.")
    with torch.cuda.device(dev):
        with _lock:
            fn = _function(dev, module, kernel)
        values = [_parameter(x, torch.Tensor) for x in args]
        params = (P * len(values))(*(C.addressof(x) for x in values))
        if isinstance(grid, int):
            grid = (grid, 1, 1)
        if isinstance(block, int):
            block = (block, 1, 1)
        stream = torch.cuda.current_stream(dev).cuda_stream
        _check(_runtime().hipModuleLaunchKernel(fn, *grid, *block, shared, stream, params, None))
