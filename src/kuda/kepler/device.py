"""Small, private-context CUDA Driver API for the Linux Kepler decoder.

All buffers are owned by one Device context. The module never loads CUDA
during import. Low-level launch arguments are internal, trusted pointers.
"""

from __future__ import annotations

import ctypes as C
import sys

from . import BLOCK, SIGNATURES, TARGETS, WARP_ROWS
from .build import load_image

_POINTER = C.c_void_p
_ADDRESS = C.c_uint64
_TYPES = {"p": _ADDRESS, "f": C.c_float, "i": C.c_int32}


def grid(name, n):
    if not 0 < n <= 1 << 30:
        raise ValueError("Invalid work count")
    threads = n * (32 if name in WARP_ROWS else 1)
    return min(65535, (threads + BLOCK - 1) // BLOCK)


def _arguments(name, params):
    sig = SIGNATURES[name]
    if len(sig) != len(params):
        raise ValueError(f"{name} expected {len(sig)} parameters")
    values = [_TYPES[k](v) for k, v in zip(sig, params)]
    addresses = (_POINTER * len(values))(*(C.addressof(v) for v in values))
    return values, addresses


class Device:
    """Use as a context manager on one host thread. Destroying it frees all buffers."""

    def __init__(self, ordinal=0, folder=None):
        if sys.platform != "linux" or C.sizeof(_POINTER) != 8 or sys.byteorder != "little":
            raise RuntimeError("Kepler requires little-endian 64-bit native Linux")
        if not isinstance(ordinal, int) or not 0 <= ordinal < 1 << 31:
            raise ValueError("Invalid GPU ordinal")
        self.buffers = {}
        self.ctx = _POINTER()
        self.dll = C.CDLL("libcuda.so.1")
        self._call("cuInit", 0)
        dev, major, minor = C.c_int(), C.c_int(), C.c_int()
        self._call("cuDeviceGet", C.byref(dev), ordinal)
        self._call("cuDeviceComputeCapability", C.byref(major), C.byref(minor), dev)
        self.sm = 10 * major.value + minor.value
        image = self._image(ordinal, folder)
        self._call("cuCtxCreate_v2", C.byref(self.ctx), 0, dev)
        try:
            module = _POINTER()
            self._call("cuModuleLoadData", C.byref(module), C.c_char_p(image))
            self.functions = {}
            for name in SIGNATURES:
                fn = _POINTER()
                self._call("cuModuleGetFunction", C.byref(fn), module, name.encode())
                self.functions[name] = fn
        except BaseException:
            self.close()
            raise

    def _image(self, ordinal, folder):
        if self.sm not in TARGETS:
            raise RuntimeError(f"Device {ordinal} is sm_{self.sm}. This path is Kepler only")
        return load_image(self.sm, folder)

    def _call(self, name, *params):
        status = getattr(self.dll, name)(*params)
        if status:
            detail = C.c_char_p()
            self.dll.cuGetErrorString(status, C.byref(detail))
            why = detail.value.decode(errors="replace") if detail.value else "unknown error"
            raise RuntimeError(f"{name}: CUDA {status} ({why})")

    def _check(self):
        if not self.ctx.value:
            raise RuntimeError("Kepler device closed")
        current = _POINTER()
        self._call("cuCtxGetCurrent", C.byref(current))
        if self.ctx.value != current.value:
            raise RuntimeError("Kepler context must be current on this thread")

    def __enter__(self):
        self._check()
        return self

    def close(self):
        if self.ctx.value:
            self._call("cuCtxDestroy_v2", self.ctx)
            self.ctx = _POINTER()
            self.buffers.clear()

    def __exit__(self, *exc):
        try:
            if exc[0] is None:
                self.synchronize()
        finally:
            self.close()

    def synchronize(self):
        self._check()
        self._call("cuCtxSynchronize")

    def identify(self):
        """Return the active GPU name and CUDA driver API version."""
        self._check()
        dev = C.c_int()
        self._call("cuCtxGetDevice", C.byref(dev))
        buf = C.create_string_buffer(256)
        self._call("cuDeviceGetName", buf, len(buf), dev)
        driver = C.c_int()
        self._call("cuDriverGetVersion", C.byref(driver))
        return {"gpu": buf.value.decode(), "cuda_driver_api": driver.value}

    def free_memory(self):
        self._check()
        free, total = C.c_size_t(), C.c_size_t()
        self._call("cuMemGetInfo_v2", C.byref(free), C.byref(total))
        return free.value

    def empty(self, nbytes):
        self._check()
        if not 0 < nbytes < 1 << 63:
            raise ValueError("Invalid allocation size")
        addr = _ADDRESS()
        self._call("cuMemAlloc_v2", C.byref(addr), C.c_size_t(nbytes))
        self.buffers[addr.value] = nbytes
        return addr.value

    def _release(self, addr):
        self._check()
        if addr not in self.buffers:
            raise ValueError("Foreign buffer")
        self._call("cuMemFree_v2", _ADDRESS(addr))
        del self.buffers[addr]

    def upload(self, data):
        if not data.flags.c_contiguous or data.dtype.hasobject:
            raise ValueError("Contiguous, numeric host arrays required")
        addr = self.empty(data.nbytes)
        self._call(
            "cuMemcpyHtoD_v2", _ADDRESS(addr), _POINTER(data.ctypes.data), C.c_size_t(data.nbytes)
        )
        return addr

    def read(self, addr, count, dtype="float32"):
        import numpy as np

        self._check()
        if np.dtype(dtype).hasobject or count < 1:
            raise ValueError("Invalid host read")
        if addr not in self.buffers or count * np.dtype(dtype).itemsize > self.buffers[addr]:
            raise ValueError("Read exceeds the device allocation")
        out = np.empty(count, dtype=dtype)
        self._call(
            "cuMemcpyDtoH_v2", _POINTER(out.ctypes.data), _ADDRESS(addr), C.c_size_t(out.nbytes)
        )
        return out

    def _launch(self, name, count, *params):
        self._check()
        # Keep scalar storage alive while the driver copies kernel parameters.
        _values, arguments = _arguments(name, params)
        self._call(
            "cuLaunchKernel",
            self.functions[name],
            grid(name, count),
            1,
            1,
            BLOCK,
            1,
            1,
            0,
            None,
            arguments,
            None,
        )
