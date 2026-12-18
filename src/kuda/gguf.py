"""Lossless code repacking for FP16, Q4_0, Q4_K, Q5_0, Q5_K, Q6_K and Q8_0 GGUF tensors."""

from pathlib import Path

import torch

from ._dispatch import launch
from .quant import FORMATS, PackedWeight

BLOCKS = {
    "Q4_K": (41, 256, 144),
    "Q6_K": (61, 256, 210),
    "Q4_0": (4, 32, 18),
    "Q5_0": (5, 32, 22),
    "Q5_K": (52, 256, 176),
    "Q8_0": (8, 32, 34),
}


def repack(raw, kind, n, k, *, compact=True):
    """Reorder a GPU byte tensor from GGML weight blocks to KUDA registers."""
    if kind not in BLOCKS:
        raise ValueError(f"Unknown quantization type {kind}")
    f, group, block = BLOCKS[kind]
    if compact and f in (41, 61):
        f += 1
    if n < 1 or k < 1 or k % group or max(n, k) >= 2**30:
        raise ValueError("Invalid GGUF matrix dimensions")
    if raw.dtype != torch.uint8 or not raw.is_cuda or raw.numel() != n * (k // group) * block:
        raise ValueError("Invalid GGUF byte tensor")
    bits, width, dtype, terms = FORMATS[f]
    payload = torch.empty((n, k * bits // 8), device=raw.device, dtype=torch.uint8)
    shape = (n, k // width) + ((terms,) if terms > 1 else ())
    meta = torch.empty(shape, device=raw.device, dtype=dtype)
    launch(
        "gguf", f"gguf_{f}", (n * k + 4095) // 4096, 256, (raw.contiguous(), payload, meta, n, k)
    )
    return PackedWeight(payload, meta, f, k)


def _chunks(tensor):
    shape = tuple(map(int, tensor.shape))
    if not 1 <= len(shape) <= 4 or any(d != 1 for d in shape[2:]):
        raise ValueError(f"Unexpected tensor shape {shape}")
    return shape[1] if len(shape) > 1 else 1, shape[0]


def load_tensor(tensor, device, *, rows=None, compact=True):
    """Use an explicit copy from the mapped file. The caller can close the mapping afterwards."""
    import numpy as np

    n, k = _chunks(tensor)
    count = n if rows is None else min(rows, n)
    kind = tensor.tensor_type.name
    if kind in ("F16", "F32", "BF16"):
        data = (
            tensor.data.reshape(n, k)[:count]
            if kind != "BF16"
            else tensor.data.view(np.uint16).reshape(n, k)[:count]
        )
        w = torch.from_numpy(np.array(data, copy=True)).to(device)
        if kind == "BF16":
            w = w.view(torch.bfloat16)
        return (
            w.flatten()
            if n == 1 and not tensor.name.endswith(("embd.weight", "output.weight"))
            else w
        )
    if kind not in BLOCKS:
        raise NotImplementedError(f"Unsupported GGUF tensor {tensor.name}: {kind}")
    raw = torch.from_numpy(np.array(tensor.data.reshape(n, -1)[:count], copy=True)).to(device)
    return repack(raw, kind, count, k, compact=compact)


class Weights:
    """Single-file GGUF source. Conversion is per tensor to bound peak memory."""

    def __init__(self, path, device="cuda", *, compact=True, fp32_q4=False):
        self.compact = compact
        self.fp32_q4 = fp32_q4
        from ._index import ModelReader

        self.reader = ModelReader(str(Path(path)))
        self.tensors = {t.name: t for t in self.reader.tensors}
        self.device = device

    def field(self, name, default=None):
        f = self.reader.fields.get(name)
        return default if f is None else f.contents()

    def __contains__(self, name):
        return name in self.tensors

    def __getitem__(self, name):
        t = load_tensor(self.tensors[name], self.device, compact=self.compact)
        if self.fp32_q4 and isinstance(t, PackedWeight) and t.format == 42:
            return PackedWeight(t.codes, t.scales, t.format, t.k, True)
        return t
