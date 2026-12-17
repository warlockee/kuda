"""Synchronous NumPy front end for isolated Kepler operator checks."""

from __future__ import annotations

import math
from contextlib import ExitStack
from operator import index

import numpy as np


def _fp32(x):
    x = np.asarray(x)
    if x.dtype not in (np.float16, np.float32):
        raise TypeError("Expected FP16 or FP32 input")
    return np.ascontiguousarray(x, dtype=np.float32)


def _temp(stack, device, data):
    addr = device.empty(data) if isinstance(data, int) else device.upload(data)
    stack.callback(device._release, addr)
    return addr


def bf16_bits(device, x):
    """Return the uint16 BF16 bit patterns for a floating NumPy array."""
    values = _fp32(x)
    if not 0 < values.size <= 1 << 30:
        raise ValueError("BF16 input size outside the supported range")
    with ExitStack() as stack:
        src = _temp(stack, device, values)
        out = _temp(stack, device, 2 * values.size)
        device._launch("kp_bf16", values.size, src, out, values.size)
        return device.read(out, values.size, "uint16").reshape(values.shape)


def attention(
    device, q, k, v, *, causal=False, scale=None, table=None, length=None, return_lse=False
):
    """One request in THD order. Paged K/V use [physical pages,page size,KV heads,D].

    Inputs and outputs live in host memory. LSE, when requested, has shape
    [queries,heads]. Fully masked rows produce zero output and -inf LSE.
    """
    q, k, v = map(_fp32, (q, k, v))
    if q.ndim != 3 or k.shape != v.shape or k.ndim != (3 if table is None else 4):
        raise ValueError("Expected THD queries and matching dense or paged K/V")
    m, h, d = q.shape
    g = k.shape[-2]
    if not (m and h and g and 0 < d <= 128 and d == k.shape[-1] and h % g == 0):
        raise ValueError("Invalid head dimensions or GQA group count")
    if m * h > 1 << 30 or any(not 0 < size <= 1 << 30 for size in k.shape):
        raise ValueError("Attention shape outside supported range")
    if table is None:
        page = 1
        length = k.shape[0] if length is None else index(length)
        capacity = k.shape[0]
    else:
        if length is None:
            raise ValueError("Paged attention requires the logical KV length")
        length = index(length)
        page = k.shape[1]
        table = np.asarray(table)
        if table.ndim != 1 or table.dtype.kind not in "iu":
            raise TypeError("Expected a one-dimensional integer page table")
        capacity = len(table) * page
        used = table[: max(0, (length + page - 1) // page)]
        if np.any(used < 0) or np.any(used >= k.shape[0]):
            raise ValueError("Page outside physical cache")
        table = np.ascontiguousarray(used, dtype=np.int32)
    if not 0 < length <= min(capacity, 1 << 30):
        raise ValueError("Invalid KV length")
    scale = 1 / math.sqrt(d) if scale is None else float(scale)
    if not math.isfinite(scale) or abs(scale) > np.finfo(np.float32).max:
        raise ValueError("Invalid attention scale")
    with ExitStack() as stack:

        def temp(data):
            return _temp(stack, device, data)

        out = temp(q.nbytes)
        lse = temp(4 * m * h) if return_lse else 0
        device._launch(
            "kp_attention",
            m * h,
            temp(q),
            temp(k),
            temp(v),
            temp(table) if table is not None else 0,
            out,
            lse,
            m,
            length,
            h,
            g,
            d,
            page,
            int(bool(causal)),
            scale,
        )
        y = device.read(out, q.size).reshape(q.shape)
        if return_lse:
            return y, device.read(lse, m * h).reshape(m, h)
        return y
