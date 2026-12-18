"""Optional projection schedule for dense Qwen3.5 ticket routing."""

import torch

from ._driver import launch
from .quant import PackedWeight
from .qwen35 import _project

BUCKETS = (32, 48, 64)


def _eligible(weight):
    return (
        isinstance(weight, PackedWeight)
        and weight.format in (42, 52, 62)
        and weight.n >= 1024
        and weight.n % 64 == 0
        and weight.k % 256 == 0
    )


class RouteTiles:
    """Own the additional Q4_K projection copies for the lifetime of every graph.

    The original packed weights remain intact for public generation and uncaptured
    suffixes. Permute only 64-weight stripes and 256-weight metadata blocks.
    """

    def __init__(self, layers):
        self.gates = {}
        for layer in layers:
            w = layer.gate_up
            if _eligible(w) and w.format == 42:
                codes = w.codes.view(w.n, w.k // 64, 32).transpose(0, 1).contiguous()
                meta = w.scales.transpose(0, 1).contiguous()
                self.gates[id(w)] = codes, meta

    def __call__(self, weight, x, adaptive):
        m = x.size(0)
        if not (adaptive and m in BUCKETS and _eligible(weight)):
            return _project(weight, x, adaptive)
        n, k = weight.n, weight.k
        gate = self.gates.get(id(weight))
        if m == 32 and gate is None:
            return _project(weight, x, adaptive)
        if (
            x.shape != (m, k)
            or x.dtype != torch.float16
            or x.device != weight.device
            or not x.is_contiguous()
            or x.data_ptr() % 16
        ):
            raise ValueError("Routing requires an aligned contiguous FP16 activation matrix")
        if gate is not None:
            codes, meta = gate
            symbol = f"route_gate_{m}"
            threads = {32: 128, 48: 96, 64: 256}[m]
        else:
            codes, meta = weight.codes, weight.scales
            symbol = f"route_{weight.format}_{m}"
            threads = 96 if m == 48 else 128
        groups = n // 64
        count = 1
        while groups * count < 256 and count < 16 and count * 256 <= k:
            count *= 2
        if gate is not None and m == 64 and 256 <= groups < 512:
            count = 2
        tmp = (
            torch.empty((count, m, n), device=x.device, dtype=torch.float32) if count > 1 else None
        )
        out = x.new_empty((m, n))
        launch("router_mm", symbol, (groups, 1, count), threads, (codes, meta, x, out, tmp, n, k))
        if tmp is not None:
            launch("prefill", "merge_mm", (m * n + 255) // 256, 256, (tmp, None, out, m, n, count))
        return out
