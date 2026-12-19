"""Checked KV cache extensions and KUDA's opaque FA3 scheduling tensor."""

from dataclasses import dataclass
from itertools import pairwise

import torch

from . import _fa3 as core
from . import flash_attn as fa2
from ._dispatch import preload
from ._driver import capability

_MAGIC = 0x4B554441
_VERSION = 1


def _signature(
    device,
    dtype,
    h,
    g,
    d,
    dv,
    capacity,
    page_size,
    opts,
    previous,
    qlens,
    additions,
    pad,
    packed,
    packed_new,
):
    return [
        _MAGIC,
        _VERSION,
        -1102 if torch.version.hip else capability(device),
        device.index,
        core._INPUT.index(dtype),
        h,
        g,
        d,
        dv,
        capacity,
        page_size or 0,
        int(opts.causal),
        *opts.window,
        opts.chunk,
        int(opts.cap > 0),
        opts.splits,
        -1 if opts.pack is None else int(opts.pack),
        opts.margin,
        int(packed),
        int(packed_new),
        len(qlens),
        *previous,
        *qlens,
        *additions,
        *pad,
    ]


def _counts(cu, b, bound, device):
    if cu is None:
        return [bound] * b
    offsets = fa2._offsets(cu, None, bound, device)
    if len(offsets) != b + 1:
        raise ValueError("Expected one sequence per request")
    return [z - a for a, z in pairwise(offsets)]


def _active_plan(opts, device, h, g, d, dv, previous, qlens, additions, pad):
    # Base splits on the longest active prefix. Validate the same choice on
    # reuse so a modified plan cannot silently bypass a requested SM margin.
    active = max(i + a - p for i, a, p in zip(previous, additions, pad, strict=True))
    return opts.cache_plan(device, len(qlens), max(qlens), active, h, g, d, dv)


def schedule(b, m, n, h, g, d, lengths, dtype, dv, cuq, cuk, leftpad, page, new, opts):
    if not isinstance(lengths, torch.Tensor) or dtype not in core._INPUT:
        raise ValueError("Expected CUDA cache lengths and a supported storage dtype")
    device = lengths.device
    core._device(device)
    if any(type(x) is not int for x in (b, m, n, h, g, d, dv, new)) or not (
        0 < n < 2**31 and 0 <= new <= n
    ):
        raise ValueError("Invalid FA3 scheduler dimensions")
    core._grid(b, m, h)
    core._geometry(h, g, d, dv)
    if page is not None and (type(page) is not int or page <= 0 or n % page):
        raise ValueError("page_size must divide the capacity")
    previous = fa2._vector(lengths, b, device, "cache_seqlens").tolist()
    pad = [0] * b if leftpad is None else fa2._vector(leftpad, b, device, "cache_leftpad").tolist()
    qlens = _counts(cuq, b, m, device)
    additions = _counts(cuk, b, new if cuk is None or new else n, device)
    if any(p < 0 or p > i or i + a > n for p, i, a in zip(pad, previous, additions, strict=True)):
        raise ValueError("Invalid cache lengths, padding or append size")
    signature = _signature(
        device,
        dtype,
        h,
        g,
        d,
        dv,
        n,
        page,
        opts,
        previous,
        qlens,
        additions,
        pad,
        cuq is not None,
        cuk is not None,
    )
    splits, pack, limit = _active_plan(opts, device, h, g, d, dv, previous, qlens, additions, pad)
    return torch.tensor([*signature, m, splits, int(pack), limit], device=device, dtype=torch.int32)


def _layout(t):
    if (
        t.ndim != 4
        or t.layout != torch.strided
        or min(t.shape) < 1
        or t.stride(-1) != 1
        or t.is_neg()
        or any(not 0 < s < 2**31 for s in t.stride())
    ):
        raise ValueError("Expected strided pages with a contiguous channel dimension")
    if t.is_contiguous():
        return t.numel()
    span = 1
    for step, count in sorted(zip(t.stride(), t.shape)):
        if count > 1:
            if step < span:
                raise ValueError("Overlapping cache entries")
            span += step * (count - 1)
    return span


def _storage(t):
    return t.untyped_storage().data_ptr()


@dataclass(frozen=True)
class Cache:
    opts: core.Options
    qv: torch.Tensor | None
    descales: tuple
    metadata: torch.Tensor | None

    @staticmethod
    def layout(k, v):
        core._device(k.device)
        kspan, vspan = _layout(k), _layout(v)
        if (
            not core._tensor(v, k.device, k.dtype)
            or k.dtype not in core._INPUT
            or k.shape[:-1] != v.shape[:-1]
            or len(k) * k.size(1) >= 2**31
        ):
            raise ValueError("Incompatible cache geometry")
        if _storage(k) == _storage(v):
            # Permit K/V from a split contiguous or regularly interleaved allocation.
            offset = abs(k.storage_offset() - v.storage_offset())
            lo, high = (k, v) if k.storage_offset() <= v.storage_offset() else (v, k)
            if lo.storage_offset() + (kspan if lo is k else vspan) > high.storage_offset():
                if k.shape != v.shape or k.stride() != v.stride():
                    raise ValueError("Overlapping K and V cache storage")
                span = 1
                for step, count in sorted([*zip(k.stride(), k.shape), (offset, 2)]):
                    if count > 1:
                        if step < span:
                            raise ValueError("Overlapping K and V cache storage")
                        span += step * (count - 1)
        return k.shape

    def read_dense(self, q, k, v, lengths, scale):
        """Use the checked identity mapping without launching metadata operations."""
        b, m, h, d = q.shape
        if (
            self.metadata is not None
            or self.qv is not None
            or m > 4
            or d not in (64, 128)
            or d != v.size(-1)
        ):
            return None
        core._grid(b, m, h)
        scale = core._validate(q, k, v, None, self.descales, b, scale)
        n, g = k.shape[1:3]
        lengths = n if lengths is None else lengths
        if type(lengths) is int:
            shortest = longest = lengths
        else:
            lengths = fa2._vector(lengths, b, q.device, "cache_seqlens").resolve_neg()
            active = lengths.tolist()
            shortest, longest = min(active), max(active)
        if shortest < 0 or longest > n:
            raise ValueError("Invalid cache length")
        plan = self.opts.cache_plan(q.device, b, m, longest, h, g, d, d)
        query = core._contiguous(q.reshape(b * m, h, d))
        group = core._cache_group(query, k, v, None, b, m, plan)
        if not group:
            return None
        extra = tuple(map(core._contiguous, self.descales))
        y, *_ = core._rows(
            query,
            k,
            v,
            None,
            extra,
            scale,
            self.opts,
            plan,
            False,
            (None, None, lengths, None, m),
            group=group,
        )
        return y.view_as(q)

    def run(
        self,
        q,
        flat_q,
        k,
        v,
        table,
        starts,
        lengths,
        pad,
        bound,
        new_k,
        new_v,
        slots,
        previous,
        qlens,
        additions,
        scale,
        lse,
        *,
        packed,
        paged,
        maxq,
        packed_new,
    ):
        b, h, g, d, dv = len(table), q.size(-2), k.size(-2), k.size(-1), v.size(-1)
        core._grid(b, bound, h)
        scale = core._validate(q, k, v, self.qv, self.descales, b, scale)
        if torch.is_grad_enabled() and self.qv is not None and self.qv.requires_grad:
            raise RuntimeError("KV cache attention is inference only")
        capacity = table.size(1) * k.size(1)
        if self.metadata is None:
            length = max(i + a for i, a in zip(previous, additions, strict=True))
            plan = self.opts.cache_plan(q.device, b, bound, length, h, g, d, dv)
        else:
            pads = [0] * b if pad is None else pad.tolist()
            expected = _signature(
                q.device,
                q.dtype,
                h,
                g,
                d,
                dv,
                capacity,
                k.size(1) if paged else None,
                self.opts,
                previous,
                qlens,
                additions,
                pads,
                packed,
                packed_new,
            )
            meta = self.metadata
            if not core._tensor(meta, q.device, torch.int32) or meta.shape != (len(expected) + 4,):
                raise ValueError("Expected KUDA scheduler metadata for this batch and device")
            values = meta.tolist()
            m = values[-4]
            plan = _active_plan(self.opts, q.device, h, g, d, dv, previous, qlens, additions, pads)
            if (
                values[:-4] != expected
                or not max(qlens) <= m < 2**30
                or (maxq is not None and maxq != m)
                or (not packed and m != bound)
                or tuple(values[-3:]) != plan
            ):
                raise ValueError("Stale or incompatible KUDA scheduler metadata")
        if slots is not None:
            for source in (new_k, new_v, self.qv, *self.descales, table, starts, lengths, pad):
                if (
                    source is not None
                    and source.numel()
                    and _storage(source) in (_storage(k), _storage(v))
                ):
                    raise ValueError("Cache updates require distinct input storage")
        qv = self.qv.reshape(-1, h, dv) if self.qv is not None else None
        extra = tuple(map(core._contiguous, self.descales))
        query = core._contiguous(flat_q)
        qv = core._contiguous(qv)
        group = core._cache_group(query, k, v, qv, b, bound, plan)
        pages = (
            core._contiguous(table),
            core._contiguous(starts),
            core._contiguous(lengths),
            core._contiguous(pad),
            bound,
        )
        if slots is not None:
            # Resolve the image before changing a live prefix. A stale or
            # partial offline build must not lead to a half-completed append.
            preload(q.device, ("fa3",))
            # Copy E4M3 bytes without relying on PyTorch FP8 indexing kernels.
            block, index = slots // k.size(1), slots % k.size(1)
            for dst, src in ((k, new_k), (v, new_v)):
                if dst.dtype == core.FP8:
                    dst, src = dst.view(torch.uint8), src.view(torch.uint8)
                dst[block, index] = src
        y, stats, p, s = core._rows(
            query, k, v, qv, extra, scale, self.opts, plan, lse, pages, group=group
        )
        y = y.view(*q.shape[:-1], dv)
        if not lse:
            return y
        if packed:
            stats = stats[0]
            if p is not None:
                p = p[:, 0].transpose(1, 2)
                s = s[:, 0].transpose(1, 2)
        else:
            m = q.size(1)
            stats = stats.view(h, b, m).transpose(0, 1).contiguous()
            if p is not None:
                p = p.view(plan[0], b, m, h, dv).transpose(2, 3)
                s = s.view(plan[0], b, m, h).transpose(2, 3)
        return y, stats, p, s
