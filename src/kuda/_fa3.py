"""Native building blocks for the explicit FA3 adapter."""

import math
from dataclasses import dataclass

import torch
from torch.autograd.function import once_differentiable
from torch.nn import functional as F

from . import flash_attn as fa2
from ._arch import SUPPORTED
from ._dispatch import launch
from ._driver import capability
from .attention import DIMS, _score_rule
from .paged import _span

if torch.version.hip:
    from ._hip import device_info, launch_fa3_cache

    GQA7_ENABLED = False
else:
    from ._driver import GQA7_ENABLED, launch_fa3_cache

FP8 = torch.float8_e4m3fn
_TAG = {torch.float16: "f16", torch.bfloat16: "b16", FP8: "e4m3", torch.float32: "f32"}
_INPUT = (torch.float16, torch.bfloat16, FP8)
_OUTPUT = (torch.float16, torch.bfloat16, torch.float32)


def _tensor(x, device, dtype):
    return (
        isinstance(x, torch.Tensor)
        and x.device == device
        and x.dtype == dtype
        and x.layout == torch.strided
    )


def _device(device):
    if torch.version.hip and device.type == "cuda":
        device_info(device)
        return
    if device.type != "cuda" or capability(device) not in SUPPORTED:
        raise ValueError("Expected a supported KUDA CUDA device")


def _grid(b, m, h):
    if not (0 < b <= 65535 and 0 < h <= 65535 and 0 <= m < 2**30 and b * m * h < 2**31):
        raise ValueError("FA3 grid out of range")


def _geometry(h, g, d, dv):
    if not (0 < g <= h and h % g == 0 and 0 < d <= 256 and 0 < dv <= 512 and d % 8 == dv % 8 == 0):
        raise ValueError("Expected grouped heads and multiples of 8 for D (8..256) and Dv (8..512)")


def _contiguous(t):
    return None if t is None else t.resolve_neg().contiguous()


def _combine(part, stats, dtype, need_lse, out=None):
    splits, b, m, h, dv = part.shape
    dst = part.new_empty((b, m, h, dv), dtype=dtype) if out is None else out
    lse = stats.new_empty((b, h, m)) if need_lse else None
    if b and m:
        launch(
            "fa3",
            "fa3_combine_" + _TAG[dtype],
            b * m * h,
            128 if dv > 64 else 64 if dv > 32 else 32,
            (_contiguous(part), _contiguous(stats), dst, lse, splits, m, h, dv),
        )
    return dst, lse


def flash_attn_combine(out_partial, lse_partial, out=None, out_dtype=None):
    """Merge FP32 [split,B,S,H,Dv] outputs and [split,B,S,H] log normalizers.

    Returns [B,S,H,Dv] and FP32 [B,S,H]. Empty shards are ignored. Fully
    masked rows have zero output and -inf LSE, including with a supplied out.
    """
    p, s = out_partial, lse_partial
    dtype = torch.float32 if out_dtype is None else out_dtype
    if not isinstance(p, torch.Tensor) or p.ndim != 5 or dtype not in _OUTPUT:
        raise ValueError("Expected [split,B,S,H,Dv] and an FP16, BF16 or FP32 output dtype")
    _device(p.device)
    splits, b, m, h, dv = p.shape
    if not (1 <= splits <= 256 and 1 <= dv <= 512 and h and b * m * h < 2**31):
        raise ValueError("Expected 1..256 splits, 1..512 value channels and a valid merge grid")
    if not all(_tensor(t, p.device, torch.float32) for t in (p, s)) or s.shape != p.shape[:-1]:
        raise ValueError("Expected matching FP32 output and LSE partitions on one device")
    if out is not None and (
        not _tensor(out, p.device, dtype)
        or out.shape != p.shape[1:]
        or out.stride(-1) != 1
        or out.is_neg()
        or any(
            out.untyped_storage().data_ptr() == t.untyped_storage().data_ptr()
            for t in (p, s)
            if t.numel()
        )
    ):
        raise ValueError(
            "out must match the result shape, device and dtype and have distinct storage"
        )
    if out is not None and out.numel() and not out.is_contiguous():
        width = 1
        for step, size in sorted(zip(out.stride(), out.shape)):
            if size > 1:
                if step < width:
                    raise ValueError("Overlapping output entries")
                width += step * (size - 1)
    if torch.is_grad_enabled() and any(t is not None and t.requires_grad for t in (p, s, out)):
        raise RuntimeError("The standalone FA3 merge is inference only")
    use_out = out is not None and out.is_contiguous()
    y, lse = _combine(p, s, dtype, True, out if use_out else None)
    if out is not None and not use_out:
        y = out.copy_(y)
    return y, lse.transpose(1, 2)


@dataclass(frozen=True)
class Options:
    causal: bool
    window: tuple
    chunk: int
    cap: float
    splits: int
    pack: bool | None
    margin: int
    origin: int = -1

    @property
    def mask(self):
        left, right = self.window
        args = left, 0 if self.causal else right, self.chunk, self.cap
        return (*args, self.origin) if torch.version.hip else args

    def plan(self, device, b, m, n, h, g):
        # The grid limit is a concurrency hint, not an exclusive SM reservation.
        limit = 2**31 - 1
        if self.margin:
            available = torch.cuda.get_device_properties(device).multi_processor_count - self.margin
            if available < 1:
                raise ValueError("sm_margin must leave at least one SM available")
            limit = 4 * available
        splits = self.splits or 1
        if not self.splits and m <= 4 and b * m * h <= 64 and n >= 768:
            splits = min(16, (n + 127) // 128)
        return splits, (h != g if self.pack is None else self.pack), limit

    def cache_plan(self, device, b, m, n, h, g, d, dv):
        splits, pack, limit = self.plan(device, b, m, n, h, g)
        if not self.splits and not self.margin and 0 < m <= 4 and d == dv and d in (64, 128):
            # Give short contexts enough CTAs without scaling the FP32 scratch
            # with the entire allocation. At most 16 partitions per query.
            splits = min(16, max(1, (n + 31) // 32), max(1, 512 // (b * m * h)))
        return splits, pack, limit


def options(causal, window, chunk, cap, splits, pack, deterministic, margin):
    _score_rule(window, chunk, cap, causal)
    if type(splits) is not int or not 0 <= splits <= 256:
        raise ValueError("num_splits must be an integer in [0, 256]")
    if type(margin) is not int or margin < 0:
        raise ValueError("sm_margin must be a nonnegative integer")
    if type(deterministic) is not bool or (pack is not None and type(pack) is not bool):
        raise ValueError("Expected boolean deterministic and optional boolean pack_gqa")
    # Both backward kernels use deterministic per-row reductions without atomics.
    return Options(causal, tuple(window), chunk, float(cap), splits, pack, margin)


def _validate(q, k, v, qv, descales, b, scale):
    _device(q.device)
    if (
        q.dtype not in _INPUT
        or any(not _tensor(t, q.device, q.dtype) for t in (q, k, v))
        or k.shape[:-1] != v.shape[:-1]
        or q.size(-1) != k.size(-1)
    ):
        raise ValueError("Expected matching CUDA Q/K/V tensors in FP16, BF16 or FP8 E4M3FN")
    h, d, g, dv = q.size(-2), q.size(-1), k.size(-2), v.size(-1)
    _geometry(h, g, d, dv)
    if qv is not None and (not _tensor(qv, q.device, q.dtype) or qv.shape != (*q.shape[:-1], dv)):
        raise ValueError("qv must match Q with the value head width")
    if q.dtype == FP8:
        if qv is not None:
            raise NotImplementedError("QV requires FP16 or BF16")
        for t in descales:
            if t is not None and (not _tensor(t, q.device, torch.float32) or t.shape != (b, g)):
                raise ValueError("Each descale must be FP32 [batch, KV heads] on the query device")
        if torch.is_grad_enabled() and any(
            t is not None and t.requires_grad for t in (q, k, v, *descales)
        ):
            raise RuntimeError("FP8 attention is inference only")
    elif any(t is not None for t in descales):
        raise NotImplementedError("Descale tensors apply only to FP8 E4M3FN storage")
    scale = (d + (dv if qv is not None else 0)) ** -0.5 if scale is None else float(scale)
    if not math.isfinite(scale) or abs(scale) > 1e10:
        raise ValueError("Invalid scale")
    return scale


def _cache_group(q, k, v, qv, b, m, plan):
    splits, pack, limit = plan
    h, g, d = q.size(-2), k.size(-2), q.size(-1)
    jobs = b * m * h * splits
    if qv is not None or m > 4 or d not in (64, 128) or d != v.size(-1) or jobs > limit:
        return 0
    if q.dtype == FP8:
        # Each lane reads D/32 bytes. Preserve arbitrary valid cache strides
        # and storage offsets by keeping misaligned inputs on the scalar path.
        unit = d // 32
        if any(t.data_ptr() % unit for t in (q, k, v)) or any(
            s % unit for t in (k, v) for s in t.stride()[:3]
        ):
            return 0
    ratio = h // g
    if pack and jobs >= 256 and ratio % 4 == 0:
        return 4
    if pack and jobs >= 64 and ratio % 2 == 0:
        return 2
    return 1


def _gqa7_splits(q, b, m, width, size, g, dv, opts, plan):
    """Choose a static vLLM grid without ever reading lengths from the device."""
    if (
        not GQA7_ENABLED
        or not 1 <= b <= 4
        or m != 1
        or q.shape != (b, 28, 128)
        or (g, dv) != (4, 128)
        or q.dtype != torch.float16
        or size != 16
        or not 2048 <= width * size <= 8192
        or opts.splits
        or opts.margin
        or not plan[1]
        or not opts.causal
        or opts.mask != (-1, 0, 0, 0.0)
        or capability(q.device) != 70
    ):
        return 0
    # Each block uses 28.875 KiB of shared memory and keeps the seven FP32
    # accumulators in registers. Two blocks per SM give 40 splits for a
    # single 28:4 request on TITAN V. Cap the scratch for wider batches.
    sms = torch.cuda.get_device_properties(q.device).multi_processor_count
    return min(40, max(2, 2 * sms // (b * g)))


def _rows(q, k, v, qv, descales, scale, opts, plan, need_lse, cache=None, *, group=0, padded=False):
    h, d, g, dv = q.size(-2), q.size(-1), k.size(-2), v.size(-1)
    splits, pack, limit = plan
    dtype = torch.bfloat16 if q.dtype == FP8 else q.dtype
    if cache is None:
        b, m, n = len(q), q.size(1), k.size(1)
        params = (None,) * 4 + (0,) * 9
        batch, length = b, m
    else:
        table, starts, lengths, pad, m = cache
        if table is None:
            if not group:
                raise ValueError("Implicit dense pages require a grouped cache kernel")
            b, width, size = len(q) // m, 1, k.size(1)
            if type(lengths) is int:
                size, lengths = lengths, None
        else:
            b, width, size = len(table), table.size(1), k.size(1)
            # Only the engine-owned padded path may change the internal
            # split count. Public FA3 plans and partial outputs stay intact.
            if padded and group == 1 and not need_lse and qv is None and pad is None:
                parts = _gqa7_splits(q, b, m, width, size, g, dv, opts, plan)
                if parts:
                    group, splits = 7, parts
        n = 0
        batch, length = 1, len(q)
        if (
            torch.version.hip
            and table is not None
            and starts is not None
            and lengths is not None
            and pad is None
            and size % 16 == 0
            and length
            and _rdna_eligible(q, v, qv, m, opts, plan)
        ):
            y, lse = _rdna_tiles(q, k, v, scale, opts, need_lse, cache)
            return y, lse, None, None
        params = (
            table,
            starts,
            lengths,
            pad,
            width,
            size,
            len(k),
            *k.stride()[:3],
            *v.stride()[:3],
        )
        if not group or splits == 1:
            k, v = _span(k), _span(v)
    total = batch * length
    p = torch.empty((splits, batch, length, h, dv), device=q.device, dtype=torch.float32)
    s = p.new_empty(p.shape[:-1]) if splits > 1 or need_lse else None
    if padded:
        # A captured scheduler may leave trailing token slots unassigned.
        # Unwritten partials must contribute nothing to a subsequent merge.
        p.zero_()
        if s is not None:
            s.fill_(-math.inf)
    if total and group and splits > 1:
        # Each split keeps an FP32 numerator and LSE. The bridge reuses
        # the same checked strides and launches the normal merge in order.
        y = q.new_empty((1, total, h, dv), dtype=dtype)
        lse = p.new_empty((1, h, total)) if need_lse else None
        launch_fa3_cache(
            f"fa3_cache_{_TAG[q.dtype]}_{d}_{group}",
            _TAG[dtype],
            (q, k, v, *descales, p, s, *params[:4], y, lse),
            (b, m, h, g, total, splits, d, group, *opts.mask[:3], *params[4:]),
            scale,
            opts.cap,
        )
        return y, lse, p, s
    if total and group:
        launch(
            "fa3",
            f"fa3_cache_{_TAG[q.dtype]}_{d}_{group}",
            b * m * h * splits // group,
            256,
            (q, k, v, *descales, p, s, b, m, h, g, total, splits, scale, *opts.mask, *params),
        )
    elif total:
        name = "fa3_rows_" + _TAG[q.dtype] + ("_wide" if max(d, dv) > 128 else "")
        launch(
            "fa3",
            name,
            min(limit, (b * m * h * splits + 3) // 4),
            128,
            (
                q,
                k,
                v,
                qv,
                *descales,
                p,
                s,
                b,
                m,
                n,
                h,
                g,
                d,
                dv,
                total,
                splits,
                int(pack),
                scale,
                *opts.mask,
                *params,
            ),
        )
    if splits == 1:
        return p[0].to(dtype), s[0].transpose(1, 2).contiguous() if need_lse else None, None, None
    y, lse = _combine(p, s, dtype, need_lse)
    return y, lse, p, s


def _rdna_eligible(q, v, qv, m, opts, plan):
    return (
        m >= 16
        and qv is None
        and q.dtype in (torch.float16, torch.bfloat16)
        and q.size(-1) == v.size(-1)
        and q.size(-1) in (64, 128)
        and not opts.margin
        and plan[0] == 1
    )


def _rdna_tiles(q, k, v, scale, opts, need_lse, cache=None):
    """One wave per 16 queries, with either contiguous or scheduler-owned keys."""
    h, d, g = q.size(-2), q.size(-1), k.size(-2)
    if cache is None:
        b, m, n = len(q), q.size(1), k.size(1)
        y = torch.empty_like(q)
        params = (None,) * 3 + (0,) * 9
    else:
        table, starts, lengths, _, m = cache
        b, n = len(table), 0
        y = q.new_zeros((1, len(q), h, d))
        params = (
            table,
            starts,
            lengths,
            table.size(1),
            k.size(1),
            len(k),
            *k.stride()[:3],
            *v.stride()[:3],
        )
        k, v = _span(k), _span(v)
    stats = y.new_full(y.shape[:-1], -math.inf, dtype=torch.float32) if need_lse else None
    launch(
        "fa3",
        f"fa3_rdna_{_TAG[q.dtype]}_{d}",
        ((m + 15) // 16, h, b),
        32,
        (q, k, v, y, stats, m, n, h, g, y.size(0) * y.size(1), scale, *opts.mask, *params),
    )
    return y, stats.transpose(1, 2).contiguous() if need_lse else None


def _tile_name(q, k, v, qv, opts, plan):
    """Choose a vectorized BSHD pipeline or leave the call to the general path."""
    m, n, d, dv = q.size(1), k.size(1), q.size(-1), v.size(-1)
    if torch.version.hip:
        return "rdna" if n and _rdna_eligible(q, v, qv, m, opts, plan) else None
    if (
        not m
        or not n
        or opts.margin
        or q.dtype == torch.bfloat16
        or ((m + 15) // 16) * plan[0] >= 2**31
    ):
        return None
    if q.dtype == torch.float16 and d == 64 and dv in (256, 512):
        return f"fa3_qv_{dv}"
    if qv is not None or d != dv or d not in DIMS:
        return None
    simple = (
        d in (64, 128)
        and plan[0] == 1
        and not opts.chunk
        and not opts.cap
        and opts.window == (-1, -1)
    )
    mode = "fast" if simple else "prefetch"
    return f"fa3_{mode}_{_TAG[q.dtype]}_{d}"


def _vector(t):
    x = _contiguous(t)
    return x.clone() if x is not None and x.data_ptr() % 16 else x


def _tiles(name, q, k, v, qv, descales, scale, opts, plan, need_lse):
    if name == "rdna":
        return _rdna_tiles(q, k, v, scale, opts, need_lse)
    b, m, h, _ = q.shape
    _, n, g, dv = v.shape
    splits, pack, _ = plan
    wide = name.startswith("fa3_qv_")
    size = 16 if wide else 64
    cols = ((m + size - 1) // size) * splits
    group = h // g if pack and cols * (h // g) < 2**31 else 1
    dtype = torch.bfloat16 if q.dtype == FP8 else q.dtype
    p = q.new_empty((splits, b, m, h, dv), dtype=torch.float32) if splits > 1 else None
    s = q.new_empty((splits, b, m, h), dtype=torch.float32) if splits > 1 or need_lse else None
    y = q.new_empty((b, m, h, dv), dtype=dtype) if splits == 1 else None
    extra = (qv,) if wide else descales
    launch(
        "fa3",
        name,
        (cols * group, h // group, b),
        128,
        (q, k, v, *extra, y, p, s, m, n, h, g, splits, scale, *opts.mask),
    )
    if splits > 1:
        return _combine(p, s, dtype, need_lse)
    return y, s[0].transpose(1, 2).contiguous() if need_lse else None


class _Dense(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, qv, descales, scale, opts, plan, want_lse, kernel):
        grad = any(ctx.needs_input_grad[:4])
        if kernel:
            y, lse = _tiles(kernel, q, k, v, qv, descales, scale, opts, plan, want_lse or grad)
        else:
            y, lse, _, _ = _rows(q, k, v, qv, descales, scale, opts, plan, want_lse or grad)
        if grad:
            ctx.save_for_backward(q, k, v, qv, y, lse)
            ctx.args = (scale, *opts.mask)
        if want_lse:
            ctx.mark_non_differentiable(lse)
            return y, lse
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, dy, *_):
        q, k, v, qv, y, lse = ctx.saved_tensors
        b, m, h, d = q.shape
        _, n, g, _ = k.shape
        dv = v.size(-1)
        inputs = (q, k, v, qv, y, lse, _contiguous(dy))
        args = (m, n, h, g, d, dv, *ctx.args)
        dq = dk = dv_out = dqv = None
        if ctx.needs_input_grad[0] or ctx.needs_input_grad[3]:
            dq = torch.empty_like(q)
            dqv = torch.empty_like(qv) if qv is not None else None
            if m:
                launch(
                    "fa3",
                    "fa3_grad_query_" + _TAG[q.dtype],
                    ((m + 3) // 4, h, b),
                    128,
                    (*inputs, dq, dqv, *args),
                )
        if ctx.needs_input_grad[1] or ctx.needs_input_grad[2]:
            dk, dv_out = torch.empty_like(k), torch.empty_like(v)
            if n:
                launch(
                    "fa3",
                    "fa3_grad_kv_" + _TAG[q.dtype],
                    ((n + 3) // 4, g, b),
                    128,
                    (*inputs, dk, dv_out, *args),
                )
        return dq, dk, dv_out, dqv, None, None, None, None, None, None


def _standard(q, k, v, qv, opts):
    return (
        not torch.version.hip
        and qv is None
        and q.dtype != FP8
        and q.size(-1) in DIMS
        and k.shape == v.shape
        and opts.pack is None
        and not opts.margin
    )


def dense(q, k, v, qv, descales, scale, opts, lse):
    if any(t.ndim != 4 for t in (q, k, v)) or len(q) != len(k):
        raise ValueError("Expected BSHD queries and keys with a common batch")
    b, m, h, _ = q.shape
    _, n, g, _ = k.shape
    _grid(b, m, h)
    _grid(b, n, g)
    scale = _validate(q, k, v, qv, descales, b, scale)
    plan = opts.plan(q.device, b, m, n, h, g)
    kernel = _tile_name(q, k, v, qv, opts, plan)
    training = torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, v))
    if m and n and plan[0] == 1 and _standard(q, k, v, qv, opts) and (training or not kernel):
        return fa2._dense(
            q,
            k,
            v,
            scale,
            opts.causal,
            lse,
            window_size=opts.window,
            attention_chunk=opts.chunk,
            softcap=opts.cap,
        )
    return _Dense.apply(
        *map(_vector if kernel else _contiguous, (q, k, v, qv)),
        tuple(map(_contiguous, descales)),
        scale,
        opts,
        plan,
        lse,
        kernel,
    )


def varlen(q, k, v, cuq, cuk, maxq, maxk, usedq, usedk, qv, descales, scale, opts, lse):
    if any(t.ndim != 3 for t in (q, k, v)):
        raise ValueError("Expected THD variable-length Q/K/V")
    starts, qlens = fa2._segments(cuq, usedq, len(q), maxq, q.device)
    ends, klens = fa2._segments(cuk, usedk, len(k), maxk, k.device)
    if len(starts) != len(ends):
        raise ValueError("Unequal sequence counts")
    scale = _validate(q, k, v, qv, descales, len(qlens), scale)
    results, stats = [], []
    for i, (m, n) in enumerate(zip(qlens, klens, strict=True)):
        a, c = starts[i], ends[i]
        pad = starts[i + 1] - a - m
        scales = tuple(None if x is None else x[i : i + 1] for x in descales)
        part = dense(
            q[None, a : a + m],
            k[None, c : c + n],
            v[None, c : c + n],
            None if qv is None else qv[None, a : a + m],
            scales,
            scale,
            opts,
            lse,
        )
        if lse:
            part, row = part
            stats.append(F.pad(row[0], (0, pad), value=-torch.inf) if pad else row[0])
        results.append(F.pad(part[0], (0, 0, 0, 0, 0, pad)) if pad else part[0])
    out = torch.cat(results)
    return (out, torch.cat(stats, dim=1)) if lse else out
