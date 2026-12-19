"""Inference over a paged KV cache, independent of the owning scheduler.

Queries are concatenated by request. Cache tensors have logical shape
[physical blocks, page size, KV heads, head dimension]. Pages may be
shared for reads. The scheduler must privatize a page before overwriting it.
"""

import math

import torch

from ._arch import NATIVE_BF16, SUPPORTED
from ._dispatch import launch
from ._driver import capability, launch_paged
from .attention import DIMS, _aligned, _score_rule

_INT_MAX = (1 << 31) - 1


def _span(t):
    # Pass the underlying storage, not a contiguous *copy* of a cache slice.
    # as_strided also checks storage bounds on interleaved K/V and HND layouts.
    n = 1 + sum((size - 1) * stride for size, stride in zip(t.shape, t.stride()))
    return t.as_strided((n,), (1,))


def _cache(k, v):
    if (
        not k.is_cuda
        or k.layout != torch.strided
        or v.layout != torch.strided
        or k.ndim != 4
        or min(k.shape) < 1
        or k.shape != v.shape
        or k.dtype != v.dtype
        or k.dtype not in (torch.float16, torch.bfloat16)
        or k.device != v.device
        or k.stride() != v.stride()
        or k.stride(-1) != 1
        or any(t.is_neg() or t.data_ptr() % 16 for t in (k, v))
        or any(i % 8 or i > _INT_MAX or i < 1 for i in k.stride()[:-1])
    ):
        raise ValueError("Expected aligned K/V pages with matching sizes, dtype and strides")
    blocks, size, g, d = k.shape
    if d not in DIMS or g > 65535 or blocks * size > _INT_MAX:
        raise ValueError("Invalid page geometry")
    if torch.version.hip:
        from ._hip import device_info

        device_info(k.device)
    elif capability(k.device) not in SUPPORTED:
        raise ValueError("Paged attention requires a supported KUDA target")
    # Verify non-overlapping coordinates, including two views of one allocation.
    axes = list(zip(k.stride(), k.shape))
    if k.untyped_storage().data_ptr() == v.untyped_storage().data_ptr():
        axes.append((abs(k.storage_offset() - v.storage_offset()), 2))
    width = 1
    for step, count in sorted(axes):
        if count > 1:
            if step < width:
                raise ValueError("Overlapping cache entries")
            width += step * (count - 1)
    return blocks, size, g, d


def _indices(x, ndim, device, name, *, wide=False):
    if (
        x.device != device
        or x.layout != torch.strided
        or x.ndim != ndim
        or x.dtype not in ((torch.int32, torch.int64) if wide else (torch.int32,))
    ):
        raise ValueError(
            f"Expected {name} on the cache device with {ndim} dimensions and "
            + ("int32/int64" if wide else "int32")
            + " dtype"
        )
    return x.resolve_neg().contiguous()


def _source(t, cache, g, d):
    if (
        t.ndim != 3
        or t.device != cache.device
        or t.dtype != cache.dtype
        or t.shape[1:] != (g, d)
        or t.layout != torch.strided
    ):
        raise ValueError("Expected [tokens, KV heads, width] keys and values matching cache")
    if t.stride()[1:] != (d, 1) or t.stride(0) % 8 or t.stride(0) < g * d or t.stride(0) > _INT_MAX:
        t = t.contiguous()
    if t.is_neg() or t.data_ptr() % 16:
        t = t.resolve_neg().clone(memory_format=torch.contiguous_format)
    return t


def _prepare_write(key, value, key_cache, value_cache, slot_mapping, g, d):
    slots = _indices(slot_mapping, 1, key_cache.device, "slot_mapping", wide=True).long()
    k = _source(key, key_cache, g, d)
    v = _source(value, value_cache, g, d)
    n = slots.numel()
    if n != len(k) or n != len(v) or n > _INT_MAX:
        raise ValueError("One slot per K/V pair required")
    if any(
        t.untyped_storage().data_ptr() == c.untyped_storage().data_ptr()
        for t in (k, v)
        for c in (key_cache, value_cache)
    ):
        raise ValueError("Cache write source must not alias its destination")
    return k, v, slots


def cache_write(key, value, key_cache, value_cache, slot_mapping, *, validate=True):
    """Scatter K/V into unique physical slots. -1 means skip a padded token.

    Validation synchronizes to reject invalid or duplicate assignments. Only
    disable it for scheduler-owned, prevalidated metadata or CUDA graph capture.
    """
    blocks, size, g, d = _cache(key_cache, value_cache)
    k, v, slots = _prepare_write(key, value, key_cache, value_cache, slot_mapping, g, d)
    n = len(slots)
    if not n:
        return
    if validate:
        ids = [slot for slot in slots.tolist() if slot != -1]
        if any(i < 0 or i >= blocks * size for i in ids) or len(set(ids)) != len(ids):
            raise ValueError("Invalid or duplicate slot")
    _write(k, v, slots, key_cache, value_cache)


def _write(k, v, slots, key_cache, value_cache):
    blocks, size, g, d = key_cache.shape
    n = len(slots)
    if not n:
        return
    launch(
        "fa3" if torch.version.hip else "attention",
        "cache_write",
        n,
        128,
        (
            _span(k),
            _span(v),
            _span(key_cache),
            _span(value_cache),
            slots,
            n,
            g,
            d,
            size,
            blocks,
            *key_cache.stride()[:3],
            k.stride(0),
            v.stride(0),
        ),
    )


def _validate(starts, lengths, table, n, max_query, size, blocks, leftpad=None):
    offsets = starts.tolist()
    if offsets[0] != 0 or offsets[-1] != n:
        raise ValueError("query_start_loc must cover all query tokens")
    pads = [0] * len(lengths) if leftpad is None else leftpad.tolist()
    for b, (length, pages, pad) in enumerate(
        zip(lengths.tolist(), table.tolist(), pads, strict=True)
    ):
        nq = offsets[b + 1] - offsets[b]
        if (
            not 0 <= nq <= max_query
            or not 0 <= pad <= length <= len(pages) * size
            or (leftpad is None and length < nq)
        ):
            raise ValueError("Invalid query or context length")
        active = pages[pad // size : (length + size - 1) // size] if pad < length else []
        if any(not 0 <= block < blocks for block in active):
            raise ValueError("Invalid physical page in active cache prefix")


def _prepare_read(
    query,
    key_cache,
    block_table,
    query_start_loc,
    seq_lens,
    max_query_len,
    scale,
    causal,
    size,
    g,
    d,
):
    if (
        query.ndim != 3
        or query.dtype != key_cache.dtype
        or query.device != key_cache.device
        or query.layout != torch.strided
        or query.size(2) != d
        or not 0 < query.size(1) <= 65535
        or query.size(1) % g
        or query.size(0) > _INT_MAX
    ):
        raise ValueError("Invalid query layout, head grouping, dtype or device")
    q = _aligned(query)
    n = len(q)
    table = _indices(block_table, 2, q.device, "block_table")
    starts = _indices(query_start_loc, 1, q.device, "query_start_loc")
    lengths = _indices(seq_lens, 1, q.device, "seq_lens")
    batch, width = table.shape
    if (
        not 0 < batch <= 65535
        or len(starts) != batch + 1
        or len(lengths) != batch
        or not 0 < width * size <= _INT_MAX
    ):
        raise ValueError("Invalid paged attention metadata shape")
    bound = max(n, 1) if max_query_len is None else max_query_len
    factor = d**-0.5 if scale is None else float(scale)
    if not isinstance(bound, int) or not 0 < bound <= _INT_MAX:
        raise ValueError("Expected a positive max_query_len upper bound")
    if not isinstance(causal, bool) or not math.isfinite(factor) or abs(factor) > 1e10:
        raise ValueError("Invalid causality or scale")
    return q, table, starts, lengths, bound, factor


def _plan(q, bound, capacity, splits=None):
    n, heads, d = q.shape
    if splits is None:
        # A static upper bound keeps the graph valid as the context grows.
        # Limit the scratch and CTA count for already wide batches.
        splits = 1
        if bound <= 4 and n * heads <= 64 and capacity >= 768:
            splits = min(16, (capacity + 127) // 128)
    if type(splits) is not int or not 1 <= splits <= 32 or (bound > 4 and splits != 1):
        raise ValueError("Use 1..32 splits for short decode or 1 for prefill")
    if splits > 1:
        parts = torch.zeros((n, heads, splits, d + 2), device=q.device, dtype=torch.float32)
        return "split", bound * splits, 256, parts
    if bound <= 4:
        return "decode", bound, 256, None
    return "prefill", (bound + 63) // 64, 128, None


def _short_read(q, keys, values, table, starts, lengths, bound, factor, output=None):
    """Single-workgroup causal read for small, engine-owned HIP batches."""
    blocks, size, g, d = keys.shape
    n, h, _ = q.shape
    b, width = table.shape
    if (
        output is None
        or output.shape != q.shape
        or output.dtype != q.dtype
        or output.device != q.device
        or not output.is_contiguous()
        or output.is_neg()
        or output.requires_grad
        or any(
            output.untyped_storage().data_ptr() == t.untyped_storage().data_ptr()
            for t in (q, keys, values, table, starts, lengths)
        )
    ):
        output = torch.empty_like(q)
    tag = "b16" if q.dtype == torch.bfloat16 else "f16"
    launch(
        "short",
        f"fa3_short_{tag}_{d}",
        n * h,
        256,
        (
            q,
            _span(keys),
            _span(values),
            output,
            table,
            starts,
            lengths,
            b,
            n,
            h,
            g,
            bound,
            width,
            size,
            blocks,
            *keys.stride()[:3],
            factor,
        ),
    )
    return output


def _scheduled_attention(
    query,
    key,
    value,
    keys,
    values,
    slots,
    table,
    starts,
    lengths,
    bound,
    scale,
    *,
    window_size=(-1, -1),
    softcap=0.0,
    fa3=False,
    short_decode=False,
    output=None,
):
    """Checked tensor geometry with lengths and page assignments owned by the engine."""
    rule = _score_rule(window_size, 0, softcap, True)
    blocks, size, g, d = _cache(keys, values)
    k, v, slots = _prepare_write(key, value, keys, values, slots, g, d)
    q, table, starts, lengths, bound, factor = _prepare_read(
        query,
        keys,
        table,
        starts,
        lengths,
        bound,
        scale,
        True,
        size,
        g,
        d,
    )
    n, heads, _ = q.shape
    batch, width = table.shape
    if fa3 and (bound > 4 or d not in (64, 128)):
        raise ValueError("FA3 page reads require at most four queries and width 64 or 128")
    if torch.version.hip:
        if torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, v, keys, values)):
            raise RuntimeError("Paged attention is inference only")
        single = (
            short_decode
            and fa3
            and not rule
            and 0 < n <= 32
            and batch <= 8
            and width * size <= 2048
            and len(slots) <= n
        )
        if single:
            from ._hip import preload

            preload(q.device, ("short",))
        _write(k, v, slots, keys, values)
        if single:
            return _short_read(q, keys, values, table, starts, lengths, bound, factor, output)
        return _read(
            q, keys, values, table, starts, lengths, bound, factor, True, False, None, rule
        )
    if fa3:
        from . import _fa3

        if torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, v, keys, values)):
            raise RuntimeError("Paged attention is inference only")
        if not n:
            return torch.zeros_like(q)
        opts = _fa3.options(True, window_size, 0, softcap, 0, None, False, 0)
        plan = opts.cache_plan(q.device, batch, bound, width * size, heads, g, d, d)
        group = _fa3._cache_group(q, keys, values, None, batch, bound, plan)
        if not group:
            raise ValueError("FA3 page grid out of range")
        # vLLM owns the block table and device lengths. Do not read scheduler
        # state on the host, including during CUDA graph capture and replay.
        _write(k, v, slots, keys, values)
        y = _fa3._rows(
            q,
            keys,
            values,
            None,
            (None,) * 3,
            factor,
            opts,
            plan,
            False,
            (table, starts, lengths, None, bound),
            group=group,
            padded=True,
        )[0]
        return y.view_as(q)
    if rule or _wide(q):
        if torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, v, keys, values)):
            raise RuntimeError("Paged attention is inference only")
        if n:
            _write(k, v, slots, keys, values)
        return _read(
            q, keys, values, table, starts, lengths, bound, factor, True, False, None, rule
        )
    out = torch.zeros_like(q)
    if n:
        tag = "bf16" if q.dtype == torch.bfloat16 else "f16"
        path, _, _, parts = _plan(q, bound, width * size)
        launch_paged(
            f"paged_{path}_{tag}_{d}",
            (q, k, v, keys, values, out, slots, table, starts, lengths),
            (
                n,
                len(slots),
                heads,
                g,
                d,
                batch,
                width,
                size,
                blocks,
                *keys.stride()[:3],
                k.stride(0),
                v.stride(0),
                bound,
            ),
            factor,
            tag,
            parts,
        )
    return out


def paged_attention(
    query,
    key_cache,
    value_cache,
    block_table,
    query_start_loc,
    seq_lens,
    *,
    max_query_len=None,
    scale=None,
    causal=True,
    return_lse=False,
    validate=True,
    splits=None,
    window_size=(-1, -1),
    attention_chunk=0,
    softcap=0.0,
    cache_leftpad=None,
):
    """Read a batch of [total queries, heads, width] from a paged KV cache.

    seq_lens includes new tokens. Causality is bottom-right aligned per sequence.
    With cache_leftpad, only [cache_leftpad, seq_lens) is visible per row.
    Scores use logical coordinates after removing padding. Rows with no keys
    have zero output and -inf LSE. LSE has shape [tokens, heads].
    With validate=False the scheduler supplies monotone starts, valid tables and
    a max_query_len upper bound. No host data reads are needed in that mode.
    Short decode may split long contexts into independent FP32 softmax states.
    Local radii and chunk indices use each request's bottom-right alignment.
    Use splits=1 to disable this or 2..32 for an explicit decode schedule.
    """
    rule = _score_rule(window_size, attention_chunk, softcap, causal)
    blocks, size, g, d = _cache(key_cache, value_cache)
    q, table, starts, lengths, bound, factor = _prepare_read(
        query,
        key_cache,
        block_table,
        query_start_loc,
        seq_lens,
        max_query_len,
        scale,
        causal,
        size,
        g,
        d,
    )
    if cache_leftpad is not None:
        cache_leftpad = _indices(cache_leftpad, 1, q.device, "cache_leftpad")
        if cache_leftpad.shape != lengths.shape:
            raise ValueError("One left padding value per request required")
        rule = rule or (-1, 0 if causal else -1, 0, 0.0)
    if validate:
        _validate(starts, lengths, table, len(q), bound, size, blocks, cache_leftpad)
    return _read(
        q,
        key_cache,
        value_cache,
        table,
        starts,
        lengths,
        bound,
        factor,
        causal,
        return_lse,
        splits,
        rule,
        cache_leftpad,
    )


def _wide(q):
    return q.dtype == torch.bfloat16 and capability(q.device) not in NATIVE_BF16


def _hip_read(q, k, v, table, starts, lengths, bound, scale, causal, lse, splits, rule, pad):
    """Reuse wave32 FA3 for both the public reader and vLLM-owned device lengths."""
    from . import _fa3

    if splits is not None and (
        type(splits) is not int or not 1 <= splits <= 32 or (bound > 4 and splits != 1)
    ):
        raise ValueError("Use 1..32 splits for short decode or 1 for prefill")
    b, width = table.shape
    h, g, d = q.size(1), k.size(2), q.size(-1)
    if len(q) * h >= 2**31 or b * bound * h >= 2**31:
        raise ValueError("HIP page grid out of range")
    left, right, chunk, cap = rule or (-1, -1, 0, 0.0)
    opts = _fa3.options(causal, (left, right), chunk, cap, splits or 0, None, False, 0)
    plan = opts.cache_plan(q.device, b, bound, width * k.size(1), h, g, d, d)
    group = _fa3._cache_group(q, k, v, None, b, bound, plan)
    checked = torch.empty_like(lengths)
    launch(
        "fa3",
        "fa3_page_lengths",
        b,
        64,
        (table, lengths, pad, starts, checked, width, k.size(1), len(k), bound, len(q), *opts.mask),
    )
    result, stats, _, _ = _fa3._rows(
        q,
        k,
        v,
        None,
        (None,) * 3,
        scale,
        opts,
        plan,
        lse,
        (table, starts, checked, pad, bound),
        group=group,
        padded=True,
    )
    y = result.view_as(q)
    return (y, stats[0].T.contiguous()) if lse else y


def _read(
    q,
    key_cache,
    value_cache,
    table,
    starts,
    lengths,
    bound,
    factor,
    causal,
    return_lse,
    splits,
    rule,
    leftpad=None,
):
    n, heads, _ = q.shape
    batch, width = table.shape
    blocks, size, g, d = key_cache.shape
    if torch.version.hip and n:
        return _hip_read(
            q,
            key_cache,
            value_cache,
            table,
            starts,
            lengths,
            bound,
            factor,
            causal,
            return_lse,
            splits,
            rule,
            leftpad,
        )
    out = torch.zeros_like(q)
    lse = (
        torch.full((n, heads), -torch.inf, dtype=torch.float32, device=q.device)
        if return_lse
        else None
    )
    if n:
        tag = "bf16" if q.dtype == torch.bfloat16 else "f16"
        path, grid, threads, parts = _plan(q, bound, width * size, splits)
        if _wide(q):
            tag = "wide"
            rule = rule or (-1, 0 if causal else -1, 0, 0.0)
            if path == "prefill":
                # The FP32 software kernel processes one query per CTA.
                path, grid, threads = "decode", bound, 256
        if rule:
            path = "local_" + path
        launch(
            "attention",
            f"paged_{path}_{tag}_{d}",
            (grid, heads, batch),
            threads,
            (
                q,
                _span(key_cache),
                _span(value_cache),
                out,
                lse,
                table,
                starts,
                lengths,
                n,
                heads,
                g,
                width,
                size,
                blocks,
                *key_cache.stride()[:3],
                int(causal),
                factor,
                *((parts, parts.size(2)) if parts is not None else ()),
                *rule,
                *((leftpad,) if rule else ()),
            ),
        )
        if parts is not None:
            launch(
                "attention",
                f"paged_merge_{tag}",
                (n, heads, 1),
                128,
                (parts, out, lse, parts.size(2), d),
            )
    return (out, lse) if return_lse else out
