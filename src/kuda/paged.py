"""Inference over a paged KV cache, independent of the owning scheduler.

Queries are concatenated by request. Cache tensors have logical shape
[physical blocks, page size, KV heads, head dimension]. Pages may be
shared for reads. The scheduler must privatize a page before overwriting it.
"""

import math

import torch

from ._arch import NATIVE_BF16, SUPPORTED
from ._driver import capability, launch, launch_paged
from .attention import DIMS, _aligned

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
    sm = capability(k.device)
    if sm not in SUPPORTED or (k.dtype == torch.bfloat16 and sm not in NATIVE_BF16):
        raise ValueError("Paged attention requires a KUDA target, BF16 pages require Ampere or Ada")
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
    launch(
        "attention",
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


def _validate(starts, lengths, table, n, max_query, size, blocks):
    offsets = starts.tolist()
    if offsets[0] != 0 or offsets[-1] != n:
        raise ValueError("query_start_loc must cover all query tokens")
    for b, (length, pages) in enumerate(zip(lengths.tolist(), table.tolist())):
        nq = offsets[b + 1] - offsets[b]
        if not 0 <= nq <= max_query or not nq <= length <= len(pages) * size:
            raise ValueError("Invalid query or context length")
        if any(not 0 <= block < blocks for block in pages[: (length + size - 1) // size]):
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


def _scheduled_attention(
    query, key, value, keys, values, slots, table, starts, lengths, bound, scale
):
    """Checked tensor geometry with lengths and page assignments owned by the engine."""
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
):
    """Read a batch of [total queries, heads, width] from a paged KV cache.

    seq_lens includes new tokens. Causality is bottom-right aligned per sequence.
    Noncausal attention can read the whole prefix. LSE has shape [tokens, heads].
    With validate=False the scheduler supplies monotone starts, valid tables and
    a max_query_len upper bound. No host data reads are needed in that mode.
    Short decode may split long contexts into independent FP32 softmax states.
    Use splits=1 to disable this or 2..32 for an explicit decode schedule.
    """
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
    n, heads, _ = q.shape
    batch, width = table.shape
    if validate:
        _validate(starts, lengths, table, n, bound, size, blocks)
    out = torch.zeros_like(q)
    lse = (
        torch.full((n, heads), -torch.inf, dtype=torch.float32, device=q.device)
        if return_lse
        else None
    )
    if n:
        tag = "bf16" if q.dtype == torch.bfloat16 else "f16"
        path, grid, threads, parts = _plan(q, bound, width * size, splits)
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
