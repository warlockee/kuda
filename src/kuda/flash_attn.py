"""Explicit adapters for common FlashAttention 2 calls, using KUDA kernels.

Import from kuda.flash_attn. No module injection, upstream extension or global
patch. Dense inputs use BSHD, varlen inputs use THD. Causal alignment is lower
right, which differs from the default PyTorch SDPA contract.
"""

import itertools
import math

import torch
from torch.nn import functional as F

from ._arch import SUPPORTED
from ._driver import capability
from .attention import DIMS, _score_rule, _shape, flash_attention
from .paged import _cache, _validate, cache_write, paged_attention


def _check_options(
    dropout_p=0.0, window_size=(-1, -1), softcap=0.0, alibi_slopes=None, deterministic=False
):
    _score_rule(window_size, 0, softcap, False)
    if dropout_p or alibi_slopes is not None or deterministic:
        raise NotImplementedError("Dropout, ALiBi and deterministic overrides are unsupported")


def _dense(q, k, v, scale, causal, lse, *, window_size=(-1, -1), attention_chunk=0, softcap=0.0):
    if any(t.ndim != 4 for t in (q, k, v)):
        raise ValueError("Expected Q/K/V in [batch, tokens, heads, width] order")
    q, k, v = [t.transpose(1, 2) for t in (q, k, v)]
    _, _, m, _, _, n = _shape(q, k, v)
    # If there are more queries than keys the leading rows see no valid key.
    drop = max(0, m - n) if causal else 0
    q = q[:, :, drop:]
    offset = max(0, n - m) if causal else 0
    y = flash_attention(
        q,
        k,
        v,
        scale=scale,
        causal=causal,
        offset=offset,
        return_lse=lse,
        window_size=window_size,
        attention_chunk=attention_chunk,
        softcap=softcap,
    )
    if lse:
        y, stats = y
    if drop:
        y = F.pad(y, (0, 0, drop, 0))
        if lse:
            stats = F.pad(stats, (drop, 0), value=-torch.inf)
    y = y.transpose(1, 2).contiguous()
    return (y, stats) if lse else y


def flash_attn_func(
    q,
    k,
    v,
    dropout_p=0.0,
    softmax_scale=None,
    causal=False,
    window_size=(-1, -1),
    softcap=0.0,
    alibi_slopes=None,
    deterministic=False,
    return_attn_probs=False,
):
    _check_options(dropout_p, window_size, softcap, alibi_slopes, deterministic)
    result = _dense(
        q, k, v, softmax_scale, causal, return_attn_probs, window_size=window_size, softcap=softcap
    )
    # There is no dropout mask when dropout is disabled.
    return (*result, None) if return_attn_probs else result


def flash_attn_qkvpacked_func(qkv, *args, **kwargs):
    if qkv.ndim != 5 or qkv.shape[2] != 3:
        raise ValueError("Expected [B,S,3,H,D]")
    return flash_attn_func(*qkv.unbind(2), *args, **kwargs)


def flash_attn_kvpacked_func(q, kv, *args, **kwargs):
    if kv.ndim != 5 or kv.shape[2] != 2:
        raise ValueError("Expected [B,S,2,G,D]")
    return flash_attn_func(q, *kv.unbind(2), *args, **kwargs)


def _offsets(offsets, total, max_len, device):
    if (
        not isinstance(offsets, torch.Tensor)
        or offsets.ndim != 1
        or offsets.dtype != torch.int32
        or offsets.device != device
        or type(max_len) is not int
        or max_len < 0
        or offsets.numel() < 2
    ):
        raise ValueError("Expected cumulative int32 sequence offsets and a length bound")
    values = offsets.tolist()
    if (
        values[0] != 0
        or (total is not None and values[-1] != total)
        or any(not 0 <= b - a <= max_len for a, b in itertools.pairwise(values))
    ):
        raise ValueError("Invalid sequence offsets or length bound")
    return values


def _segments(offsets, used, total, bound, device):
    if type(bound) is not int or not 0 <= bound < 2**31:
        raise ValueError("Invalid maximum sequence length")
    locations = _offsets(offsets, total, bound if used is None else total, device)
    capacity = [b - a for a, b in itertools.pairwise(locations)]
    if used is None:
        return locations, capacity
    counts = _vector(used, len(capacity), device, "seqused").tolist()
    if any(not 0 <= n <= min(limit, bound) for n, limit in zip(counts, capacity, strict=True)):
        raise ValueError("Used lengths must fit the sequence and its declared length bound")
    return locations, counts


def _varlen(
    q,
    k,
    v,
    cuq,
    cuk,
    maxq,
    maxk,
    scale,
    causal,
    lse,
    table=None,
    *,
    seqused_q=None,
    seqused_k=None,
    window_size=(-1, -1),
    attention_chunk=0,
    softcap=0.0,
):
    _score_rule(window_size, attention_chunk, softcap, causal)
    options = {"window_size": window_size, "attention_chunk": attention_chunk, "softcap": softcap}
    if q.ndim != 3 or k.ndim != (3 if table is None else 4) or k.shape != v.shape:
        raise ValueError("Expected THD queries and matching THD or paged K/V")
    if (
        not q.is_cuda
        or capability(q.device) not in SUPPORTED
        or q.dtype not in (torch.float16, torch.bfloat16)
        or any(
            t.dtype != q.dtype or t.device != q.device or t.layout != torch.strided
            for t in (q, k, v)
        )
        or q.size(-1) not in DIMS
        or q.size(-1) != k.size(-1)
        or not q.size(1)
        or not k.size(-2)
        or q.size(1) % k.size(-2)
    ):
        raise ValueError("Mismatched or unsupported variable length inputs")
    if scale is not None and (not math.isfinite(float(scale)) or abs(float(scale)) > 1e10):
        raise ValueError("Invalid scale")
    starts, qlens = _segments(cuq, seqused_q, len(q), maxq, q.device)
    ends, klens = _segments(cuk, seqused_k, len(k) if table is None else None, maxk, q.device)
    if len(starts) != len(ends):
        raise ValueError("Unequal sequence counts")
    if table is not None:
        if seqused_q is not None or seqused_k is not None:
            raise NotImplementedError("The paged adapter expects unpadded cumulative offsets")
        if any(m > n for m, n in zip(qlens, klens, strict=True)):
            options["cache_leftpad"] = torch.zeros_like(cuq[:-1])
        result = paged_attention(
            q,
            k,
            v,
            table,
            cuq,
            cuk.diff(),
            max_query_len=max(1, maxq),
            causal=causal,
            scale=scale,
            return_lse=lse,
            **options,
        )
        return (result[0], result[1].T.contiguous()) if lse else result
    outputs, rows = [], []
    for i, (m, n) in enumerate(zip(qlens, klens, strict=True)):
        a, c = starts[i], ends[i]
        pad = starts[i + 1] - a - m
        if not m or not n:
            # Empty slices retain the gradient edges without reading padded data.
            edge = q[:0].sum() + k[:0].sum() + v[:0].sum()
            part = q.new_zeros((m, q.size(1), q.size(2))) + edge
            if lse:
                stats = torch.full((q.size(1), m), -torch.inf, device=q.device, dtype=torch.float32)
        else:
            part = _dense(
                q[None, a : a + m],
                k[None, c : c + n],
                v[None, c : c + n],
                scale,
                causal,
                lse,
                **options,
            )
            if lse:
                part, stats = part
                stats = stats.squeeze(0)
            part = part.squeeze(0)
        outputs.append(F.pad(part, (0, 0, 0, 0, 0, pad)) if pad else part)
        if lse:
            rows.append(F.pad(stats, (0, pad), value=-torch.inf) if pad else stats)
    out = torch.cat(outputs)
    return (out, torch.cat(rows, dim=1)) if lse else out


def flash_attn_varlen_func(
    q,
    k,
    v,
    cu_seqlens_q,
    cu_seqlens_k,
    max_seqlen_q,
    max_seqlen_k,
    dropout_p=0.0,
    softmax_scale=None,
    causal=False,
    window_size=(-1, -1),
    softcap=0.0,
    alibi_slopes=None,
    deterministic=False,
    return_attn_probs=False,
    block_table=None,
):
    _check_options(dropout_p, window_size, softcap, alibi_slopes, deterministic)
    result = _varlen(
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        softmax_scale,
        causal,
        return_attn_probs,
        block_table,
        window_size=window_size,
        softcap=softcap,
    )
    return (*result, None) if return_attn_probs else result


def flash_attn_varlen_qkvpacked_func(qkv, cu_seqlens, max_seqlen, *args, **kwargs):
    if qkv.ndim != 4 or qkv.size(1) != 3:
        raise ValueError("Expected [T,3,H,D]")
    return flash_attn_varlen_func(
        *qkv.unbind(1), cu_seqlens, cu_seqlens, max_seqlen, max_seqlen, *args, **kwargs
    )


def flash_attn_varlen_kvpacked_func(
    q, kv, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, *args, **kwargs
):
    if kv.ndim != 4 or kv.size(1) != 2:
        raise ValueError("Expected [T,2,G,D]")
    return flash_attn_varlen_func(
        q, *kv.unbind(1), cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, *args, **kwargs
    )


def _rotate(t, cos, sin, positions, interleaved):
    width = cos.size(1)
    if width == 0 or 2 * width > t.size(-1):
        raise ValueError("Rotary width exceeds head dimension")
    c = cos[positions].unsqueeze(-2).float()
    s = sin[positions].unsqueeze(-2).float()
    pair = t[..., : 2 * width].float()
    if interleaved:
        x, y = pair[..., ::2], pair[..., 1::2]
        z = torch.stack((x * c - y * s, y * c + x * s), dim=-1).flatten(-2)
    else:
        x, y = pair.chunk(2, dim=-1)
        z = torch.cat((x * c - y * s, y * c + x * s), dim=-1)
    return torch.cat((z.to(t.dtype), t[..., 2 * width :]), dim=-1)


def _vector(t, b, device, name):
    if (
        not isinstance(t, torch.Tensor)
        or t.ndim != 1
        or t.numel() != b
        or t.dtype != torch.int32
        or t.device != device
    ):
        raise ValueError(f"{name} must be an int32 vector on the query device")
    return t.contiguous()


def _token_positions(starts, total):
    """Map packed token indices to (request, offset in that request)."""
    ranges = torch.arange(len(starts) - 1, device=starts.device)
    batch = torch.repeat_interleave(ranges, starts.diff(), output_size=total)
    return batch, torch.arange(total, device=starts.device) - starts[batch]


def flash_attn_with_kvcache(
    q,
    k_cache,
    v_cache,
    k=None,
    v=None,
    rotary_cos=None,
    rotary_sin=None,
    cache_seqlens=None,
    cache_batch_idx=None,
    cache_leftpad=None,
    block_table=None,
    softmax_scale=None,
    causal=False,
    window_size=(-1, -1),
    softcap=0.0,
    rotary_interleaved=True,
    alibi_slopes=None,
    num_splits=0,
    return_softmax_lse=False,
    *,
    attention_chunk=0,
    cu_seqlens_q=None,
    cu_seqlens_k_new=None,
    max_seqlen_q=None,
    rotary_seqlens=None,
):
    """Read a dense or paged cache, optionally appending K/V in place.

    This checked entry point synchronizes to validate lengths and ownership
    before mutation. For graph replay use cache_write and paged_attention.
    """
    return _cache_attention(
        q,
        k_cache,
        v_cache,
        k,
        v,
        rotary_cos,
        rotary_sin,
        cache_seqlens,
        cache_batch_idx,
        cache_leftpad,
        block_table,
        softmax_scale,
        causal,
        window_size,
        softcap,
        rotary_interleaved,
        alibi_slopes,
        num_splits,
        return_softmax_lse,
        attention_chunk=attention_chunk,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k_new=cu_seqlens_k_new,
        max_seqlen_q=max_seqlen_q,
        rotary_seqlens=rotary_seqlens,
    )


def _cache_attention(
    q,
    k_cache,
    v_cache,
    k=None,
    v=None,
    rotary_cos=None,
    rotary_sin=None,
    cache_seqlens=None,
    cache_batch_idx=None,
    cache_leftpad=None,
    block_table=None,
    softmax_scale=None,
    causal=False,
    window_size=(-1, -1),
    softcap=0.0,
    rotary_interleaved=True,
    alibi_slopes=None,
    num_splits=0,
    return_softmax_lse=False,
    *,
    attention_chunk=0,
    cu_seqlens_q=None,
    cu_seqlens_k_new=None,
    max_seqlen_q=None,
    rotary_seqlens=None,
    extension=None,
):
    _check_options(window_size=window_size, softcap=softcap, alibi_slopes=alibi_slopes)
    _score_rule(window_size, attention_chunk, softcap, causal)
    positional = causal or tuple(window_size) != (-1, -1) or attention_chunk > 0
    if extension is None and (type(num_splits) is not int or not 0 <= num_splits <= 32):
        raise ValueError("num_splits must be an integer between 0 and 32")
    if not isinstance(causal, bool) or (
        softmax_scale is not None
        and (not math.isfinite(float(softmax_scale)) or abs(float(softmax_scale)) > 1e10)
    ):
        raise ValueError("Invalid scale or mask")
    if torch.is_grad_enabled() and any(
        t is not None and t.requires_grad
        for t in (q, k, v, k_cache, v_cache, rotary_cos, rotary_sin)
    ):
        raise RuntimeError("KV cache attention is inference only")
    layout = _cache if extension is None else extension.layout
    blocks, size, g, d = layout(k_cache, v_cache)
    dv = v_cache.size(-1)
    device = q.device
    packed = cu_seqlens_q is not None
    if (
        q.ndim != (3 if packed else 4)
        or q.shape[-1] != d
        or not 0 < q.size(-2) <= 65535
        or q.size(-2) % g
        or q.device != k_cache.device
        or q.dtype != k_cache.dtype
        or q.layout != torch.strided
    ):
        raise ValueError("Expected a matching BSHD or packed THD query")
    h = q.size(-2)
    if packed:
        bound = len(q) if max_seqlen_q is None else max_seqlen_q
        loc = _offsets(cu_seqlens_q, len(q), bound, device)
        qlens = [end - start for start, end in itertools.pairwise(loc)]
        b = len(qlens)
        starts = cu_seqlens_q.contiguous()
    else:
        b, m = q.shape[:2]
        if max_seqlen_q is not None and (type(max_seqlen_q) is not int or max_seqlen_q < m):
            raise ValueError("max_seqlen_q must bound the dense query length")
        if not 0 < b <= 65535 or not m or b * m >= 2**31:
            raise ValueError("Invalid query batch or length")
        if (
            extension is not None
            and b <= blocks
            and not return_softmax_lse
            and all(
                x is None
                for x in (
                    k,
                    v,
                    cu_seqlens_k_new,
                    block_table,
                    cache_batch_idx,
                    cache_leftpad,
                    rotary_cos,
                    rotary_sin,
                    rotary_seqlens,
                )
            )
        ):
            direct = extension.read_dense(q, k_cache, v_cache, cache_seqlens, softmax_scale)
            if direct is not None:
                return direct
        qlens = [m] * b
        starts = torch.arange(b + 1, device=device, dtype=torch.int32) * m
    if not 0 < b <= 65535 or sum(qlens) >= 2**31:
        raise ValueError("Query grid out of range")
    bound = max(1, max(qlens))
    if extension is None and num_splits > 1 and bound > 4:
        raise ValueError("Explicit split scheduling needs at most four queries per request")
    if (k is None) != (v is None) or (k is None and cu_seqlens_k_new is not None):
        raise ValueError("Append requires both k and v")
    if k is not None and (
        k.ndim != (3 if cu_seqlens_k_new is not None else 4)
        or k.shape[:-1] != v.shape[:-1]
        or k.shape[-2:] != (g, d)
        or v.size(-1) != dv
        or any(
            t.device != device or t.dtype != q.dtype or t.layout != torch.strided for t in (k, v)
        )
    ):
        raise ValueError("Invalid append shape, dtype or device")
    if cu_seqlens_k_new is not None:
        loc = _offsets(cu_seqlens_k_new, len(k), len(k), device)
        if len(loc) != b + 1:
            raise ValueError("Different query and append request counts")
        additions = [end - start for start, end in itertools.pairwise(loc)]
        new_starts = cu_seqlens_k_new.contiguous()
    else:
        if k is not None and k.size(0) != b:
            raise ValueError("Different query and append request counts")
        add = 0 if k is None else k.size(1)
        additions = [add] * b
        new_starts = torch.arange(b + 1, device=device, dtype=torch.int32) * add if add else None
    count = sum(additions)
    if count >= 2**31:
        raise ValueError("Too many new keys")
    if block_table is None:
        selection = (
            _vector(cache_batch_idx, b, device, "cache_batch_idx")
            if cache_batch_idx is not None
            else torch.arange(b, dtype=torch.int32, device=device)
        )
        table = selection[:, None]
    elif (
        cache_batch_idx is not None
        or block_table.ndim != 2
        or block_table.shape[0] != b
        or block_table.device != device
        or block_table.dtype != torch.int32
        or block_table.layout != torch.strided
    ):
        raise ValueError("Supply a [batch, pages] int32 table without cache_batch_idx")
    else:
        table = block_table
    capacity = size * table.shape[1]
    if capacity == 0 or capacity >= 2**31:
        raise ValueError("Invalid cache capacity")
    if cache_seqlens is None:
        cache_seqlens = capacity
    if type(cache_seqlens) is int:
        if not 0 <= cache_seqlens <= capacity:
            raise ValueError("Invalid cache length")
        previous = [cache_seqlens] * b
        old = torch.full((b,), cache_seqlens, dtype=torch.int32, device=device)
    else:
        old = _vector(cache_seqlens, b, device, "cache_seqlens")
        previous = old.tolist()
    if any(i < 0 or i + n > capacity for i, n in zip(previous, additions, strict=True)):
        raise ValueError("Cache append exceeds capacity")
    pad = None
    if cache_leftpad is not None:
        pad = _vector(cache_leftpad, b, device, "cache_leftpad")
        if any(p < 0 or p > i for p, i in zip(pad.tolist(), previous, strict=True)):
            raise ValueError("Left padding must fit in the original prefix")
    elif any(m > i + n for m, i, n in zip(qlens, previous, additions, strict=True)):
        # Use the general mask kernel when any leading queries have no keys.
        pad = torch.zeros_like(old)
    lengths = old + new_starts.diff() if count else old
    # The identity page map is valid by construction when it fits the pool.
    # Query offsets, lengths and padding have already been checked above.
    # Only user page maps or a smaller pool require a physical page check.
    if block_table is not None or cache_batch_idx is not None or b > blocks:
        _validate(starts, lengths, table, sum(qlens), bound, size, blocks, pad)
    flat_q = q.reshape(-1, h, d)
    flat_k = flat_v = slots = None
    if count:
        if any(
            q.untyped_storage().data_ptr() == t.untyped_storage().data_ptr()
            for t in (k_cache, v_cache)
        ):
            raise ValueError("Appending to the query's own storage is unsupported")
        flat_k, flat_v = k.reshape(-1, g, d), v.reshape(-1, g, dv)
        row, step = _token_positions(new_starts, count)
    if rotary_cos is not None or rotary_sin is not None or rotary_seqlens is not None:
        origin = (
            old if rotary_seqlens is None else _vector(rotary_seqlens, b, device, "rotary_seqlens")
        )
        if (
            not count
            or rotary_cos is None
            or rotary_sin is None
            or rotary_cos.ndim != 2
            or rotary_sin.shape != rotary_cos.shape
            or any(t.device != device or t.dtype != q.dtype for t in (rotary_cos, rotary_sin))
            or any(
                i < 0 or i + max(n, m if positional else min(1, m)) > len(rotary_cos)
                for i, n, m in zip(origin.tolist(), additions, qlens, strict=True)
            )
        ):
            raise ValueError("Rotary embedding needs valid positions, matching tables and new K/V")
        qr, qs = _token_positions(starts, len(flat_q))
        flat_q = _rotate(
            flat_q,
            rotary_cos,
            rotary_sin,
            origin[qr].long() + (qs if positional else 0),
            rotary_interleaved,
        )
        flat_k = _rotate(
            flat_k, rotary_cos, rotary_sin, origin[row].long() + step, rotary_interleaved
        )
    if count:
        from collections import Counter

        # A write needs exclusive ownership even if another request uses part
        # of the same page for a shared prefix.
        owners = Counter(
            p
            for pages, n in zip(table.tolist(), lengths.tolist(), strict=True)
            for p in pages[: (n + size - 1) // size]
        )
        positions = old[row].long() + step
        pages = table[row, positions // size].long()
        if any(owners[p] != 1 for p in pages.tolist()):
            raise ValueError("Copy a shared cache page before appending to it")
        slots = pages * size + positions % size
    if extension is not None:
        # Both adapters share offsets, page ownership and rotary checks.
        # The extension validates its remaining metadata before any mutation.
        return extension.run(
            q,
            flat_q,
            k_cache,
            v_cache,
            table,
            starts,
            lengths,
            pad,
            bound,
            flat_k,
            flat_v,
            slots,
            previous,
            qlens,
            additions,
            softmax_scale,
            return_softmax_lse,
            packed=packed,
            paged=block_table is not None,
            maxq=max_seqlen_q,
            packed_new=cu_seqlens_k_new is not None,
        )
    if count:
        cache_write(flat_k, flat_v, k_cache, v_cache, slots)
    result = paged_attention(
        flat_q,
        k_cache,
        v_cache,
        table,
        starts,
        lengths,
        max_query_len=bound,
        causal=causal,
        scale=softmax_scale,
        return_lse=return_softmax_lse,
        splits=num_splits or None,
        window_size=window_size,
        attention_chunk=attention_chunk,
        softcap=softcap,
        cache_leftpad=pad,
        validate=False,
    )
    if return_softmax_lse:
        out, lse = result
        stats = lse.T if packed else lse.view(b, q.size(1), h).transpose(1, 2)
        return out.view_as(q), stats.contiguous()
    return result.view_as(q)
