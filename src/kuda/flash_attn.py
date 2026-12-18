"""Explicit adapters for common FlashAttention 2 calls, using KUDA kernels.

Import from kuda.flash_attn. No module injection, upstream extension or global
patch. Dense inputs use BSHD, varlen inputs use THD. Causal alignment is lower
right, which differs from the default PyTorch SDPA contract.
"""

import itertools
import math

import torch
from torch.nn import functional as F

from ._arch import NATIVE_BF16, SUPPORTED
from ._driver import capability
from .attention import DIMS, _shape, flash_attention
from .paged import _cache, _validate, cache_write, paged_attention


def _check_options(
    dropout_p=0.0, window_size=(-1, -1), softcap=0.0, alibi_slopes=None, deterministic=False
):
    if (
        dropout_p
        or tuple(window_size) != (-1, -1)
        or softcap
        or alibi_slopes is not None
        or deterministic
    ):
        raise NotImplementedError(
            "Only full attention without dropout, softcap, ALiBi or deterministic override is supported"
        )


@torch.no_grad()
def _compat_lse(q, k, scale, causal, offset):
    batch, heads, rows, dim = q.shape
    _, groups, cols, _ = k.shape
    factor = dim**-0.5 if scale is None else float(scale)
    q = q.reshape(batch, groups, heads // groups, rows, dim)
    result = torch.full(q.shape[:-1], -torch.inf, device=q.device, dtype=torch.float32)
    for r in range(0, rows, 64):
        tile = result[..., r : r + 64]
        query = q[..., r : r + 64, :]
        for c in range(0, min(cols, r + 64 + offset) if causal else cols, 1024):
            scores = query @ k[:, :, None, c : c + 1024, :].mT
            scores.mul_(factor)
            if causal:
                mask = torch.ones(scores.shape[-2:], dtype=torch.bool, device=q.device)
                scores.masked_fill_(mask.triu_(1 + offset + r - c), -torch.inf)
            torch.logaddexp(tile, scores.logsumexp(-1), out=tile)
    return result.view(batch, heads, rows)


def _dense(q, k, v, scale, causal, lse):
    if any(t.ndim != 4 for t in (q, k, v)):
        raise ValueError("Expected Q/K/V in [batch, tokens, heads, width] order")
    q, k, v = [t.transpose(1, 2) for t in (q, k, v)]
    _b, h, m, d, g, n = _shape(q, k, v)
    if not q.is_cuda or capability(q.device) not in SUPPORTED or d not in DIMS:
        raise ValueError("Unsupported attention width or device")
    if scale is not None and (not math.isfinite(float(scale)) or abs(float(scale)) > 1e10):
        raise ValueError("Invalid scale")
    # If there are more queries than keys the leading rows see no valid key.
    drop = max(0, m - n) if causal else 0
    q = q[:, :, drop:]
    offset = max(0, n - m) if causal else 0
    if q.dtype == torch.float16 or (
        q.dtype == torch.bfloat16 and capability(q.device) in NATIVE_BF16
    ):
        y = flash_attention(q, k, v, scale=scale, causal=causal, offset=offset, return_lse=lse)
        if lse:
            y, stats = y
    elif q.dtype == torch.bfloat16:
        q, k, v = [t.float() for t in (q, k, v)]
        mask = None
        if offset:
            from torch.nn.attention.bias import causal_lower_right

            mask = causal_lower_right(m, n)
        with torch.autocast("cuda", enabled=False):
            y = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=mask,
                scale=scale,
                is_causal=bool(causal and not offset),
                enable_gqa=h != g,
            ).bfloat16()
            if lse:
                # SDPA hides the normalization term. Only recompute requested
                # diagnostics, with bounded query and key tiles in FP32.
                stats = _compat_lse(q, k, scale, causal, offset)
    else:
        raise ValueError("Expected FP16 or BF16 attention inputs")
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
    result = _dense(q, k, v, softmax_scale, causal, return_attn_probs)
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
        offsets.ndim != 1
        or offsets.dtype != torch.int32
        or offsets.device != device
        or not isinstance(max_len, int)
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


def _varlen(q, k, v, cuq, cuk, maxq, maxk, scale, causal, lse, table=None):
    if q.ndim != 3 or k.ndim != (3 if table is None else 4) or k.shape != v.shape:
        raise ValueError("Expected THD queries and matching THD or paged K/V")
    starts = _offsets(cuq, len(q), maxq, q.device)
    ends = _offsets(cuk, len(k) if table is None else None, maxk, q.device)
    if len(starts) != len(ends):
        raise ValueError("Unequal sequence counts")
    if table is not None:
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
        )
        return (result[0], result[1].T.contiguous()) if lse else result
    outputs, rows = [], []
    for a, b, c, d in zip(starts, starts[1:], ends, ends[1:]):
        if a == b or c == d:
            # Preserve the autograd edges even for a fully masked sequence.
            outputs.append(q[a:b] * 0 + k[c:c].sum() + v[c:c].sum())
            if lse:
                rows.append(
                    torch.full((q.size(1), b - a), -torch.inf, device=q.device, dtype=torch.float32)
                )
            continue
        part = _dense(q[None, a:b], k[None, c:d], v[None, c:d], scale, causal, lse)
        if lse:
            part, s = part
            rows.append(s.squeeze(0))
        outputs.append(part.squeeze(0))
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
    c = cos[positions].unsqueeze(2).float()
    s = sin[positions].unsqueeze(2).float()
    pair = t[..., : 2 * width].float()
    if interleaved:
        x, y = pair[..., ::2], pair[..., 1::2]
        z = torch.stack((x * c - y * s, y * c + x * s), dim=-1).flatten(-2)
    else:
        x, y = pair.chunk(2, dim=-1)
        z = torch.cat((x * c - y * s, y * c + x * s), dim=-1)
    return torch.cat((z.to(t.dtype), t[..., 2 * width :]), dim=-1)


def _vector(t, b, device, name):
    if t.ndim != 1 or t.numel() != b or t.dtype != torch.int32 or t.device != device:
        raise ValueError(f"{name} must be an int32 vector on the query device")
    return t.contiguous()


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
):
    """Read a dense or paged cache, optionally appending K/V in place.

    This checked entry point synchronizes to validate lengths and ownership
    before mutation. For graph replay use cache_write and paged_attention.
    """
    _check_options(window_size=window_size, softcap=softcap, alibi_slopes=alibi_slopes)
    if cache_leftpad is not None or num_splits not in (0, 1):
        raise NotImplementedError("Left padding and explicit split scheduling are unsupported")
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
    blocks, size, g, d = _cache(k_cache, v_cache)
    if (
        q.ndim != 4
        or min(q.shape) < 1
        or q.shape[3] != d
        or q.shape[2] % g
        or q.device != k_cache.device
        or q.dtype != k_cache.dtype
        or q.layout != torch.strided
        or max(q.shape[0], q.shape[2]) > 65535
        or q.shape[0] * q.shape[1] >= 2**31
    ):
        raise ValueError("Expected matching BSHD query")
    b, m, h, _ = q.shape
    if (k is None) != (v is None):
        raise ValueError("Append requires both k and v")
    if k is not None and (
        k.ndim != 4
        or k.shape != v.shape
        or k.size(0) != b
        or k.shape[2:] != (g, d)
        or any(t.device != q.device or t.dtype != q.dtype for t in (k, v))
    ):
        raise ValueError("Invalid append shape, dtype or device")
    add = 0 if k is None else k.size(1)
    device = q.device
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
    ):
        raise ValueError("Supply a [batch, pages] int32 table without cache_batch_idx")
    else:
        table = block_table
    capacity = size * table.shape[1]
    if capacity == 0 or capacity >= 2**31:
        raise ValueError("Invalid cache capacity")
    if cache_seqlens is None:
        cache_seqlens = capacity
    if isinstance(cache_seqlens, int):
        cache_seqlens = torch.full((b,), cache_seqlens, dtype=torch.int32, device=device)
    old = _vector(cache_seqlens, b, device, "cache_seqlens")
    if any(i < 0 or i + add > capacity for i in old.tolist()):
        raise ValueError("Cache append exceeds capacity")
    lengths = old + add
    starts = torch.arange(b + 1, device=device, dtype=torch.int32) * m
    _validate(starts, lengths, table, b * m, m, size, blocks)
    if rotary_cos is not None or rotary_sin is not None:
        if (
            not add
            or rotary_cos is None
            or rotary_sin is None
            or rotary_cos.ndim != 2
            or rotary_sin.shape != rotary_cos.shape
            or any(t.device != device or t.dtype != q.dtype for t in (rotary_cos, rotary_sin))
            or int(old.max()) + max(add, m if causal else 1) > len(rotary_cos)
        ):
            raise ValueError("Rotary embedding needs matching cosine and sine tables and new K/V")
        base = old[:, None].long()
        q = _rotate(
            q,
            rotary_cos,
            rotary_sin,
            base + (torch.arange(m, device=device) if causal else 0),
            rotary_interleaved,
        )
        k = _rotate(
            k, rotary_cos, rotary_sin, base + torch.arange(add, device=device), rotary_interleaved
        )
    if add:
        from collections import Counter

        # Sharing full prefix pages is fine. A page about to change must be private.
        owners = Counter(
            p
            for row, n in zip(table.tolist(), lengths.tolist())
            for p in row[: (n + size - 1) // size]
        )
        positions = old[:, None].long() + torch.arange(add, device=device)
        pages = table.gather(1, positions // size).long()
        if any(owners[p] != 1 for p in pages.flatten().tolist()):
            raise ValueError("Copy a shared cache page before appending to it")
        slots = (pages * size + positions % size).flatten()
        cache_write(k.reshape(-1, g, d), v.reshape(-1, g, d), k_cache, v_cache, slots)
    result = paged_attention(
        q.reshape(-1, h, d),
        k_cache,
        v_cache,
        table,
        starts,
        lengths,
        max_query_len=m,
        causal=causal,
        scale=softmax_scale,
        return_lse=return_softmax_lse,
        validate=False,
    )
    if return_softmax_lse:
        out, lse = result
        return out.view_as(q), lse.view(b, m, h).transpose(1, 2).contiguous()
    return result.view_as(q)
