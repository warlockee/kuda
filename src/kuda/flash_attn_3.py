"""FlashAttention 3 Python calls backed by native KUDA kernels.

Use `from kuda import flash_attn_3 as flash_attn_interface`. The explicit
adapter never imports a third-party extension or modifies torch dispatch.
"""

import torch

from . import _fa3, _fa3_cache
from . import flash_attn as fa2
from ._fa3 import flash_attn_combine

__all__ = [
    "flash_attn_combine",
    "flash_attn_func",
    "flash_attn_qkvpacked_func",
    "flash_attn_varlen_func",
    "flash_attn_with_kvcache",
    "get_scheduler_metadata",
]


def flash_attn_func(
    q,
    k,
    v,
    softmax_scale=None,
    causal=False,
    qv=None,
    q_descale=None,
    k_descale=None,
    v_descale=None,
    window_size=(-1, -1),
    attention_chunk=0,
    softcap=0.0,
    num_splits=1,
    pack_gqa=None,
    deterministic=False,
    sm_margin=0,
    return_attn_probs=False,
):
    opts = _fa3.options(
        causal,
        window_size,
        attention_chunk,
        softcap,
        num_splits,
        pack_gqa,
        deterministic,
        sm_margin,
    )
    return _fa3.dense(
        q, k, v, qv, (q_descale, k_descale, v_descale), softmax_scale, opts, return_attn_probs
    )


def flash_attn_qkvpacked_func(
    qkv,
    softmax_scale=None,
    causal=False,
    q_descale=None,
    k_descale=None,
    v_descale=None,
    window_size=(-1, -1),
    attention_chunk=0,
    softcap=0.0,
    deterministic=False,
    num_heads_q=None,
    sm_margin=0,
    return_attn_probs=False,
):
    if qkv.ndim == 5 and qkv.size(2) == 3 and num_heads_q in (None, qkv.size(3)):
        q, k, v = qkv.unbind(2)
    elif qkv.ndim == 4 and isinstance(num_heads_q, int) and 0 < num_heads_q < qkv.size(2):
        g, rem = divmod(qkv.size(2) - num_heads_q, 2)
        if rem:
            raise ValueError("K and V must have the same number of heads")
        q, k, v = qkv.split((num_heads_q, g, g), dim=2)
    else:
        raise ValueError("Expected [B,S,3,H,D] or concatenated heads and num_heads_q")
    return flash_attn_func(
        q,
        k,
        v,
        softmax_scale,
        causal,
        None,
        q_descale,
        k_descale,
        v_descale,
        window_size,
        attention_chunk,
        softcap,
        deterministic=deterministic,
        sm_margin=sm_margin,
        return_attn_probs=return_attn_probs,
    )


def flash_attn_varlen_func(
    q,
    k,
    v,
    cu_seqlens_q,
    cu_seqlens_k,
    max_seqlen_q,
    max_seqlen_k,
    seqused_q=None,
    seqused_k=None,
    softmax_scale=None,
    causal=False,
    qv=None,
    q_descale=None,
    k_descale=None,
    v_descale=None,
    window_size=(-1, -1),
    attention_chunk=0,
    softcap=0.0,
    num_splits=1,
    pack_gqa=None,
    deterministic=False,
    sm_margin=0,
    return_attn_probs=False,
):
    opts = _fa3.options(
        causal,
        window_size,
        attention_chunk,
        softcap,
        num_splits,
        pack_gqa,
        deterministic,
        sm_margin,
    )
    return _fa3.varlen(
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        seqused_q,
        seqused_k,
        qv,
        (q_descale, k_descale, v_descale),
        softmax_scale,
        opts,
        return_attn_probs,
    )


def flash_attn_with_kvcache(
    q,
    k_cache,
    v_cache,
    k=None,
    v=None,
    qv=None,
    rotary_cos=None,
    rotary_sin=None,
    cache_seqlens=None,
    cache_batch_idx=None,
    cache_leftpad=None,
    page_table=None,
    cu_seqlens_q=None,
    cu_seqlens_k_new=None,
    max_seqlen_q=None,
    rotary_seqlens=None,
    q_descale=None,
    k_descale=None,
    v_descale=None,
    softmax_scale=None,
    causal=False,
    window_size=(-1, -1),
    attention_chunk=0,
    softcap=0.0,
    rotary_interleaved=True,
    scheduler_metadata=None,
    num_splits=0,
    pack_gqa=None,
    sm_margin=0,
    return_softmax_lse=False,
):
    opts = _fa3.options(
        causal, window_size, attention_chunk, softcap, num_splits, pack_gqa, False, sm_margin
    )
    descales = (q_descale, k_descale, v_descale)
    extension = None
    if (
        scheduler_metadata is not None
        or any(t is not None for t in descales)
        or q.ndim < 2
        or not _fa3._standard(q, k_cache, v_cache, qv, opts)
        or (
            k is None
            and cu_seqlens_q is None
            and q.ndim == 4
            and q.size(1) <= 4
            and q.size(-1) in (64, 128)
        )
        or num_splits > 32
        or (num_splits > 1 and (return_softmax_lse or cu_seqlens_q is not None or q.size(1) > 4))
        or (
            return_softmax_lse
            and not num_splits
            and k_cache.ndim == 4
            and k_cache.size(1)
            * (page_table.size(1) if page_table is not None and page_table.ndim == 2 else 1)
            >= 768
        )
    ):
        extension = _fa3_cache.Cache(opts, qv, descales, scheduler_metadata)
    result = fa2._cache_attention(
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
        page_table,
        softmax_scale,
        causal,
        window_size=window_size,
        attention_chunk=attention_chunk,
        softcap=softcap,
        num_splits=num_splits,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k_new=cu_seqlens_k_new,
        max_seqlen_q=max_seqlen_q,
        rotary_seqlens=rotary_seqlens,
        rotary_interleaved=rotary_interleaved,
        return_softmax_lse=return_softmax_lse,
        extension=extension,
    )
    return (*result, None, None) if return_softmax_lse and extension is None else result


def get_scheduler_metadata(
    batch_size,
    max_seqlen_q,
    max_seqlen_k,
    num_heads_q,
    num_heads_kv,
    headdim,
    cache_seqlens,
    qkv_dtype=torch.bfloat16,
    headdim_v=None,
    cu_seqlens_q=None,
    cu_seqlens_k_new=None,
    cache_leftpad=None,
    page_size=None,
    max_seqlen_k_new=0,
    causal=False,
    window_size=(-1, -1),
    attention_chunk=0,
    has_softcap=False,
    num_splits=0,
    pack_gqa=None,
    sm_margin=0,
):
    """Plan a checked KUDA cache call and return an opaque CUDA int32 tensor.

    Reuse only with the same device, lengths, padding, geometry and mask.
    Upstream CUDA scheduler tensors have a different binary layout.
    """
    if type(has_softcap) is not bool:
        raise ValueError("has_softcap must be boolean")
    opts = _fa3.options(
        causal,
        window_size,
        attention_chunk,
        float(has_softcap),
        num_splits,
        pack_gqa,
        False,
        sm_margin,
    )
    return _fa3_cache.schedule(
        batch_size,
        max_seqlen_q,
        max_seqlen_k,
        num_heads_q,
        num_heads_kv,
        headdim,
        cache_seqlens,
        qkv_dtype,
        headdim if headdim_v is None else headdim_v,
        cu_seqlens_q,
        cu_seqlens_k_new,
        cache_leftpad,
        page_size,
        max_seqlen_k_new,
        opts,
    )
