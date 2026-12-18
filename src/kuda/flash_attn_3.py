"""A subset of FlashAttention 3 Python signatures backed by KUDA.

Use `from kuda import flash_attn_3 as flash_attn_interface`. This is an
explicit compatibility layer, not Hopper code or a binary replacement.
"""

from . import flash_attn as fa2


def _options(
    qv,
    q_descale,
    k_descale,
    v_descale,
    window_size,
    attention_chunk,
    softcap,
    num_splits,
    pack_gqa,
    deterministic,
    sm_margin,
):
    fa2._check_options(window_size=window_size, softcap=softcap, deterministic=deterministic)
    fa2._score_rule(window_size, attention_chunk, softcap, False)
    if (
        any(t is not None for t in (qv, q_descale, k_descale, v_descale, pack_gqa))
        or num_splits not in (0, 1)
        or sm_margin
    ):
        raise NotImplementedError("Unsupported FA3 low-precision, QV or scheduling option")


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
    _options(
        qv,
        q_descale,
        k_descale,
        v_descale,
        window_size,
        attention_chunk,
        softcap,
        num_splits,
        pack_gqa,
        deterministic,
        sm_margin,
    )
    return fa2._dense(
        q,
        k,
        v,
        softmax_scale,
        causal,
        return_attn_probs,
        window_size=window_size,
        attention_chunk=attention_chunk,
        softcap=softcap,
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
    _options(
        qv,
        q_descale,
        k_descale,
        v_descale,
        window_size,
        attention_chunk,
        softcap,
        num_splits,
        pack_gqa,
        deterministic,
        sm_margin,
    )
    return fa2._varlen(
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
        seqused_q=seqused_q,
        seqused_k=seqused_k,
        window_size=window_size,
        attention_chunk=attention_chunk,
        softcap=softcap,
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
    _options(
        qv,
        q_descale,
        k_descale,
        v_descale,
        window_size,
        attention_chunk,
        softcap,
        1,
        pack_gqa,
        False,
        sm_margin,
    )
    if scheduler_metadata is not None:
        raise NotImplementedError("Upstream FA3 scheduler metadata is unsupported")
    result = fa2.flash_attn_with_kvcache(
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
    )
    return (*result, None, None) if return_softmax_lse else result
