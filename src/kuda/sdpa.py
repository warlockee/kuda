"""Opt-in, thread-local integration with PyTorch scaled dot product attention."""

from collections import Counter

import torch
from torch.nn import functional as F
from torch.overrides import TorchFunctionMode

from ._arch import NATIVE_BF16
from ._dispatch import supports_device
from ._driver import capability
from .attention import DIMS, _fa3_prefill, flash_attention


def backend_for(
    query,
    key,
    value,
    attn_mask=None,
    dropout_p=0.0,
    is_causal=False,
    *,
    scale=None,
    enable_gqa=False,
    fa3=False,
    **kwargs,
):
    """Report the path for the *actual* arguments without changing any global settings."""
    tensors = (query, key, value)
    if (
        kwargs
        or not all(isinstance(x, torch.Tensor) for x in tensors)
        or not query.is_cuda
        or not supports_device(query.device)
        or any(
            t.is_nested
            or t.layout != torch.strided
            or t.device != query.device
            or t.dtype != query.dtype
            or t.ndim != 4
            or not t.numel()
            for t in tensors
        )
    ):
        return "pytorch"
    if (
        query.dtype == torch.bfloat16
        and not torch.version.hip
        and capability(query.device) not in NATIVE_BF16
    ):
        return "bf16_fp32"
    if (
        query.dtype not in (torch.float16, torch.bfloat16)
        or attn_mask is not None
        or dropout_p
        or query.shape[0] != key.shape[0]
        or key.shape != value.shape
        or query.shape[-1] != key.shape[-1]
        or query.size(-1) not in DIMS
        or query.size(1) % key.size(1)
        or (query.size(1) != key.size(1) and key.size(1) != 1 and not enable_gqa)
    ):
        return "pytorch"
    # PyTorch uses an upper-left causal triangle. FA3 aligns it to the lower
    # right, so rectangular causal calls must retain the original path.
    if (
        fa3
        and (query.dtype == torch.float16 or torch.version.hip)
        and (not is_causal or query.size(2) == key.size(2))
        and not (torch.is_grad_enabled() and any(t.requires_grad for t in tensors))
    ):
        return "kuda_fa3"
    return "bf16_native" if query.dtype == torch.bfloat16 else "kuda_flash"


def _call(
    path,
    query,
    key,
    value,
    attn_mask=None,
    dropout_p=0.0,
    is_causal=False,
    *,
    scale=None,
    enable_gqa=False,
    **kwargs,
):
    if path == "kuda_fa3":
        return _fa3_prefill(query, key, value, causal=is_causal, scale=scale)
    if path in ("kuda_flash", "bf16_native"):
        return flash_attention(query, key, value, causal=is_causal, scale=scale)
    opts = dict(
        attn_mask=attn_mask,
        dropout_p=dropout_p,
        is_causal=is_causal,
        scale=scale,
        enable_gqa=enable_gqa,
        **kwargs,
    )
    if path == "bf16_fp32":
        if attn_mask is not None and attn_mask.dtype == torch.bfloat16:
            opts["attn_mask"] = attn_mask.float()
        with torch.autocast("cuda", enabled=False):
            return F.scaled_dot_product_attention(
                query.float(), key.float(), value.float(), **opts
            ).bfloat16()
    return F.scaled_dot_product_attention(query, key, value, **opts)


def scaled_dot_product_attention(
    query,
    key,
    value,
    attn_mask=None,
    dropout_p=0.0,
    is_causal=False,
    *,
    scale=None,
    enable_gqa=False,
    fa3=False,
    **kwargs,
):
    """Drop-in eager entry. Unsupported calls delegate unchanged to PyTorch."""
    args = (query, key, value, attn_mask, dropout_p, is_causal)
    opts = dict(scale=scale, enable_gqa=enable_gqa, **kwargs)
    return _call(backend_for(*args, fa3=fa3, **opts), *args, **opts)


class sdpa_kernel(TorchFunctionMode):
    """Use KUDA for eligible functional SDPA calls within this scope.

    This mode does not replace torch functions or override global dispatcher
    registrations. Inspect .counts to see what ran or use strict=True to
    reject calls which would delegate to PyTorch. Set fa3=True to opt into
    KUDA FA3 for FP16 inference with compatible causal alignment.
    """

    def __init__(self, *, strict=False, fa3=False):
        super().__init__()
        self.strict = strict
        self.fa3 = fa3
        self.counts = Counter()

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = {} if kwargs is None else kwargs
        if func is not F.scaled_dot_product_attention:
            return func(*args, **kwargs)
        path = backend_for(*args, fa3=self.fa3, **kwargs)
        if path == "pytorch" and self.strict:
            raise RuntimeError("This SDPA call is outside the KUDA native subset")
        out = _call(path, *args, **kwargs)
        self.counts[path] += 1
        return out
