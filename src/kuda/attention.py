"""Memory-bounded attention. The CUDA kernel uses Volta-compatible WMMA."""

import math

import torch
from torch.autograd.function import once_differentiable

from ._arch import NATIVE_BF16
from ._dispatch import launch, supports_device
from ._driver import capability

DIMS = (32, 64, 80, 96, 128)


def _aligned(x):
    x = x.resolve_neg().contiguous()
    return x.clone() if x.data_ptr() % 16 else x


def _shape(q, k, v):
    if q.ndim != 4 or k.ndim != 4 or k.shape != v.shape:
        raise ValueError("Expected [batch, heads, sequence, dim] and matching K and V")
    b, h, m, d = q.shape
    bk, g, n, dk = k.shape
    if min(b, h, g, n, d, m) <= 0 or b != bk or dk != d or h % g:
        raise ValueError("Invalid sequence, head count, batch size or dimension")
    if len({t.device for t in (q, k, v)}) != 1 or len({t.dtype for t in (q, k, v)}) != 1:
        raise ValueError("Q, K and V must use the same device and dtype")
    if any(t.layout != torch.strided for t in (q, k, v)) or not q.is_floating_point():
        raise ValueError("Expected dense floating point inputs")
    if max(h, b) > 65535 or max(b * h * m, b * g * n) >= 2**30:
        raise ValueError("Attention grid out of range")
    return b, h, m, d, g, n


def _score_rule(window_size, attention_chunk, softcap, causal):
    """Normalize score options into the local-kernel ABI before any cache write."""
    if (
        not isinstance(window_size, (tuple, list))
        or len(window_size) != 2
        or any(type(x) is not int or not -1 <= x < 2**30 for x in window_size)
    ):
        raise ValueError("window_size needs two integer radii, -1 for an unlimited side")
    if type(attention_chunk) is not int or not 0 <= attention_chunk < 2**30:
        raise ValueError("attention_chunk needs a nonnegative integer below 2**30")
    if type(softcap) not in (int, float) or (softcap != 0 and not 1e-30 <= softcap <= 1e30):
        raise ValueError("softcap must be zero or a positive finite FP32 scale in [1e-30, 1e30]")
    if type(causal) is not bool:
        raise ValueError("causal must be a bool")
    left, right = window_size
    if left == right == -1 and not attention_chunk and not softcap:
        return ()
    return left, 0 if causal else right, attention_chunk, float(softcap)


class _Attn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, off, scale, return_lse, rule):
        b, h, m, d = q.shape
        g, n = k.shape[1:3]
        out = torch.empty_like(q)
        lse = (
            torch.empty((b, h, m), device=q.device, dtype=torch.float32)
            if return_lse or any(ctx.needs_input_grad[:3])
            else None
        )
        wide = q.dtype == torch.bfloat16 and capability(q.device) not in NATIVE_BF16
        prefix = "attn" if q.dtype == torch.float16 else ("attn_wide" if wide else "attn_bf16")
        if wide and not rule:
            rule = (-1, 0 if off >= 0 else -1, 0, 0.0)
        ctx.delta = prefix + "_delta"
        ctx.name = prefix + ("_local" if rule else "")
        tile = 4 if wide else 64
        launch(
            "attention",
            f"{ctx.name}_{d}",
            ((m + tile - 1) // tile, h, b),
            128,
            (q, k, v, out, lse, m, n, h, g, off, scale, *rule),
        )
        if lse is not None:
            ctx.save_for_backward(q, k, v, out, lse)
            ctx.params = (m, n, h, g, off, scale, *rule)
        if return_lse:
            ctx.mark_non_differentiable(lse)
            return out, lse
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad, *_):
        q, k, v, out, lse = ctx.saved_tensors
        b, h, m, d = q.shape
        g, n = k.shape[1:3]
        grad = _aligned(grad)
        delta = torch.empty_like(lse)
        launch(
            "attention",
            ctx.delta,
            (b * h * m + 3) // 4,
            128,
            (out, grad, delta, b * h * m, d),
        )
        dq, dk, dv = (torch.empty_like(t) for t in (q, k, v))
        args = (q, k, v, grad, lse, delta, dq, dk, dv, *ctx.params)
        if ctx.needs_input_grad[0]:
            launch("attention", f"{ctx.name}_dq_{d}", ((m + 3) // 4, h, b), 128, args)
        if any(ctx.needs_input_grad[1:3]):
            launch("attention", f"{ctx.name}_dkv_{d}", ((n + 3) // 4, g, b), 128, args)
        return dq, dk, dv, None, None, None, None


def _fa3_prefill(q, k, v, *, causal, scale=None, offset=0):
    """Bridge BHSD to the FA3 adapter with a lower-right causal mask."""
    from .flash_attn_3 import flash_attn_func

    if causal and k.size(2) - q.size(2) != offset:
        raise ValueError("FA3 causal prefill requires a prefix of length offset")
    y = flash_attn_func(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        softmax_scale=scale,
        causal=causal,
    )
    return y.transpose(1, 2)


def flash_attention(
    q,
    k,
    v,
    *,
    causal=False,
    offset=0,
    scale=None,
    return_lse=False,
    window_size=(-1, -1),
    attention_chunk=0,
    softcap=0.0,
):
    """Flash-style attention [B,H,S,D]. Supports GQA and first derivatives.

    FP16 runs on all CUDA targets and gfx1102. Ampere, Ada and gfx1102 have native BF16.
    Volta and Turing use BF16 storage with FP32 register arithmetic.

    With causal=True, query i may see keys through i+offset inclusive.
    Use offset=0 for PyTorch's upper-left mask, n-m for a cached prefix.
    Noncausal local windows align query i to key i+n-m. The radii are
    inclusive. Chunks are contiguous groups of keys starting at zero.
    Softcap applies c*tanh(score/c) after scaling and before masking.
    """
    _b, _h, _m, d, _g, _n = _shape(q, k, v)
    rule = _score_rule(window_size, attention_chunk, softcap, causal)
    if (
        not q.is_cuda
        or q.dtype not in (torch.float16, torch.bfloat16)
        or d not in DIMS
        or not supports_device(q.device)
    ):
        raise ValueError(f"Expected FP16 or BF16 CUDA with head dimension in {DIMS}")
    if not isinstance(offset, int) or offset < 0 or offset >= 2**30 or (offset and not causal):
        raise ValueError("Offset must be a nonnegative integer for causal attention")
    factor = float(scale) if scale is not None else d**-0.5
    if not math.isfinite(factor) or abs(factor) > 1e10:
        raise ValueError("Invalid scale")
    if torch.version.hip:
        from . import _fa3

        opts = _fa3.Options(
            causal,
            tuple(window_size),
            attention_chunk,
            float(softcap),
            1,
            None,
            0,
            offset if causal else -1,
        )
        result = _fa3.dense(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            None,
            (None,) * 3,
            factor,
            opts,
            return_lse,
        )
        if return_lse:
            return result[0].transpose(1, 2), result[1]
        return result.transpose(1, 2)
    return _Attn.apply(
        _aligned(q), _aligned(k), _aligned(v), offset if causal else -1, factor, return_lse, rule
    )


def decode_attention(q, k, v, position, *, scale=None, splits=None):
    """Single-query FP16 GQA over a cache. The inclusive positions are per example.

    Invalid GPU positions produce zeros without a host sync. No gradients.
    """
    if q.ndim != 3:
        raise ValueError("Expected query [B,H,D]")
    b, h, _, d, g, n = _shape(q.unsqueeze(2), k, v)
    if not q.is_cuda or q.dtype != torch.float16 or d not in DIMS:
        raise ValueError("Unsupported dtype, device or head dimension")
    if position.dtype != torch.int32 or position.shape != (b,) or position.device != q.device:
        raise ValueError("Expected an int32 position vector on the query device")
    factor = d**-0.5 if scale is None else float(scale)
    if not math.isfinite(factor) or abs(factor) > 1e10:
        raise ValueError("Invalid scale")
    out = torch.empty(q.shape, device=q.device, dtype=q.dtype)
    if splits is None:
        splits = min(16, (n + 127) // 128) if n >= 1024 and b * h <= 64 else 1
        # With few wide heads one block per head leaves most SMs idle.
        # Use capacity for a static graph shape and mask by position on device.
        if d >= 96 and b * h <= 32 and n >= 192:
            splits = min(16, max(8, (n + 63) // 64))
    if not isinstance(splits, int) or not 1 <= splits <= 32:
        raise ValueError("splits must be an integer from 1 to 32")
    args = (_aligned(q), _aligned(k), _aligned(v), position.contiguous())
    if splits == 1:
        launch("attention", f"decode_{d}", (h, b, 1), 256, (*args, out, h, g, n, factor))
    else:
        stats = torch.empty((b, h, splits, d + 2), device=q.device, dtype=torch.float32)
        launch(
            "attention", f"split_decode_{d}", (h, b, splits), 256, (*args, stats, h, g, n, factor)
        )
        launch("attention", "merge_decode", b * h, 128, (stats, out, splits, d))
    return out


def decode_block(q, k, v, position):
    """Verify up to four tentative tokens against the cache in parallel.

    Each query j sees keys up through position[b]+j, with no host read
    of the cache length. Position can change between graph replays.
    """
    return _decode_tile(q, k, v, position, 4)


def _decode_tile(q, k, v, position, limit):
    b, h, m, d, g, n = _shape(q, k, v)
    if not q.is_cuda or q.dtype != torch.float16 or d not in DIMS or m > limit:
        raise ValueError(f"Expected 1..{limit} FP16 query tokens per sequence")
    if position.dtype != torch.int32 or position.shape != (b,) or position.device != q.device:
        raise ValueError("Expected an int32 position vector on the query device")
    if m > n:
        raise ValueError("Query block exceeds capacity")
    out = torch.empty(q.shape, device=q.device, dtype=q.dtype)
    launch(
        "attention",
        f"block_decode_{d}",
        (h, b, m),
        256,
        (_aligned(q), _aligned(k), _aligned(v), position.contiguous(), out, h, g, n, d**-0.5),
    )
    return out
