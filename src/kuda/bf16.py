"""BF16 compatibility without pretending that Volta has native BF16 execution.

Inputs are BF16 storage. Tiled matrix products use losslessly scaled FP16
WMMA or a per-tile FP32 fallback. Arithmetic and the final sum are FP32.
"""

from math import prod

import torch
from torch.autograd.function import once_differentiable

from ._driver import launch

B = torch.bfloat16


def _check(x, dtype=B):
    if x.dtype != dtype or not x.is_cuda or x.layout != torch.strided or x.numel() >= 2**31:
        raise ValueError(f"Expected a strided CUDA {dtype} tensor with fewer than 2**31 elements")
    return x.resolve_neg().contiguous()


class _Cast(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, widen):
        out = torch.empty_like(x, dtype=torch.float32 if widen else B)
        ctx.dtype = x.dtype
        if x.numel():
            launch(
                "bf16",
                "bf_widen" if widen else "bf_round",
                (x.numel() + 255) // 256,
                256,
                (x, out, x.numel()),
            )
        return out

    @staticmethod
    def backward(ctx, dy):
        return dy.to(ctx.dtype), None


def to_bf16(x):
    """IEEE round to nearest even, including subnormals and quiet NaNs."""
    return _Cast.apply(_check(x, torch.float32), False)


def from_bf16(x):
    """Widen the bit pattern without changing the exponent."""
    return _Cast.apply(_check(x), True)


class _Linear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, bias, fp32, diagnostics):
        k = x.size(-1)
        m = prod(x.shape[:-1])
        n = w.size(0)
        out = torch.empty((*x.shape[:-1], n), device=x.device, dtype=torch.float32 if fp32 else B)
        if m:
            launch(
                "bf16",
                "bf_linear_fp32" if fp32 else "bf_linear",
                ((n + 15) // 16, (m + 15) // 16, 1),
                32,
                (x, w, bias, out, m, n, k, diagnostics),
            )
        ctx.save_for_backward(x, w)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        x, w = ctx.saved_tensors
        with torch.autocast("cuda", enabled=False):
            d = dy.float().reshape(-1, w.size(0))
            dx = (d @ w.float()).reshape_as(x).to(B) if ctx.needs_input_grad[0] else None
            dw = (d.T @ x.float().reshape(-1, w.size(1))).to(B) if ctx.needs_input_grad[1] else None
            db = d.sum(0) if ctx.needs_input_grad[2] else None
        return dx, dw, db, None, None


def bf16_linear(x, weight, bias=None, *, out_dtype=B, return_stats=False):
    """Widening linear projection with an optional exact-input WMMA path.

    With return_stats, the second return value is a CUDA int32 tensor
    [WMMA tiles, fallback tiles]. No device-to-host synchronization occurs.
    A successful input round trip does not imply bit-identical reductions.
    """
    x, w = _check(x), _check(weight)
    if (
        not x.ndim
        or w.ndim != 2
        or x.size(-1) != w.size(1)
        or x.device != w.device
        or min(w.shape) < 1
        or prod(x.shape[:-1]) > 65535 * 16
        or x.numel() // w.size(1) * w.size(0) >= 2**31
    ):
        raise ValueError("Expected matching [...,K] and [N,K] on one GPU")
    if out_dtype not in (B, torch.float32):
        raise ValueError("Only FP32 and BF16 results are supported")
    if bias is not None:
        if (
            bias.shape != (w.size(0),)
            or bias.device != x.device
            or bias.dtype not in (B, torch.float32)
        ):
            raise ValueError("Expected N BF16 or FP32 bias values on the input device")
        bias = bias.float().resolve_neg().contiguous()
    stats = torch.zeros(2, dtype=torch.int32, device=x.device) if return_stats else None
    out = _Linear.apply(x, w, bias, out_dtype == torch.float32, stats)
    return (out, stats) if return_stats else out


class _Norm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, eps):
        out = torch.empty_like(x)
        if x.numel():
            launch("bf16", "bf_norm", x.numel() // x.size(-1), 256, (x, w, out, x.size(-1), eps))
        ctx.save_for_backward(x, w)
        ctx.eps = eps
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        x, w = ctx.saved_tensors
        a = x.float()
        scale = a.abs().amax(dim=-1, keepdim=True).clamp_min(ctx.eps**0.5)
        v = a / scale
        inv = (v.square().mean(-1, keepdim=True) + (ctx.eps / scale) / scale).rsqrt()
        z = v * inv
        g = dy.float()
        t = g * w
        dx = ((t - z * (z * t).mean(-1, keepdim=True)) * inv) / scale
        return dx.to(B), (g * z).reshape(-1, w.numel()).sum(0), None


def bf16_rms_norm(x, weight, eps=1e-6):
    """Rescale before squaring so large finite BF16 activations need not overflow."""
    x = _check(x)
    if (
        not x.ndim
        or x.size(-1) == 0
        or weight.shape != (x.size(-1),)
        or x.device != weight.device
        or weight.dtype not in (B, torch.float32)
        or not 1e-35 <= eps <= 1e12
    ):
        raise ValueError("Expected a matching scale vector and positive epsilon")
    return _Norm.apply(x, weight.float().resolve_neg().contiguous(), float(eps))


class _Gate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y):
        out = torch.empty_like(x)
        if x.numel():
            launch("bf16", "bf_swiglu", (x.numel() + 255) // 256, 256, (x, y, out, x.numel()))
        ctx.save_for_backward(x, y)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        a, b = ctx.saved_tensors
        x = a.float()
        s = x.sigmoid()
        return (grad.float() * b.float() * s * (1 + x * (1 - s))).to(B), (
            grad.float() * (x * s)
        ).to(B)


def bf16_swiglu(gate, up):
    gate, up = _check(gate), _check(up)
    if gate.shape != up.shape or gate.device != up.device:
        raise ValueError("Matching shapes and devices are required")
    return _Gate.apply(gate, up)
