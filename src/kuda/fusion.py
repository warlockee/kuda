"""Fused activation, normalization, projection and cache update operators."""

import math

import torch
from torch.autograd.function import once_differentiable

from ._dispatch import launch
from .quant import PackedWeight


def _half(x):
    if not x.is_cuda or x.dtype != torch.float16 or x.layout != torch.strided:
        raise ValueError("Expected a dense FP16 CUDA tensor")
    if not x.ndim or x.shape[-1] == 0 or x.numel() >= 2**31:
        raise ValueError("Invalid element count")


def _epsilon(eps):
    if not 1e-35 <= eps <= 1e12:
        raise ValueError("Invalid normalization epsilon")
    return float(eps)


class _SwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate, up):
        if any(ctx.needs_input_grad):
            ctx.save_for_backward(gate, up)
        z = torch.empty_like(gate)
        if z.numel():
            launch(
                "fusion",
                "swiglu",
                (z.numel() + 255) // 256,
                256,
                (gate, up, z, z.numel(), gate.shape[-1], gate.shape[-1]),
            )
        return z

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        g, u = ctx.saved_tensors
        a, b = torch.empty_like(g), torch.empty_like(u)
        if g.numel():
            launch(
                "fusion",
                "swiglu_grad",
                (g.numel() + 255) // 256,
                256,
                (g, u, grad.resolve_neg().contiguous(), a, b, g.numel()),
            )
        return a, b


def swiglu(gate, up=None):
    """Compute silu(gate)*up. With one tensor, split the last dimension evenly."""
    _half(gate)
    if up is None:
        if gate.size(-1) % 2:
            raise ValueError("A combined gate and up tensor must have even width")
        half = gate.size(-1) // 2
        if not (gate.requires_grad and torch.is_grad_enabled()):
            gate = gate.resolve_neg().contiguous()
            out = torch.empty((*gate.shape[:-1], half), device=gate.device, dtype=gate.dtype)
            if out.numel():
                # The offset pointer and explicit row stride avoid splitting copies.
                launch(
                    "fusion",
                    "swiglu",
                    (out.numel() + 255) // 256,
                    256,
                    (gate, gate.view(-1)[half:], out, out.numel(), 2 * half, half),
                )
            return out
        gate, up = gate.chunk(2, dim=-1)
    _half(up)
    if gate.shape != up.shape or gate.device != up.device:
        raise ValueError("Activation shapes and devices must match")
    return _SwiGLU.apply(gate.resolve_neg().contiguous(), up.resolve_neg().contiguous())


def rms_norm(x, weight, eps=1e-6, *, residual=None):
    """FP16 inference. With residual, emit (normalized, x + residual) together."""
    _half(x)
    eps = _epsilon(eps)
    if (
        weight.shape != (x.shape[-1],)
        or weight.device != x.device
        or not weight.is_floating_point()
    ):
        raise ValueError("Expected one scale per hidden dimension")
    if residual is not None:
        _half(residual)
        if residual.shape != x.shape or residual.device != x.device:
            raise ValueError("Residual must match activations")
        residual = residual.resolve_neg().contiguous()
    x = x.resolve_neg().contiguous()
    out = torch.empty_like(x)
    summed = torch.empty_like(x) if residual is not None else None
    if out.numel():
        rows = x.numel() // x.size(-1)
        # The non-residual case also runs inside fused_qkv. Use the same
        # 256-thread reduction there and here to avoid rounding differences.
        fast = residual is not None and 1536 <= x.size(-1) <= 4096 and rows <= 4
        launch(
            "fusion",
            "norm_registers" if fast else "norm_fused",
            rows,
            1024 if fast else 256,
            (x, residual, weight.float().resolve_neg().contiguous(), out, summed, x.size(-1), eps),
        )
    return (out, summed) if residual is not None else out


def rotary_table(length, dim, theta=1e6, device="cuda"):
    """FP32 split-half cosine and sine rows for Qwen or Llama."""
    if not (
        0 < length < 2**30
        and 0 < dim <= 256
        and dim % 2 == 0
        and math.isfinite(theta)
        and theta > 0
    ):
        raise ValueError("Invalid RoPE configuration")
    omega = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32, device=device) / dim))
    phase = torch.arange(length, dtype=torch.float32, device=device)[:, None] * omega
    return torch.cat((phase.cos(), phase.sin()), dim=1)


def _cache(k, v, cs, batch, pos=None):
    _half(k)
    _half(v)
    if k.shape != v.shape or k.ndim != 4 or not k.is_contiguous() or not v.is_contiguous():
        raise ValueError("Expected contiguous cache tensors [B,KV,capacity,D]")
    if k.device != v.device or k.data_ptr() == v.data_ptr():
        raise ValueError("Use separate key and value buffers on the same device")
    b, kv, n, d = k.shape
    if b != batch or not 1 <= b <= 65535 or kv <= 0 or n <= 0 or d % 2 or not 0 < d <= 256:
        raise ValueError("Invalid cache geometry")
    if (
        cs.device != k.device
        or cs.dtype != torch.float32
        or cs.shape != (n, d)
        or not cs.is_contiguous()
    ):
        raise ValueError("Invalid rotary table")
    if pos is not None and (
        pos.shape != (batch,) or pos.dtype != torch.int32 or pos.device != k.device
    ):
        raise ValueError("Expected [B] int32 positions on the same device")
    return kv, n, d


def rope_cache(packed, cs, k, v, position=None, *, qk_norm=None, eps=1e-6):
    """Write K and V into the supplied buffers. Return head-major rotated Q.

    Prefill accepts [B,L,(H+2*KV)*D] and starts at zero or the optional position vector. Decode accepts
    [B,(H+2*KV)*D] and one inclusive int32 position per batch element.
    """
    _half(packed)
    step = packed.ndim == 2 and position is not None
    if packed.ndim != (2 if step else 3) or packed.device != k.device:
        raise ValueError("Invalid projected QKV shape or device")
    b = packed.shape[0]
    kv, n, d = _cache(k, v, cs, b, position)
    heads = packed.size(-1) // d - 2 * kv
    if packed.size(-1) % d or not 1 <= heads <= 65535 - kv or heads % kv:
        raise ValueError("Invalid query head count")
    packed = packed.resolve_neg().contiguous()
    if qk_norm is not None:
        if len(qk_norm) != 2 or any(
            t.shape != (d,) or t.dtype != torch.float32 or t.device != k.device for t in qk_norm
        ):
            raise ValueError("Expected one FP32 vector per Q/K head dimension")
        m = 1 if step else packed.size(1)
        if not 0 < m <= n:
            raise ValueError("Tokens do not fit this cache")
        q = packed.new_empty((b, heads, m, d))
        pos = None if position is None else position.contiguous()
        wq, wk = (t.resolve_neg().contiguous() for t in qk_norm)
        launch(
            "fusion",
            "rope_norm",
            (m, heads + kv, b),
            32,
            (packed, cs, q, k, v, m, heads, kv, d, n, pos, wq, wk, _epsilon(eps)),
        )
        return q.squeeze(2) if step else q
    if not step:
        m = packed.size(1)
        if not 0 < m <= n:
            raise ValueError("Prompt does not fit the cache")
        q = torch.empty((b, heads, m, d), device=k.device, dtype=k.dtype)
        pos = None if position is None else position.contiguous()
        launch(
            "fusion",
            "rope_prefill",
            (m, heads + kv, b),
            d // 2,
            (packed, cs, q, k, v, m, heads, kv, d, n, pos),
        )
    else:
        q = torch.empty((b, heads, d), device=k.device, dtype=k.dtype)
        launch(
            "fusion",
            "rope_step",
            (heads + kv, b, 1),
            d // 2,
            (packed, cs, position.contiguous(), q, k, v, heads, kv, d, n),
        )
    return q


def fused_qkv(x, weight, projections, bias, cs, position, k, v, eps=1e-6):
    """Decode-only RMSNorm, low-bit Q/K/V projections, split-half RoPE and cache write."""
    _half(x)
    eps = _epsilon(eps)
    if x.ndim != 2 or x.device != k.device or x.size(-1) > 8192:
        raise ValueError("Expected FP16 [batch,width] with width up to 8192")
    b, width = x.shape
    kv, n, d = _cache(k, v, cs, b, position)
    if position is None:
        raise ValueError("Decode requires a position tensor")
    wq, wk, wv = projections
    if not all(
        isinstance(w, PackedWeight) and w.k == width and w.device == x.device for w in projections
    ):
        raise ValueError("Invalid quantized projection")
    heads = wq.n // d
    if wq.n % d or heads % kv or wk.n != kv * d or wv.n != kv * d:
        raise ValueError("Cache mismatch with projection widths")
    if wq.gemv_format != wk.gemv_format or (wq.gemv_format, wv.gemv_format) not in (
        (4, 4),
        (5, 5),
        (5, 8),
        (6, 6),
        (8, 8),
        (41, 41),
        (44, 44),
        (41, 61),
        (61, 61),
        (42, 42),
        (42, 62),
        (62, 62),
        (43, 43),
        (43, 62),
    ):
        raise ValueError("Unsupported QKV format combination")
    if weight.shape != (width,) or weight.device != x.device or weight.dtype != torch.float32:
        raise ValueError("Expected FP32 RMSNorm weights")
    if bias is not None:
        if (
            bias.shape != (wq.n + wk.n + wv.n,)
            or bias.device != x.device
            or bias.dtype != torch.float32
        ):
            raise ValueError("Expected concatenated FP32 projection biases")
        bias = bias.resolve_neg().contiguous()
    q = torch.empty((b, heads, d), device=x.device, dtype=x.dtype)
    num = (heads + 2 * kv) * d
    launch(
        "fusion",
        f"qkv_{wq.gemv_format}_{wv.gemv_format}",
        ((num + 15) // 16, b, 1),
        256,
        (
            x.resolve_neg().contiguous(),
            weight.contiguous(),
            wq.codes,
            wq.scales,
            wk.codes,
            wk.scales,
            wv.codes,
            wv.scales,
            bias,
            cs,
            position.contiguous(),
            q,
            k,
            v,
            heads,
            kv,
            d,
            n,
            width,
            eps,
        ),
        width * 2,
    )
    return q
