"""Compact weights for KUDA linear layers. Quantize once, outside timed inference."""

from dataclasses import dataclass
from math import prod

import torch

from ._dispatch import launch

# format -> bits, group width, metadata dtype, coefficients per group
FORMATS = {
    4: (4, 32, torch.float16, 1),
    5: (5, 32, torch.float16, 1),
    6: (6, 16, torch.float16, 1),
    8: (8, 32, torch.float16, 1),
    41: (4, 32, torch.float32, 2),
    44: (4, 128, torch.float32, 2),  # affine INT4, 128 original values per group
    61: (6, 16, torch.float32, 1),
    42: (4, 256, torch.uint8, 16),
    52: (5, 256, torch.uint8, 16),
    62: (6, 256, torch.uint8, 18),
}


def _aligned(t, align=16):
    t = t.resolve_neg().contiguous()
    return t if t.data_ptr() % align == 0 else t.clone()


def _packed_bf16(dtype, fmt):
    return bool(torch.version.hip) and dtype == torch.bfloat16 and fmt in (42, 62)


def _validate_matrix(n, k):
    if n <= 0 or k <= 0 or k % 32 or max(n, k) >= 2**30:
        raise ValueError("Weights must have shape [N,K] with N>0 and K a positive multiple of 32")


@dataclass(frozen=True)
class PackedWeight:
    """Payload and group coefficients. Row-major logical shape [N,K]."""

    codes: torch.Tensor
    scales: torch.Tensor
    format: int
    k: int
    fp32_q4: bool = False

    def __post_init__(self):
        if self.format not in FORMATS:
            raise ValueError("Unsupported weight format")
        bits, group, dtype, terms = FORMATS[self.format]
        _validate_matrix(self.n, self.k)
        if self.k % group:
            raise ValueError("Missing complete quantization block")
        for t in (self.codes, self.scales):
            if not t.is_cuda or not t.is_contiguous() or t.device != self.codes.device:
                raise ValueError("Use contiguous CUDA buffers on one device")
        if self.codes.dtype != torch.uint8 or self.codes.shape != (self.n, self.k * bits // 8):
            raise ValueError("Packed payload shape or dtype mismatch")
        expected = (self.n, self.k // group) + ((terms,) if terms > 1 else ())
        if self.scales.dtype != dtype or tuple(self.scales.shape) != expected:
            raise ValueError("Group coefficient shape or dtype mismatch")
        if self.codes.data_ptr() % 16 or self.scales.data_ptr() % (
            16
            if terms == 16
            else 2
            if terms == 18
            else 8
            if terms == 2
            else self.scales.element_size()
        ):
            raise ValueError("Unaligned packed storage")

    @property
    def n(self):
        return self.codes.size(0)

    @property
    def gemv_format(self):
        return 43 if self.fp32_q4 and self.format == 42 else self.format

    @property
    def bits(self):
        return FORMATS[self.format][0]

    @property
    def nbytes(self):
        return self.codes.nbytes + self.scales.nbytes

    @property
    def device(self):
        return self.codes.device

    def dequantize(self):
        out = torch.empty((self.n, self.k), device=self.device, dtype=torch.float16)
        launch(
            "quant",
            f"unpack_{self.format}",
            (out.numel() + 4095) // 4096,
            256,
            (self.codes, self.scales, out, self.n, self.k),
        )
        return out

    def gather(self, ids, *, dtype=torch.float16):
        """Gather embedding rows. Invalid token IDs are zero-filled on the GPU."""
        if ids.device != self.device or ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("Use CUDA integer token IDs on the weight device")
        if ids.numel() > 65535:
            raise ValueError("Gather at most 65535 rows per launch")
        bf16 = _packed_bf16(dtype, self.format)
        if dtype != torch.float16 and not bf16:
            raise ValueError("BF16 embedding lookup needs compact Q4_K or Q6_K on gfx1102")
        out = torch.empty((*ids.shape, self.k), device=self.device, dtype=dtype)
        if ids.numel():
            ids = ids.contiguous()
            if ids.dtype == torch.int64:
                ids = ids.clamp(-1, self.n).int()
            launch(
                "qbf16" if bf16 else "quant",
                f"qbf_gather_{self.format}" if bf16 else f"gather_{self.format}",
                ((self.k + 2047) // 2048, ids.numel(), 1),
                128,
                (self.codes, self.scales, ids, out, self.n, self.k),
            )
        return out

    def __call__(self, x, bias=None):
        return linear(x, self, bias)


@torch.no_grad()
def pack_codes(codes, scales, fmt):
    """Pack prequantized signed integer values. For formats 41 and 44, pass q4_K minus 8."""
    if fmt not in FORMATS or fmt in (42, 52, 62):
        raise ValueError("Unknown format")
    bits, _group, dtype, _terms = FORMATS[fmt]
    if codes.ndim != 2 or codes.dtype != torch.int8 or not codes.is_cuda:
        raise ValueError("Use CUDA int8 codes with shape [N,K]")
    n, k = codes.shape
    _validate_matrix(n, k)
    if bits < 8:
        lo, hi = torch.aminmax(codes)
        if lo.item() < -(1 << (bits - 1)) or hi.item() >= (1 << (bits - 1)):
            raise ValueError("Out-of-range quantization code")
    dst = torch.empty((n, k * bits // 8), dtype=torch.uint8, device=codes.device)
    meta = _aligned(scales.detach().to(device=codes.device, dtype=dtype))
    packed = PackedWeight(dst, meta, fmt, k)
    launch("quant", f"pack_{bits}", (n * k + 4095) // 4096, 256, (codes.contiguous(), dst, n, k))
    return packed


@torch.no_grad()
def quantize(weight, bits=4, chunk=1024):
    """Symmetric round-to-nearest quantization of dense float weights.

    No implicit IEEE BF16 -> FP16 cast is used to derive scales.
    Compute group maxima in FP32 and reject unsafe inputs before packing.
    """
    if (
        bits not in (4, 5, 6, 8)
        or not weight.is_cuda
        or weight.ndim != 2
        or not weight.is_floating_point()
    ):
        raise ValueError("Expected a CUDA [N,K] matrix, bits in {4,5,6,8}")
    if chunk < 1:
        raise ValueError("chunk must be positive")
    n, k = weight.shape
    _validate_matrix(n, k)
    width = FORMATS[bits][1]
    limit = (1 << (bits - 1)) - 1
    dst = torch.empty((n, k * bits // 8), device=weight.device, dtype=torch.uint8)
    scales = torch.empty((n, k // width), device=weight.device, dtype=torch.float16)
    peak = torch.zeros((), device=weight.device)
    for start in range(0, n, chunk):
        stop = min(n, start + chunk)
        block = weight[start:stop].float().reshape(stop - start, k // width, width)
        maxima = block.abs().amax(dim=-1)
        peak = torch.maximum(peak, maxima.max())
        scale = (maxima / limit).clamp_min(2**-24).half()
        scales[start:stop].copy_(scale)
        q = (block / scale.unsqueeze(-1)).round().clamp_(-limit, limit).to(torch.int8).contiguous()
        launch(
            "quant",
            f"pack_{bits}",
            (q.numel() + 4095) // 4096,
            256,
            (q, dst[start:stop], stop - start, k),
        )
    if not peak.item() <= 65472:
        raise ValueError("Weight contains nonfinite or near-overflow values. Rescale before WnA16.")
    return PackedWeight(dst, scales, bits, k)


def _prefill_grid(m, n, k):
    # Prefer more output tiles for small matrices. If the grid would leave
    # SMs idle, also distribute the inner dimension. Cap workspace at 32 MiB.
    if m <= 32 and n < 16384:
        rows, cols, threads = 32, 64, 128
    elif m <= 64 or k < 1024:
        rows, cols, threads = (64, 128, 256) if n >= 16384 else (64, 64, 128)
    elif n < 1024 and m < 192:
        rows, cols, threads = 64, 64, 128
    else:
        rows, cols, threads = 128, 128, 256
    gx, gy = (n + cols - 1) // cols, (m + rows - 1) // rows
    count = 1
    if k >= 1024 and n < 16384 and m * n < 2**31:
        budget = min(16, k // 128, (8 * 1024 * 1024) // (m * n))
        desired = 512 if k >= 8192 else (384 if m <= 32 else 112)
        while count * 2 <= budget and gx * gy * count < desired:
            count *= 2
    if gy > 65535:
        raise ValueError("Prefill grid is too large. Chunk the prompt.")
    return rows, cols, threads, (gx, gy, count)


def _wide_row(w):
    return w.gemv_format in (62, 8) and w.k >= 8192


def _launch_wide(w, x, bias, residual, out):
    launch(
        "quant", f"wide_{w.gemv_format}", w.n, 128, (w.codes, w.scales, x, bias, residual, out, w.k)
    )


def linear(x, w, bias=None):
    """Fused FP16 or gfx1102 compact BF16 projection with FP32 accumulation."""
    bf16 = _packed_bf16(x.dtype, w.format)
    if (
        x.ndim < 1
        or x.size(-1) != w.k
        or (x.dtype != torch.float16 and not bf16)
        or x.device != w.device
    ):
        raise ValueError("Activation must have shape [...,K] and FP16 dtype on the weight device")
    if not torch.is_inference_mode_enabled() and torch.is_grad_enabled() and x.requires_grad:
        raise RuntimeError("Packed linear is for inference")
    if bias is not None:
        if bias.shape != (w.n,) or bias.device != w.device or not bias.is_floating_point():
            raise ValueError("Bias must have shape [N] on the weight device")
        bias = bias.float().resolve_neg().contiguous()
    x = _aligned(x)
    m = prod(x.shape[:-1])
    out = torch.empty((*x.shape[:-1], w.n), device=x.device, dtype=x.dtype)
    if not m:
        return out
    common = (w.codes, w.scales, x, bias, out)
    if bf16:
        if m == 1 and w.k >= 8192:
            launch("qbf16", f"qbf_wide_{w.format}", w.n, 128, (*common, w.n, w.k))
        elif m <= 4:
            launch("qbf16", f"qbf_mv_{w.format}_{m}", (w.n + 3) // 4, 128, (*common, w.n, w.k))
        else:
            grid = ((w.n + 127) // 128, (m + 63) // 64, 1)
            if grid[1] > 65535:
                raise ValueError("Prefill grid is too large. Chunk the prompt.")
            launch("qbf16", f"qbf_wmma_{w.format}", grid, 256, (*common, m, w.n, w.k))
    elif m == 1 and _wide_row(w):
        _launch_wide(w, x, bias, None, out)
    elif m <= 4:
        launch("quant", f"mv_{w.gemv_format}_{m}", (w.n + 3) // 4, 128, (*common, w.n, w.k))
    elif torch.version.hip:
        rows = 64 if m <= 64 else 128
        grid = ((w.n + 127) // 128, (m + rows - 1) // rows, 1)
        if grid[1] > 65535:
            raise ValueError("Prefill grid is too large. Chunk the prompt.")
        launch("prefill", f"wmma_{w.format}_{rows}", grid, 4 * rows, (*common, m, w.n, w.k))
    else:
        rows, cols, threads, grid = _prefill_grid(m, w.n, w.k)
        count = grid[2]
        tmp = (
            None
            if count == 1
            else torch.empty((count, m, w.n), device=x.device, dtype=torch.float32)
        )
        launch(
            "prefill", f"mm_{w.format}_{rows}_{cols}", grid, threads, (*common, tmp, m, w.n, w.k)
        )
        if tmp is not None:
            launch(
                "prefill", "merge_mm", (m * w.n + 255) // 256, 256, (tmp, bias, out, m, w.n, count)
            )
    return out


def concatenate(*weights):
    if not weights or len({(w.device, w.format, w.k, w.fp32_q4) for w in weights}) != 1:
        raise ValueError("Concatenation requires compatible packed matrices")
    return PackedWeight(
        torch.cat([w.codes for w in weights]),
        torch.cat([w.scales for w in weights]),
        weights[0].format,
        weights[0].k,
        weights[0].fp32_q4,
    )


MIXED_QKV = {(42, 42, 62): "q4q6_42", (43, 43, 62): "q4q6_43", (5, 5, 8): "q5q8_5"}


def _mixed_qkv(x, projections, bias):
    q, k, v = projections
    bf16 = _packed_bf16(x.dtype, q.format) and (q.format, k.format, v.format) == (42, 42, 62)
    symbol = MIXED_QKV.get((q.gemv_format, k.gemv_format, v.gemv_format))
    m = prod(x.shape[:-1])
    if (
        not 1 <= m <= 4
        or x.size(-1) != q.k
        or q.k != k.k
        or k.k != v.k
        or k.n != v.n
        or symbol is None
        or (x.dtype != torch.float16 and not bf16)
    ):
        raise ValueError("Invalid mixed projection")
    n = q.n + 2 * k.n
    if bias is not None and (bias.shape != (n,) or bias.dtype != torch.float32):
        raise ValueError("Expected FP32 projection bias")
    out = x.new_empty((*x.shape[:-1], n))
    launch(
        "qbf16" if bf16 else "quant",
        f"qbf_qkv_{m}" if bf16 else f"{symbol}_{m}",
        (n + 3) // 4,
        128,
        (
            q.codes,
            q.scales,
            k.codes,
            k.scales,
            v.codes,
            v.scales,
            _aligned(x),
            bias.resolve_neg().contiguous() if bias is not None else None,
            out,
            q.n,
            k.n,
            q.k,
        ),
    )
    return out


def _linear_add(x, w, residual):
    if (
        x.numel() != w.k
        or x.shape[-1] != w.k
        or residual.numel() != w.n
        or residual.shape != (*x.shape[:-1], w.n)
        or x.dtype != torch.float16
        or residual.dtype != x.dtype
        or w.gemv_format not in (5, 42, 43, 44, 62, 8)
    ):
        raise ValueError("Invalid residual projection")
    out = x.new_empty(residual.shape)
    x = _aligned(x)
    residual = residual.resolve_neg().contiguous()
    if _wide_row(w):
        _launch_wide(w, x, None, residual, out)
    else:
        launch(
            "quant",
            f"mv_add_{w.gemv_format}",
            (w.n + 3) // 4,
            128,
            (w.codes, w.scales, x, residual, out, w.n, w.k),
        )
    return out
