"""Frozen BF16 projections with checked FP16 encoding and FP32 output repair."""

import torch

from ._driver import launch
from .bf16 import B, _check

_EXCEPTION = -512  # bf16.cu uses this range for non-representable rows.


def _encode(matrix, queue=None):
    rows, width = matrix.shape
    data = torch.empty_like(matrix, dtype=torch.float16)
    scale = torch.empty(rows, device=matrix.device, dtype=torch.int32)
    launch("bf16", "bf_encode_rows", rows, 256, (matrix, data, scale, queue, width))
    return data, scale


class ScaledBF16Linear(torch.nn.Module):
    """Inference-only linear layer built from a BF16 weight matrix.

    Each weight row has a power-of-two scale. The constructor keeps original
    BF16 values only for rows which cannot be encoded exactly. It synchronizes
    once to identify these rows. Each forward pass applies the same test to
    activations, then restores or recomputes each output in FP32. A workload
    with many exceptions is better suited to bf16_linear or plain FP32.

    Use a PyTorch build with CUDA torch.mm(..., out_dtype=torch.float32).
    Move the module by device only. Keep all buffers unchanged in dtype.
    """

    @torch.no_grad()
    def __init__(self, weight, bias=None, *, out_dtype=B):
        super().__init__()
        weight = _check(weight.detach())
        if weight.ndim != 2 or min(weight.shape) < 1 or weight.shape[1] >= 2**30:
            raise ValueError("Use a nonempty BF16 matrix shaped [N,K]")
        if out_dtype not in (B, torch.float32):
            raise ValueError("Only BF16 and FP32 outputs are supported")
        self.out_dtype = out_dtype
        self.out_features, self.in_features = weight.shape
        if bias is not None:
            if (
                bias.dtype not in (B, torch.float32)
                or bias.shape != (self.out_features,)
                or bias.device != weight.device
                or bias.layout != torch.strided
            ):
                raise ValueError("Expected a BF16 or FP32 vector on the weight device")
            bias = bias.detach().float().resolve_neg().contiguous().clone()
        data, scale = _encode(weight)
        # Sizing a sparse exception bank needs a single setup-time host sync.
        missing = (scale == _EXCEPTION).nonzero().flatten()
        exceptions = weight.index_select(0, missing)
        self.register_buffer("columns", missing.int())
        self.register_buffer("encoded", data)
        self.register_buffer("exponents", scale)
        self.register_buffer("exceptions", exceptions)
        self.register_buffer("bias", bias)
        self.eval()

    @classmethod
    def from_linear(cls, layer, *, out_dtype=B):
        if not isinstance(layer, torch.nn.Linear):
            raise TypeError("Expected a torch.nn.Linear")
        return cls(layer.weight, layer.bias, out_dtype=out_dtype)

    def extra_repr(self):
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"exception_rows={len(self.exceptions)}, out_dtype={self.out_dtype}"
        )

    def forward(self, x, *, return_stats=False):
        """Optionally return [encoded rows, exception rows] for the input on device."""
        if torch.is_grad_enabled() and x.requires_grad:
            raise RuntimeError("ScaledBF16Linear is frozen. Use bf16_linear for gradients.")
        x = _check(x)
        n, k = self.out_features, self.in_features
        if x.ndim < 1 or x.size(-1) != k or x.device != self.encoded.device:
            raise ValueError("BF16 input must match the weight width and device")
        m = x.numel() // k
        if m * n >= 2**31 or self.out_dtype not in (B, torch.float32):
            raise ValueError("Invalid output shape or dtype")
        slots = self.exceptions.size(0)
        if slots > n:
            raise ValueError("Too many BF16 exception rows")
        for t, shape, dtype in (
            (self.encoded, (n, k), torch.float16),
            (self.exponents, (n,), torch.int32),
            (self.exceptions, (slots, k), B),
            (self.columns, (slots,), torch.int32),
            (self.bias, (n,), torch.float32),
        ):
            if t is not None and (
                t.device != x.device
                or t.dtype != dtype
                or t.shape != shape
                or not t.is_contiguous()
                or t.is_neg()
            ):
                raise ValueError("ScaledBF16Linear buffers must retain their original formats")
        out = torch.empty((*x.shape[:-1], n), device=x.device, dtype=self.out_dtype)
        if m == 0:
            return (
                (out, torch.zeros(2, device=x.device, dtype=torch.int32)) if return_stats else out
            )
        with torch.autocast("cuda", enabled=False):
            queue = torch.zeros(m + 1, device=x.device, dtype=torch.int32)
            act, scale = _encode(x.view(m, k), queue)
            partial = torch.mm(act, self.encoded.T, out_dtype=torch.float32)
        suffix = "" if self.out_dtype == torch.float32 else "_round"
        launch(
            "bf16",
            "bf_restore" + suffix,
            (m * n + 255) // 256,
            256,
            (scale, self.exponents, partial, self.bias, out, m * n, n),
        )
        launch(
            "bf16",
            "bf_repair" + suffix,
            min(512, (m * n + 7) // 8),
            256,
            (
                x,
                self.encoded,
                self.exponents,
                self.exceptions,
                self.columns,
                queue,
                self.bias,
                out,
                m,
                n,
                k,
                slots,
            ),
        )
        if return_stats:
            failed = queue[0]
            return out, torch.stack([m - failed, failed])
        return out
