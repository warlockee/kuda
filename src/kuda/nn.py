"""Optional PyTorch layers for inference and BF16 compatibility."""

from collections import Counter

import torch
from torch.nn import functional as F
from torch.overrides import TorchFunctionMode

from ._arch import NATIVE_BF16
from ._dispatch import supports_device
from ._driver import capability
from .bf16 import bf16_linear, bf16_rms_norm
from .quant import PackedWeight, quantize


class PackedLinear(torch.nn.Module):
    """A frozen W4/W5/W6/W8 projection with packed state_dict buffers.

    Construct on a CUDA device from an existing Linear or PackedWeight.
    Move by device only. Dtype conversion of the metadata is unsupported.
    """

    def __init__(self, weight, bias=None):
        super().__init__()
        if not isinstance(weight, PackedWeight):
            raise TypeError("Use PackedLinear.from_linear to quantize a torch.nn.Linear")
        self.in_features, self.out_features = weight.k, weight.n
        self.format = weight.format
        self.fp32_q4 = weight.fp32_q4
        if bias is not None:
            if bias.shape != (weight.n,) or not bias.is_floating_point():
                raise ValueError("Invalid bias")
            bias = bias.detach().to(device=weight.device, dtype=torch.float32).contiguous().clone()
        self.register_buffer("codes", weight.codes.detach())
        self.register_buffer("scales", weight.scales.detach())
        self.register_buffer("bias", bias)
        self.eval()

    @classmethod
    def from_linear(cls, layer, bits=4):
        if not isinstance(layer, torch.nn.Linear):
            raise TypeError("Expected a torch.nn.Linear")
        return cls(quantize(layer.weight.detach(), bits), layer.bias)

    @property
    def packed(self):
        return PackedWeight(self.codes, self.scales, self.format, self.in_features, self.fp32_q4)

    def forward(self, x):
        if self.training:
            raise RuntimeError("PackedLinear is frozen. Use eval() for inference.")
        return self.packed(x, self.bias)

    def get_extra_state(self):
        return (1, self.format, self.in_features, self.out_features, self.fp32_q4)

    def set_extra_state(self, state):
        if state != self.get_extra_state():
            raise RuntimeError("Incompatible packed format or shape")

    def extra_repr(self):
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bits={self.packed.bits}, bias={self.bias is not None}"
        )


class bf16_kernel(TorchFunctionMode):
    """Thread-local BF16 dispatch for Linear and last-dimension RMSNorm.

    Keeps all unrelated PyTorch calls untouched. Combine with sdpa_kernel
    for FP32 attention over BF16 inputs. This does not change autocast,
    device capability queries, or PyTorch's global operator registry.
    """

    def __init__(self):
        super().__init__()
        self.counts = Counter()

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = {} if kwargs is None else kwargs
        if func not in (F.linear, F.rms_norm):
            return func(*args, **kwargs)

        def get(index, name, default=None):
            return args[index] if len(args) > index else kwargs.get(name, default)

        x = get(0, "input")
        if (
            not isinstance(x, torch.Tensor)
            or not x.is_cuda
            or x.dtype != torch.bfloat16
            or not supports_device(x.device)
            or x.layout != torch.strided
        ):
            return func(*args, **kwargs)
        if func is F.linear:
            w = get(1, "weight")
            if isinstance(w, torch.Tensor) and w.dtype == torch.bfloat16 and w.ndim == 2:
                bias = get(2, "bias")
                native = torch.version.hip or capability(x.device) in NATIVE_BF16
                if native and (bias is None or bias.dtype == x.dtype):
                    self.counts["linear_native"] += 1
                    return func(*args, **kwargs)
                result = bf16_linear(x, w, bias)
                self.counts["linear"] += 1
                return result
        if func is F.rms_norm:
            shape = get(1, "normalized_shape")
            w = get(2, "weight")
            eps = get(3, "eps")
            if (
                isinstance(w, torch.Tensor)
                and x.ndim
                and isinstance(shape, (list, tuple))
                and tuple(shape) == (x.size(-1),)
                and w.dtype in (torch.bfloat16, torch.float32)
            ):
                result = bf16_rms_norm(x, w, torch.finfo(torch.float32).eps if eps is None else eps)
                self.counts["rms_norm"] += 1
                return result
        return func(*args, **kwargs)
