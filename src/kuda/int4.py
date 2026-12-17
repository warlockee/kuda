"""Load the common AutoAWQ GEMM and GPTQ INT4 checkpoint layouts."""

import torch

from ._driver import launch
from .quant import PackedWeight, _validate_matrix


def checkpoint_format(config):
    method = config.get("quant_method")
    if method not in ("awq", "gptq") or config.get("bits", config.get("w_bit")) != 4:
        raise ValueError("Expected an AWQ GEMM or GPTQ INT4 checkpoint")
    if method == "awq":
        if str(config.get("version", "gemm")).lower() != "gemm" or not config.get(
            "zero_point", True
        ):
            raise ValueError("Expected AWQ GEMM with explicit zero points")
        return "awq"
    fmt = config.get("checkpoint_format", "gptq") or "gptq"
    if fmt not in ("gptq", "gptq_v2") or config.get("desc_act") or config.get("dynamic"):
        raise ValueError("Expected GPTQ v1/v2 with contiguous groups and fixed INT4 precision")
    return fmt


@torch.no_grad()
def repack_int4(qweight, qzeros, scales, *, layout, group_size, g_idx=None):
    """Convert existing affine INT4 values into a PackedWeight on the same GPU.

    AWQ GEMM packs eight permuted output columns per word. GPTQ packs eight
    inputs and stores zero points minus one in v1, verbatim in v2. Groups
    must be contiguous. No calibration, requantization or dense FP16 copy.
    """
    if layout not in ("awq", "gptq", "gptq_v2"):
        raise ValueError("Unknown INT4 packing")
    if (
        not scales.is_cuda
        or scales.dtype not in (torch.float16, torch.float32, torch.bfloat16)
        or any(
            t.ndim != 2 or t.layout != torch.strided or t.device != scales.device
            for t in (qweight, qzeros, scales)
        )
        or qweight.dtype != torch.int32
        or qzeros.dtype != torch.int32
    ):
        raise ValueError("Expected packed INT32 matrices and floating point scales on one GPU")
    groups, n = scales.shape
    awq = layout == "awq"
    k = qweight.size(0) * (1 if awq else 8)
    _validate_matrix(n, k)
    if group_size == -1:
        group_size = k
    if (
        not isinstance(group_size, int)
        or group_size <= 0
        or group_size % 32
        or k != groups * group_size
        or k > 65535 * 128
        or n % 8
        or qzeros.shape != (groups, n // 8)
        or qweight.size(1) != (n // 8 if awq else n)
    ):
        raise ValueError("INT4 shape mismatch or unsupported group size")
    if g_idx is not None and (
        awq
        or g_idx.device != scales.device
        or g_idx.dtype != torch.int32
        or g_idx.shape != (k,)
        or not torch.equal(
            g_idx, torch.arange(k, dtype=torch.int32, device=scales.device) // group_size
        )
    ):
        raise ValueError("Noncontiguous GPTQ g_idx is not supported")
    target = 128 if group_size % 128 == 0 else 32
    device = scales.device
    data = torch.empty((n, k // 2), device=device, dtype=torch.uint8)
    coeff = torch.empty((n, k // target, 2), device=device, dtype=torch.float32)
    launch(
        "quant",
        "affine_repack",
        ((n + 31) // 32, (k + 127) // 128, 1),
        (32, 8, 1),
        (
            qweight.resolve_neg().contiguous(),
            qzeros.resolve_neg().contiguous(),
            scales.float().resolve_neg().contiguous(),
            data,
            coeff,
            n,
            k,
            group_size,
            target,
            int(awq),
            int(layout == "gptq"),
        ),
    )
    return PackedWeight(data, coeff, 44 if target == 128 else 41, k)
