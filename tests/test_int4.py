"""Encode in the checkpoint's column order independently of CUDA repacking."""

import pytest
import torch

from kuda import repack_int4
from kuda._arch import CAPABILITIES
from kuda.int4 import checkpoint_format

devices = [
    f"cuda:{i}"
    for i in range(torch.cuda.device_count())
    if torch.cuda.get_device_capability(i) in CAPABILITIES
]


def _words(t, awq):
    v = t.reshape(*t.shape[:-1], -1, 8)
    if awq:
        v = v[..., [0, 2, 4, 6, 1, 3, 5, 7]]
    word = torch.zeros_like(v[..., 0], dtype=torch.int32)
    for i in reversed(range(8)):
        word = (word << 4) | v[..., i]
    return word


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("group", [32, 64, 128, -1])
@pytest.mark.parametrize("layout", ["awq", "gptq", "gptq_v2"])
def test_checkpoint_packing(device, group, layout):
    torch.manual_seed(917)
    n, k = 72, 384
    code = torch.randint(0, 16, (k, n), dtype=torch.int32, device=device)
    width = k if group == -1 else group
    scales = torch.rand(k // width, n, device=device, dtype=torch.half) * 0.03
    zeros = torch.randint(1, 16, scales.shape, dtype=torch.int32, device=device)
    awq = layout == "awq"
    qweight = _words(code, True) if awq else _words(code.T, False).T.contiguous()
    qzeros = _words(zeros - int(layout == "gptq"), awq)
    groups = torch.arange(k, device=device, dtype=torch.int32) // width
    weight = repack_int4(
        qweight, qzeros, scales, layout=layout, group_size=group, g_idx=None if awq else groups
    )
    dense = ((code - zeros[groups]) * scales[groups].float()).T.contiguous()
    assert weight.nbytes == n * k // 2 + n * k // (128 if width % 128 == 0 else 32) * 8
    assert torch.equal(weight.dequantize(), dense.half())
    bias = torch.rand(n, dtype=torch.half, device=device)
    for m in (1, 2, 4, 5, 33):
        x = torch.randn(m, k, dtype=torch.half, device=device)
        exact = dense if m <= 4 and weight.format == 44 else dense.half().float()
        ref = x.float() @ exact.T + bias.float()
        torch.testing.assert_close(weight(x, bias).float(), ref, atol=0.003, rtol=0.001)
    if not awq:
        with pytest.raises(ValueError):
            repack_int4(qweight, qzeros, scales, layout=layout, group_size=group, g_idx=groups + 1)
    with pytest.raises(ValueError):
        repack_int4(qweight, qzeros, scales, layout=layout, group_size=16)


@pytest.mark.parametrize(
    "case",
    [
        {"quant_method": "awq", "version": "gemv", "bits": 4},
        {"quant_method": "gptq", "desc_act": True, "bits": 4},
        {"quant_method": "gptq", "bits": 8},
        {"quant_method": "awq", "bits": 4, "zero_point": False},
    ],
)
def test_unsupported_layouts(case):
    with pytest.raises(ValueError):
        checkpoint_format(case)
