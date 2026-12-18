"""Regression tests for batch-one projections and multi-warp decode reductions."""

from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F

from kuda import decode_attention, quantize, rms_norm
from kuda._arch import CAPABILITIES
from kuda.gguf import BLOCKS, repack
from kuda.quant import _linear_add, _mixed_qkv

devices = [
    f"cuda:{i}"
    for i in range(torch.cuda.device_count())
    if torch.cuda.get_device_capability(i) in CAPABILITIES
]


def weight(dev, fmt, n, width):
    if fmt in (5, 8):
        return quantize(torch.randn(n, width, device=dev) * 0.01, fmt)
    q4 = fmt in (42, 43)
    kind = "Q4_K" if q4 else "Q6_K"
    _, group, size = BLOCKS[kind]
    raw = torch.randint(0, 256, (n * width // group, size), device=dev, dtype=torch.uint8)
    row = raw.view(torch.float16)
    if q4:
        row[:, :2].uniform_(0.000001, 0.00002)
    else:
        row[:, 104].uniform_(-0.000005, 0.000005)
    return replace(repack(raw, kind, n, width), fp32_q4=fmt == 43)


@pytest.mark.parametrize("dev", devices)
@pytest.mark.parametrize(("fmt", "val"), [(42, 62), (43, 62), (5, 8)])
def test_mixed(dev, fmt, val):
    torch.manual_seed(347)
    width = 768
    w = [weight(dev, t, n, width) for t, n in ((fmt, 133), (fmt, 35), (val, 35))]
    for rows in (1, 2, 3, 4):
        # Deliberately unaligned input, uneven projection widths, strided bias.
        x = torch.randn(rows * width + 1, dtype=torch.float16, device=dev)[1:].view(1, rows, width)
        for bias in (None, torch.randn(203, 2, device=dev)[:, 1]):
            biases = (None,) * 3 if bias is None else bias.split((133, 35, 35))
            refs = torch.cat([p(x, b) for p, b in zip(w, biases)], dim=-1)
            actual = _mixed_qkv(x, w, bias)
            torch.testing.assert_close(actual, refs, rtol=0, atol=0)
    with pytest.raises(ValueError):
        _mixed_qkv(x, w[:-1] + [w[1]], None)


@pytest.mark.parametrize("dev", devices)
@pytest.mark.parametrize(
    "fmt,width",
    [
        (5, 224),
        (5, 896),
        (42, 256),
        (43, 3584),
        (62, 4096),
        (62, 8448),
        (62, 12288),
        (8, 2048),
        (8, 8224),
        (8, 18944),
    ],
)
def test_residual_projection(dev, fmt, width):
    torch.manual_seed(713)
    n = 137
    w = weight(dev, fmt, n, width)
    x = torch.randn(1, width, device=dev, dtype=torch.float16)
    res = torch.randn(1, n, 2, device=dev, dtype=x.dtype)[:, :, 1]
    actual = _linear_add(x, w, res)
    torch.testing.assert_close(actual, w(x) + res, rtol=0, atol=0)
    if width >= 8192:
        bias = torch.randn(n, device=dev)
        ref = F.linear(x.float(), w.dequantize().float(), bias).half()
        torch.testing.assert_close(w(x, bias), ref, atol=0.001, rtol=0.001)
    with pytest.raises(ValueError):
        _linear_add(x, w, res[:, :-1])


@pytest.mark.parametrize("dev", devices)
def test_register_norm(dev):
    torch.manual_seed(620)
    for rows in (1, 4, 5):
        for width in (1535, 1536, 2051, 3584, 4096, 4097):
            x, res = torch.randn(2, rows, width, device=dev, dtype=torch.float16)
            w = torch.randn(width, device=dev)
            for r in (None, res):
                if r is not None:
                    z, s = rms_norm(x, w, residual=r)
                    assert torch.equal(s, x + r)
                else:
                    z, s = rms_norm(x, w), x
                expected = F.rms_norm(s.float(), (width,), w, 1e-6).half()
                torch.testing.assert_close(z, expected, rtol=0.001, atol=0.0005)


@pytest.mark.parametrize("dev", devices)
def test_partition_boundary(dev):
    torch.manual_seed(823)
    for length in (191, 192, 256, 513, 1024):
        q = torch.randn(2, 16, 128, device=dev, dtype=torch.float16)
        k, v = torch.randn(2, 2, 4, length, 128, device=dev, dtype=q.dtype)
        pos = torch.tensor([0, length - 1], device=dev, dtype=torch.int32)
        # A partially filled cache must never read inactive lanes.
        k[0, :, 1:].fill_(float("nan"))
        v[0, :, 1:].fill_(float("nan"))
        plain = decode_attention(q, k, v, pos, splits=1)
        actual = decode_attention(q, k, v, pos)
        torch.testing.assert_close(actual, plain, rtol=0.001, atol=0.0006)
        torch.testing.assert_close(
            actual[0], v[0, :, 0].repeat_interleave(4, dim=0), rtol=0, atol=0
        )


@pytest.mark.parametrize("dev", devices)
@pytest.mark.parametrize(
    ("fmt", "val", "h", "d", "width"), [(43, 62, 8, 128, 3584), (5, 8, 14, 64, 896)]
)
def test_qkv_reduction_order(dev, fmt, val, h, d, width):
    from kuda import fused_qkv, rope_cache, rotary_table

    torch.manual_seed(51)
    kv = 2
    projections = [
        weight(dev, f, heads * d, width) for f, heads in [(fmt, h), (fmt, kv), (val, kv)]
    ]
    bias = torch.randn((h + 2 * kv) * d, device=dev)
    scale = torch.randn(width, device=dev)
    cs = rotary_table(40, d, device=dev)
    pos = torch.tensor([17], dtype=torch.int32, device=dev)
    a, b = torch.zeros(2, 2, 1, kv, 40, d, device=dev, dtype=torch.float16)
    for _ in range(16):
        x = torch.randn(1, width, dtype=torch.float16, device=dev)
        direct = fused_qkv(x, scale, projections, bias, cs, pos, *a)
        packed = _mixed_qkv(rms_norm(x, scale), projections, bias)
        split = rope_cache(packed, cs, *b, position=pos)
        torch.testing.assert_close(direct, split, rtol=0, atol=0)
        torch.testing.assert_close(a, b, rtol=0, atol=0)
