import pytest
import torch

from kuda._arch import CAPABILITIES
from kuda.gguf import BLOCKS, repack

devices = [
    f"cuda:{i}"
    for i in range(torch.cuda.device_count())
    if torch.cuda.get_device_capability(i) in CAPABILITIES
]


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("kind", ["Q4_K", "Q6_K"])
@pytest.mark.parametrize("k", [256, 768, 3584])
def test_compact(device, kind, k):
    torch.manual_seed(1)
    n = 137
    _, g, bytes_per_block = BLOCKS[kind]
    raw = torch.randint(0, 256, (n * k // g, bytes_per_block), device=device, dtype=torch.uint8)
    if kind == "Q4_K":
        raw.view(torch.float16)[:, :2].uniform_(0.00001, 0.00025)
    else:
        raw.view(torch.float16)[:, 104].uniform_(-0.00001, 0.00001)
    w = repack(raw, kind, n, k)
    expanded = repack(raw, kind, n, k, compact=False)
    assert w.nbytes == raw.nbytes < expanded.nbytes
    assert torch.equal(w.dequantize(), expanded.dequantize())
    for m in [1, 2, 3, 4, 11, 32, 63, 67, 127, 128, 129]:
        x = torch.randn(m, k, dtype=torch.float16, device=device)
        torch.testing.assert_close(w(x), expanded(x), atol=0, rtol=0)


@pytest.mark.parametrize("device", devices)
def test_fp32_q4_dot(device):
    from kuda.quant import PackedWeight

    gguf = pytest.importorskip("gguf")
    torch.manual_seed(413)
    n, k = 256, 3584
    raw = torch.randint(0, 256, (n * k // 256, 144), device=device, dtype=torch.uint8)
    raw.view(torch.float16)[:, :2].uniform_(0.00005, 0.0003)
    w = repack(raw, "Q4_K", n, k)
    full = PackedWeight(w.codes, w.scales, w.format, w.k, True)
    ref = gguf.quants.dequantize(raw.cpu().numpy(), gguf.GGMLQuantizationType.Q4_K)
    fp32 = torch.from_numpy(ref).view(n, k).to(device)
    for m in (1, 2, 3, 4):
        x = torch.randn((m, k), dtype=torch.float16, device=device)
        expected = (x.float() @ fp32.T).half()
        torch.testing.assert_close(full(x), expected, atol=0.0005, rtol=0.001)
    assert torch.equal(w.dequantize(), full.dequantize())


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize(
    "n,m,k",
    [(3968, 32, 2048), (513, 128, 3584), (16385, 36, 1024), (3584, 128, 4096), (16640, 129, 1024)],
)
def test_prefill_tiles(device, n, m, k):
    from kuda.quant import quantize

    torch.manual_seed(62)
    w = quantize(torch.randn(n, k, device=device) * 0.015, 4)
    x = torch.randn(m, k, device=device, dtype=torch.float16)
    bias = torch.randn(n, device=device) * 0.2
    out = w(x, bias)
    expect = (x.float() @ w.dequantize().float().T + bias).half()
    torch.testing.assert_close(out, expect, atol=0.001, rtol=0.001)
