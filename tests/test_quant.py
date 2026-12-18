import pytest
import torch

from kuda._arch import CAPABILITIES
from kuda.quant import linear, pack_codes, quantize

gpu = [
    f"cuda:{i}"
    for i in range(torch.cuda.device_count())
    if torch.cuda.get_device_capability(i) in CAPABILITIES
]


@pytest.mark.parametrize("dev", gpu)
@pytest.mark.parametrize("fmt", [4, 5, 6, 8, 41, 61])
@pytest.mark.parametrize("n,k", [(1, 32), (97, 224), (129, 3584)])
def test_codes(dev, fmt, n, k):
    torch.manual_seed(190)
    bits = {41: 4, 61: 6}.get(fmt, fmt)
    q = torch.randint(-(1 << (bits - 1)), 1 << (bits - 1), (n, k), device=dev, dtype=torch.int8)
    group = 16 if bits == 6 else 32
    s = torch.rand(n, k // group, device=dev) / (2**bits)
    if fmt == 41:
        b = torch.rand_like(s)
        coeff = torch.stack((s, -b), dim=-1)
        expected = (
            (q.float() + 8) * s.repeat_interleave(group, 1) - b.repeat_interleave(group, 1)
        ).half()
    else:
        coeff = s.half() if fmt < 10 else s
        expected = (q.float() * coeff.float().repeat_interleave(group, 1)).half()
    w = pack_codes(q, coeff, fmt)
    actual = w.dequantize()
    if fmt == 41:
        torch.testing.assert_close(actual, expected, atol=0.0005, rtol=0.001)
    else:
        assert torch.equal(actual, expected)
    ids = torch.tensor([n - 1, 0, n, -1], device=dev)
    rows = w.gather(ids)
    assert torch.equal(rows[:2], actual[[n - 1, 0]]) and not rows[2:].any()
    bias = torch.randn(n, device=dev)
    for m in (0, 1, 2, 3, 4, 5, 16, 64, 79):
        x = torch.randn(k, m, device=dev, dtype=torch.float16).T
        result = linear(x, w, bias)
        target = (x.float() @ actual.float().T + bias).half()
        torch.testing.assert_close(result, target, atol=0.002, rtol=0.001)


@pytest.mark.parametrize("dev", gpu)
@pytest.mark.parametrize("bits", [4, 5, 6, 8])
def test_pack(dev, bits):
    torch.manual_seed(78)
    t = torch.randn(113, 512, device=dev)
    t[0].zero_()
    w = quantize(t, bits, chunk=19)
    reference = t.reshape(113, w.scales.shape[1], -1)
    scale = w.scales.float()[..., None]
    limit = (1 << (bits - 1)) - 1
    q = (reference / scale).round().clamp(-limit, limit)
    assert torch.equal((q * scale).view_as(t).half(), w.dequantize())
    with pytest.raises(ValueError):
        quantize(t[:, :-1], bits)
    with pytest.raises(ValueError):
        w(torch.randn(1, 512, device=dev, dtype=torch.float32))
