import pytest
import torch

from kuda._dispatch import supports_device
from kuda.bf16 import bf16_linear, bf16_rms_norm, bf16_swiglu, from_bf16, to_bf16

devices = [f"cuda:{i}" for i in range(torch.cuda.device_count()) if supports_device(i)]
B = torch.bfloat16


@pytest.mark.parametrize("dev", devices)
def test_storage(dev):
    # Every 16-bit encoding, including signed zero, infinity and NaNs.
    a = torch.arange(65536, dtype=torch.int32, device=dev)
    bf = a.short().view(B)
    wide = from_bf16(bf)
    assert torch.equal(wide.view(torch.int32), a << 16)
    for low in [0, 1, 32767, 32768, 32769, 65535]:
        x = ((a << 16) | low).view(torch.float32)
        got = to_bf16(x)
        finite = ~x.isnan()
        expected = x.to(B)
        assert torch.equal(got.view(torch.int16)[finite], expected.view(torch.int16)[finite])
        assert got[~finite].isnan().all()


@pytest.mark.parametrize("dev", devices)
def test_tiles(dev):
    torch.manual_seed(51)
    # Exceeds FP16 by many orders of magnitude but not BF16 or FP32.
    x = (torch.randn(31, 45, device=dev) * 2.0**65).to(B)
    w = (torch.randn(19, 45, device=dev) * 2.0**-65).to(B)
    res, counts = bf16_linear(x, w, out_dtype=torch.float32, return_stats=True)
    assert counts.tolist() == [12, 0], counts
    assert torch.isfinite(res).all()
    torch.testing.assert_close(res, x.float() @ w.float().T, atol=2e-5, rtol=1e-5)
    # Wide dynamic range triggers the scaled-FP16 fallback only on CUDA.
    x.fill_(1)
    w.fill_(1)
    x[0, 0] = 2.0**90
    x[0, 1] = 2.0**-90
    w[0, 0] = 2.0**-90
    w[0, 1] = 2.0**90
    out, counts = bf16_linear(x, w, out_dtype=torch.float32, return_stats=True)
    if torch.version.hip:
        assert counts.tolist() == [12, 0]
    else:
        assert counts[0] > 0 and counts[1] > 0
    torch.testing.assert_close(out, x.float() @ w.float().T, atol=2e-5, rtol=1e-5)
    assert out[0, 0].item() == 45.0


@pytest.mark.parametrize("dev", devices)
def test_train(dev):
    torch.manual_seed(88)
    t = [
        torch.randn(*shape, device=dev).to(B).requires_grad_()
        for shape in [(3, 9, 53), (47, 53), (47,), (47,)]
    ]
    x, w, bias, norm = t
    z = bf16_linear(x, w, bias)
    ref = torch.nn.functional.linear(x.float(), w.float(), bias.float()).to(B)
    y = bf16_swiglu(bf16_rms_norm(z, norm), z)
    expected = torch.nn.functional.rms_norm(ref.float(), (47,), norm.float(), 1e-6).to(B)
    expected = (torch.nn.functional.silu(expected.float()) * ref.float()).to(B)
    torch.testing.assert_close(y, expected, rtol=0.01, atol=0.005)
    a, b = [torch.autograd.grad(out, t, torch.ones_like(out)) for out in (y, expected)]
    for u, v in zip(a, b):
        torch.testing.assert_close(u.float(), v.float(), rtol=0.02, atol=0.04)


@pytest.mark.parametrize("dev", devices)
def test_large_norm(dev):
    x = torch.tensor([[1e30, -1e30, 1e-30, 0], [0.0, 0.0, 0.0, 0.0]], device=dev, dtype=B)
    y = bf16_rms_norm(x, torch.ones(4, device=dev))
    expected = torch.nn.functional.rms_norm(x.double(), (4,), eps=1e-6).to(B)
    assert torch.isfinite(y).all()
    torch.testing.assert_close(y, expected, rtol=0, atol=0)
