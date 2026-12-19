from io import BytesIO

import pytest
import torch
from torch.nn import functional as F

from kuda._dispatch import supports_device
from kuda.nn import PackedLinear, bf16_kernel

devices = [f"cuda:{i}" for i in range(torch.cuda.device_count()) if supports_device(i)]


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("bits", [4, 5, 6, 8])
def test_frozen_and_serialized(device, bits):
    torch.manual_seed(35)
    dense = torch.nn.Linear(256, 80, device=device, dtype=torch.float16)
    layer = PackedLinear.from_linear(dense, bits)
    x = torch.randn((3, 256), device=device, dtype=torch.float16)
    with torch.inference_mode():
        got = layer(x)
        expect = F.linear(x.float(), layer.packed.dequantize().float(), dense.bias.float()).half()
        torch.testing.assert_close(got, expect, atol=0.001, rtol=0.002)
        assert layer.packed.nbytes < dense.weight.nbytes
        data = BytesIO()
        torch.save(layer.state_dict(), data)
        data.seek(0)
        other = PackedLinear.from_linear(torch.nn.Linear(256, 80, device=device), bits)
        other.load_state_dict(torch.load(data, weights_only=True))
        assert torch.equal(layer(x), other(x))
    with pytest.raises(RuntimeError):
        layer.train()(x)


@pytest.mark.parametrize("device", devices)
def test_bf16_mode(device):
    torch.manual_seed(29)
    model = torch.nn.Sequential(torch.nn.Linear(48, 64), torch.nn.RMSNorm(64, eps=1e-6)).to(
        device=device, dtype=torch.bfloat16
    )
    x = torch.randn((2, 3, 48), device=device).bfloat16().requires_grad_()
    y = F.linear(x.float(), model[0].weight.float(), model[0].bias.float()).bfloat16()
    expected = F.rms_norm(y.float(), [64], model[1].weight.float(), 1e-6).bfloat16()
    with bf16_kernel() as stats:
        actual = model(x)
        F.linear(x.float(), model[0].weight.float())
    linear = (
        "linear_native"
        if torch.version.hip or torch.cuda.get_device_capability(device)[0] >= 8
        else "linear"
    )
    assert stats.counts == {linear: 1, "rms_norm": 1}
    torch.testing.assert_close(actual.float(), expected.float(), atol=0.016, rtol=0.01)
    actual.float().square().mean().backward()
    assert all(torch.isfinite(v.grad).all() for v in [x, *model.parameters()])
