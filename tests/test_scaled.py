import pytest
import torch
from torch.nn import functional as F

from kuda._arch import CAPABILITIES
from kuda.scaled import ScaledBF16Linear

devices = [
    f"cuda:{i}"
    for i in range(torch.cuda.device_count())
    if torch.cuda.get_device_capability(i) in CAPABILITIES
]
B = torch.bfloat16


@pytest.mark.parametrize("dev", devices)
@pytest.mark.parametrize("m,n,k", [(1, 17, 3), (17, 31, 65), (128, 224, 1024), (32, 2112, 3584)])
def test_projection(dev, m, n, k):
    torch.manual_seed(864)
    x = torch.randn(2, m, k, device=dev).transpose(0, 1).to(B)
    linear = torch.nn.Linear(k, n, device=dev, dtype=torch.float32).to(dtype=B)
    layer = ScaledBF16Linear.from_linear(linear, out_dtype=torch.float32)
    y, stats = layer(x, return_stats=True)
    assert stats.tolist() == [2 * m, 0]
    assert not layer.exceptions.numel() and not list(layer.parameters())
    expected = F.linear(x.float(), linear.weight.float(), linear.bias.float())
    torch.testing.assert_close(y, expected, rtol=0.0003, atol=0.00004)
    assert layer(x[:0]).shape == (0, 2, n)
    with pytest.raises(RuntimeError):
        layer(x.detach().requires_grad_())
    with pytest.raises(ValueError):
        layer(x.float())


@pytest.mark.parametrize("dev", devices)
def test_exception_rows(dev):
    x = torch.ones(5, 69, device=dev, dtype=B)
    w = torch.ones(13, 69, device=dev, dtype=B)
    x[0, 0] = 2.0**90
    x[0, 1] = 2.0**-90
    w[1, 0] = 2.0**-90
    w[1, 1] = 2.0**90
    w[4, 9] = 2.0**-91
    w[4, 10] = 2.0**87
    x[3] = 0
    w[8] = 0
    bias = torch.ones(13, device=dev, dtype=torch.float32)
    layer = ScaledBF16Linear(w, bias, out_dtype=torch.float32)
    assert len(layer.exceptions) == 2
    y, stats = layer(x, return_stats=True)
    assert stats.tolist() == [4, 1]
    expected = F.linear(x.float(), w.float(), bias)
    assert torch.isfinite(y).all() and y[0, 1].item() == 70.0
    torch.testing.assert_close(y, expected, rtol=0, atol=0)
    w.fill_(0)
    bias.fill_(0)
    assert torch.equal(layer(x), y)


@pytest.mark.parametrize("dev", devices)
def test_graph_scale_changes(dev):
    from kuda._replay import Replay

    torch.manual_seed(123)
    x = (torch.randn(17, 48, device=dev) * 2.0**65).to(B)
    w = (torch.randn(32, 48, device=dev) * 2.0**-65).to(B)
    module = ScaledBF16Linear(w)
    replay = Replay(True)
    for z in [x, torch.ones_like(x), x.neg()]:
        a = replay(module, z)
        expected = F.linear(z.float(), w.float()).to(B)
        torch.testing.assert_close(a, expected, rtol=0.01, atol=0.00002)
    assert replay.captures == 1
    assert len(module.exceptions) == 0


@pytest.mark.parametrize("dev", devices)
def test_non_finite_and_denorm(dev):
    w = torch.arange(1, 19, device=dev).view(3, 6).to(B)
    w[0, 2] = float("inf")
    x = torch.ones(4, 6, device=dev, dtype=B)
    x[0] = 2.0**-132
    x[1, 0] = float("nan")
    x[2, 0] = float("-inf")
    layer = ScaledBF16Linear(w, out_dtype=torch.float32)
    y = layer(x)
    ref = x.float() @ w.float().T
    torch.testing.assert_close(y, ref, atol=0, rtol=0, equal_nan=True)


@pytest.mark.parametrize("dev", devices)
def test_shape_and_dtype_guards(dev):
    x = torch.ones(128, device=dev, dtype=B)
    w = torch.ones(8, 128, device=dev, dtype=B)
    layer = ScaledBF16Linear(w)
    assert layer(x).shape == (8,)
    with pytest.raises(ValueError):
        layer(x[1:])
    with pytest.raises(ValueError):
        layer.float()(x)
    with pytest.raises(ValueError):
        ScaledBF16Linear(w.float())
    with pytest.raises(ValueError):
        ScaledBF16Linear(w, torch.ones(7, device=dev, dtype=B))


@pytest.mark.parametrize("dev", devices)
def test_graph_changes_in_exception_count(dev):
    import kuda
    from kuda._replay import Replay

    m, n, k = 259, 127, 137
    x = torch.ones(m, k, device=dev, dtype=B)
    w = torch.ones(n, k, device=dev, dtype=B)
    w[::2, 0] = 2.0**-85
    layer = kuda.ScaledBF16Linear(w, out_dtype=torch.float32)
    replay = Replay(True)
    for count in [0, 3, m, 1, 0]:
        incoming = x.clone()
        incoming[:count, -1] = 2.0**-85
        y, stats = replay(lambda z: layer(z, return_stats=True), incoming)
        assert stats.tolist() == [m - count, count]
        expected = F.linear(incoming.float(), w.float())
        torch.testing.assert_close(y, expected, rtol=0, atol=0)
    assert replay.captures == 1


@pytest.mark.parametrize("dev", devices)
def test_bf16_model_conversion(dev):
    import kuda

    torch.manual_seed(65)
    shared = torch.nn.Linear(64, 64, device=dev, dtype=torch.float32).bfloat16()
    model = torch.nn.Sequential(shared, torch.nn.SiLU(), shared).eval()
    x = torch.randn(7, 64, device=dev).bfloat16()

    def ref(t):
        return F.linear(t.float(), shared.weight.float(), shared.bias.float()).to(B)

    with torch.inference_mode():
        expected = ref(F.silu(ref(x)))
        before = shared.register_forward_hook(lambda *args: None)
        with pytest.raises(ValueError):
            kuda.freeze_bf16_linears_(model)
        before.remove()
        assert model[0] is shared
        kuda.freeze_bf16_linears_(model)
        assert isinstance(model[0], kuda.ScaledBF16Linear)
        assert model[0] is model[2]
        torch.testing.assert_close(model(x), expected, rtol=0.012, atol=0.003)
    with pytest.raises(ValueError):
        kuda.freeze_bf16_linears_(model)
    with pytest.raises(TypeError):
        kuda.freeze_bf16_linears_(shared)
    with pytest.raises(ValueError):
        kuda.freeze_bf16_linears_(torch.nn.Sequential(shared))


def test_no_cpu_replacement():
    import kuda

    layer = torch.nn.Linear(16, 16).bfloat16()
    seq = torch.nn.Sequential(layer).eval()
    with pytest.raises(ValueError):
        kuda.freeze_bf16_linears_(seq)
    assert seq[0] is layer
