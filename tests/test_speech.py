import pytest
import torch

from kuda._arch import CAPABILITIES
from kuda.speech import duration_inverse, wave_gate

devices = [
    f"cuda:{i}"
    for i in range(torch.cuda.device_count())
    if torch.cuda.get_device_capability(i) in CAPABILITIES
]


@pytest.mark.parametrize("device", devices)
def test_gate(device):
    torch.manual_seed(0)
    x = torch.randn(3, 479, 56, device=device).transpose(1, 2)
    a, b = x.chunk(2, 1)
    torch.testing.assert_close(wave_gate(x), a.tanh() * b.sigmoid(), atol=2e-7, rtol=1e-6)
    with pytest.raises(ValueError):
        wave_gate(x[:, :3])


def _forward(x, params, bound, filters):
    # Independent forward spline. Check inverse(forward(x)) against x
    # instead of reproducing the CUDA quadratic solver in the oracle.
    w, h, d = params.split([10, 10, 9], -1)

    def edges(logits):
        widths = 0.001 + 0.99 * (logits / filters**0.5).softmax(-1)
        return torch.nn.functional.pad(widths.cumsum(-1), (1, 0)) * (2 * bound) - bound

    xs, ys = edges(w), edges(h)
    d = torch.nn.functional.pad(0.001 + torch.nn.functional.softplus(d), (1, 1), value=1.0)
    i = (x.unsqueeze(-1) >= xs[..., 1:]).sum(-1, keepdim=True).clamp(max=9)

    def endpoints(t):
        return t.gather(-1, i).squeeze(-1), t.gather(-1, i + 1).squeeze(-1)

    x0, x1 = endpoints(xs)
    y0, y1 = endpoints(ys)
    a, b = endpoints(d)
    slope = (y1 - y0) / (x1 - x0)
    t = (x - x0) / (x1 - x0)
    u = t * (1 - t)
    y = y0 + (y1 - y0) * (slope * t.square() + a * u) / (slope + (a + b - 2 * slope) * u)
    return torch.where(x.abs() < bound, y, x)


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("frames", [1, 13, 133, 1007])
def test_duration(device, frames):
    torch.manual_seed(frames)
    x = torch.linspace(-6, 6, 6 * frames, dtype=torch.float64).reshape(2, 3, frames)
    p = torch.randn(2, 3, frames, 29, dtype=x.dtype)
    y = _forward(x, p, 5.0, 192)
    params = p.transpose(-1, -2).reshape(2, -1, frames).float().to(device)
    actual = duration_inverse(y.float().to(device), params, 192)
    torch.testing.assert_close(actual.double().cpu(), x, atol=2e-5, rtol=1e-5)
    with pytest.raises(ValueError):
        duration_inverse(y.float().to(device), params[:, :-1], 192)


@pytest.mark.parametrize("device", devices)
def test_graph_replay_uses_new_input(device):
    from kuda._replay import Replay

    graph = Replay(True)
    x = torch.randn(1, 8, 128, device=device)
    with torch.inference_mode():
        a = graph(wave_gate, x).clone()
        b = graph(wave_gate, x + 1).clone()
        assert graph.captures == 1
        torch.testing.assert_close(a, wave_gate(x))
        torch.testing.assert_close(b, wave_gate(x + 1))
        graph(wave_gate, x[:, :, :53])
        assert graph.captures == 2
