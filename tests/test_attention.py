import pytest
import torch

from kuda._arch import CAPABILITIES
from kuda.attention import DIMS, decode_attention, flash_attention

devices = [
    f"cuda:{i}"
    for i in range(torch.cuda.device_count())
    if torch.cuda.get_device_capability(i) in CAPABILITIES
]


def ref(q, k, v, causal, offset=0, scale=None):
    g = q.size(1) // k.size(1)
    score = (q @ k.repeat_interleave(g, 1).transpose(-1, -2)) * (
        q.size(-1) ** -0.5 if scale is None else scale
    )
    if causal:
        mask = torch.ones_like(score, dtype=torch.bool).triu(offset + 1)
        score = score.masked_fill(mask, -torch.inf)
    return score.softmax(-1) @ v.repeat_interleave(g, 1)


@pytest.mark.parametrize("dev", devices)
@pytest.mark.parametrize("d", DIMS)
@pytest.mark.parametrize(
    "m,n,h,g,causal,off",
    [
        (1, 1, 2, 1, False, 0),
        (19, 47, 4, 2, False, 0),
        (65, 65, 2, 2, True, 0),
        (48, 126, 4, 1, True, 78),
        (79, 31, 2, 1, True, 0),
    ],
)
def test_attn(dev, d, m, n, h, g, causal, off):
    torch.manual_seed(11 + m + d)
    cpu = [
        torch.randn(2, t, len_, d).half().double().requires_grad_()
        for t, len_ in [(h, m), (g, n), (g, n)]
    ]
    inputs = [x.detach().to(dev, torch.float16).requires_grad_() for x in cpu]
    expected = ref(*cpu, causal, off, scale=0.137)
    grad = torch.randn_like(expected).half()
    grads = torch.autograd.grad(expected, cpu, grad.double())
    out = flash_attention(*inputs, causal=causal, offset=off, scale=0.137)
    actual = torch.autograd.grad(out, inputs, grad.to(dev))
    for i, (a, t) in enumerate(zip((out, *actual), (expected, *grads))):
        torch.testing.assert_close(a.double().cpu(), t, atol=0.002 if i == 0 else 0.005, rtol=0.004)


@pytest.mark.parametrize("dev", devices)
@pytest.mark.parametrize("d", DIMS)
def test_decode(dev, d):
    torch.manual_seed(441)
    q = torch.randn(4, 6, d, device=dev, dtype=torch.float16)
    k, v = torch.randn(2, 4, 2, 131, d, device=dev, dtype=torch.float16)
    for ids in ([0, 1, 33, 130], [2, 20, 47, 100]):
        out = decode_attention(q, k, v, torch.tensor(ids, dtype=torch.int32, device=dev))
        for i, j in enumerate(ids):
            expected = ref(
                q[i : i + 1].unsqueeze(2).float(),
                k[i : i + 1, :, : j + 1].float(),
                v[i : i + 1, :, : j + 1].float(),
                False,
            )
            torch.testing.assert_close(out[i].float(), expected[0, :, 0], rtol=0.001, atol=0.0006)
    assert not decode_attention(
        q, k, v, torch.tensor([-1, 131, 200, -10], dtype=torch.int32, device=dev)
    ).any()


@pytest.mark.parametrize("dev", devices)
def test_noncontiguous_and_large(dev):
    torch.manual_seed(45)
    q, k, v = [
        torch.randn(2, 101, h, 64, device=dev, dtype=torch.float16).transpose(1, 2)
        for h in (8, 2, 2)
    ]
    q = q * 128
    k = k * 128
    y = flash_attention(q, k, v, causal=True)
    assert torch.isfinite(y).all()
    torch.testing.assert_close(
        y.float(), ref(q.double(), k.double(), v.double(), True).float(), atol=0.015, rtol=0.01
    )
    with pytest.raises(ValueError):
        flash_attention(q, k, v, offset=1)


@pytest.mark.parametrize("dev", devices)
@pytest.mark.parametrize("d", DIMS)
def test_partitioned_cache(dev, d):
    torch.manual_seed(2026)
    q = torch.randn(4, 6, d, device=dev, dtype=torch.float16)
    k, v = torch.randn(2, 4, 2, 1500, d, device=dev, dtype=q.dtype)
    for ids in ([0, 6, 8, 1499], [-1, 1500, 713, 1010]):
        pos = torch.tensor(ids, device=dev, dtype=torch.int32)
        x = decode_attention(q, k, v, pos, splits=1)
        for splits in [None, 2, 32]:
            y = decode_attention(q, k, v, pos, splits=splits)
            torch.testing.assert_close(x, y, rtol=0.001, atol=0.0006)
