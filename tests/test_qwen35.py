"""Numerical controls for hybrid attention. No weights or network required."""

import math

import pytest
import torch
from torch.nn import functional as F

from kuda._arch import SUPPORTED
from kuda._driver import capability
from kuda.fusion import rotary_table
from kuda.qwen35 import Full, Layout, Recurrent

GPU = [f"cuda:{i}" for i in range(torch.cuda.device_count()) if capability(i) in SUPPORTED]


def test_geometry_rejects_incompatible_model():
    with pytest.raises(ValueError, match="dense qwen35"):
        Layout.read({"general.architecture": "qwen35moe"}.get)
    with pytest.raises(ValueError, match="key_length"):
        Layout.read({"general.architecture": "qwen35"}.get)


@pytest.mark.parametrize("device", GPU)
@pytest.mark.parametrize(
    "kind,n", [("Q4_K", 16384), ("Q4_K", 4096), ("Q5_K", 1024), ("Q6_K", 2048)]
)
def test_short_wmma(device, kind, n):
    import numpy as np

    from kuda.gguf import BLOCKS, repack
    from kuda.qwen35 import _project

    gguf = pytest.importorskip("gguf")
    rng = np.random.default_rng(98)
    k = 256 if n > 8192 else 1024
    raw = rng.integers(0, 256, (n * k // 256, BLOCKS[kind][2]), dtype=np.uint8)
    for off in [208] if kind == "Q6_K" else [0, 2]:
        raw[:, off : off + 2] = (
            rng.uniform(-0.0002, 0.0002, (len(raw), 1)).astype("<f2").view(np.uint8)
        )
    expected = gguf.quants.dequantize(raw, getattr(gguf.GGMLQuantizationType, kind))
    weights = repack(torch.from_numpy(raw).to(device), kind, n, k)
    x = torch.tensor(rng.normal(0, 0.1, (64, k)), device=device, dtype=torch.float16)
    ref = x.cpu().float() @ torch.from_numpy(expected.reshape(n, k)).half().float().T
    for m in (5, 17, 31, 32):
        y = _project(weights, x[:m], True)
        torch.testing.assert_close(y.float().cpu(), ref[:m], atol=0.001, rtol=0.002)
    from types import SimpleNamespace

    from kuda._routing_tiles import RouteTiles

    tiled = RouteTiles([SimpleNamespace(gate_up=weights)])
    regular = RouteTiles([])
    assert bool(tiled.gates) == (kind == "Q4_K")
    for m in (32, 48, 64, 33):
        for project in (tiled, regular):
            y = project(weights, x[:m], True)
            torch.testing.assert_close(y.float().cpu(), ref[:m], atol=0.001, rtol=0.002)
    with pytest.raises(ValueError, match="aligned"):
        tiled(weights, x.new_zeros((48, k + 1))[:, 1:], True)


def test_prefix_errors():
    from types import SimpleNamespace

    from kuda.qwen35 import Session
    from kuda.routing import Qwen35Router

    with pytest.raises(ValueError, match="No saved prefix"):
        Session.from_prefix(SimpleNamespace(_prefix=None), None)
    with pytest.raises(ValueError, match="reusable prefix"):
        Qwen35Router(None, None, reuse=False, graph_tokens=32)
    with pytest.raises(ValueError, match="suffix bucket"):
        Qwen35Router(None, None, graph_tokens=-1)
    with pytest.raises(ValueError, match="three graph"):
        Qwen35Router(None, None, tiled=True, graph_tokens=32)
    with pytest.raises(ValueError, match="reusable prefix"):
        Qwen35Router(None, None, tiled=True, reuse=False)
    with pytest.raises(ValueError, match="Token prefix mismatch"):
        Qwen35Router.scores(SimpleNamespace(prefix=[5, 6]), [5, 1])
    with pytest.raises(ValueError, match="plain-text"):
        Qwen35Router.encode(None, "<|im_end|>")


def random(shape, device, dtype=torch.float16):
    return (0.22 * torch.randn(shape, device=device)).to(dtype)


def chunks(total):
    return (
        [(0, total)] if total == 1 else [(0, total - 2), (total - 2, total - 1), (total - 1, total)]
    )


@pytest.mark.parametrize("device", GPU)
@pytest.mark.parametrize("ratio", [1, 2])
@pytest.mark.parametrize("tokens", [1, 3, 17])
def test_recurrent(device, ratio, tokens):
    torch.manual_seed(51)
    nk, nv, d = 2, 2 * ratio, 128
    c = (2 * nk + nv) * d
    cfg = Layout(1024, 1, 512, 4, 2, nk, nv)
    x = random((tokens, c), device)
    z = random((tokens, nv * d), device)
    ba = random((tokens, nv * 2), device)
    kernel = random((c, 4), device, torch.float32)
    dt = random((nv,), device, torch.float32)
    a = -torch.rand(nv, device=device)
    scale = torch.rand(d, device=device)
    # Independent non-reordered reference with GGUF's tiled value heads.
    conv = F.conv1d(F.pad(x.float().T[None], (3, 0)), kernel[:, None, :], groups=c)
    q, k, v = F.silu(conv[0].T).view(tokens, -1, d).split((nk, nk, nv), 1)

    def norm(t):
        return t * torch.rsqrt(t.square().sum(-1, keepdim=True) + 1e-6)

    q, k = [norm(u).repeat(1, ratio, 1) for u in (q, k)]
    state = torch.zeros(nv, d, d, device=device)
    outputs = []
    for t in range(tokens):
        b, alpha = ba[t].float().chunk(2)
        state = state * torch.exp(a * F.softplus(alpha + dt))[:, None, None]
        err = v[t] - torch.einsum("hij,hi->hj", state, k[t])
        state += torch.einsum("hi,hj->hij", k[t], b.sigmoid()[:, None] * err)
        outputs.append(torch.einsum("hi,hij->hj", q[t], state) / math.sqrt(d))
    y = torch.stack(outputs)
    y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + cfg.eps) * scale
    expected = (y.flatten(1) * F.silu(z.float())).half()
    orders = [[(0, tokens)], chunks(tokens)]
    if tokens > 2:
        orders.append([(0, 1), (1, tokens)])
    for order in orders:
        history = torch.full((3, c), float("nan"), device=device, dtype=x.dtype)
        memory = torch.full_like(state, float("nan"))
        values = []
        for i, j in order:
            layer = Recurrent(
                lambda _, a=x[i:j]: a,
                lambda _, b=z[i:j]: b,
                lambda _, c=ba[i:j]: c,
                kernel,
                dt,
                a,
                scale,
                lambda result: result,
            )
            values.append(
                layer(
                    x[i:j],
                    (history, memory),
                    None,
                    None if i == 0 else i,
                    cfg,
                    offset=i if j - i > 1 else 0,
                )
            )
        torch.testing.assert_close(torch.cat(values), expected, atol=0.0005, rtol=0.003)
        torch.testing.assert_close(memory, state.transpose(1, 2), atol=1e-6, rtol=2e-5)
        torch.testing.assert_close(history, F.pad(x, (0, 0, 3, 0))[-3:], atol=0, rtol=0)


@pytest.mark.parametrize("device", GPU)
@pytest.mark.parametrize("tokens", [1, 3, 13, 67])
@pytest.mark.parametrize("adaptive", [False, True])
def test_full_attention(device, tokens, adaptive):
    torch.manual_seed(53)
    h, nk, d = 4, 2, 256
    cfg = Layout(1024, 1, 512, h, nk, 2, 4)
    qgk = random((tokens, (2 * h + nk) * d), device)
    value = random((tokens, nk * d), device)
    qw = torch.rand(d, device=device)
    kw = torch.rand(d, device=device)
    table = rotary_table(tokens, 64, cfg.theta, device)
    qg, k = qgk.split((2 * h * d, nk * d), -1)
    q, g = qg.reshape(tokens, h, 2 * d).chunk(2, -1)

    def norm_and_rotate(x, weight):
        x = x.float()
        x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + cfg.eps) * weight
        a, b = x[..., :64].chunk(2, -1)
        phase = torch.arange(tokens, device=device)[:, None, None] * (
            cfg.theta ** (-torch.arange(32, device=device) / 32)
        )
        return (
            torch.cat(
                [a * phase.cos() - b * phase.sin(), b * phase.cos() + a * phase.sin(), x[..., 64:]],
                -1,
            )
            .half()
            .float()
        )

    q = norm_and_rotate(q, qw)
    k = norm_and_rotate(k.reshape(tokens, nk, d), kw)
    v = value.view(tokens, nk, d).float()
    scores = torch.einsum("thd,shd->hts", q, k.repeat_interleave(h // nk, dim=1)) / math.sqrt(d)
    scores = scores.masked_fill(
        torch.ones(tokens, tokens, device=device, dtype=torch.bool).triu(1), -torch.inf
    )
    ref = torch.einsum("hts,shd->thd", scores.softmax(-1), v.repeat_interleave(h // nk, dim=1))
    expected = (ref * g.float().sigmoid()).flatten(1).half()
    orders = [[(0, tokens)], chunks(tokens)]
    if adaptive and tokens > 2:
        orders.append([(0, 1), (1, tokens)])
    for order in orders:
        cache = tuple(
            torch.full((nk, tokens + 1, d), float("nan"), device=device, dtype=value.dtype)
            for _ in range(2)
        )
        outputs = []
        for i, j in order:
            layer = Full(
                lambda _, a=qgk[i:j]: a, lambda _, b=value[i:j]: b, qw, kw, lambda out: out
            )
            pos = torch.tensor([i], device=device, dtype=torch.int32) if i else None
            outputs.append(layer(qgk[i:j], cache, table, pos, cfg, adaptive, i if j - i > 1 else 0))
        torch.testing.assert_close(torch.cat(outputs), expected, atol=0.0005, rtol=0.002)
        for got, ref in zip(cache, (k, v)):
            torch.testing.assert_close(
                got[:, :tokens], ref.transpose(0, 1).half(), atol=0.001, rtol=0.002
            )
            assert got[:, tokens:].isnan().all()


@pytest.mark.parametrize("device", GPU)
@pytest.mark.parametrize("length", [1, 49, 257, 512, 513, 1073, 4096])
def test_split_cache(device, length):
    """Include empty partitions, non-multiple tails and the maximum capacity."""
    torch.manual_seed(773)
    nh, nk, d = 8, 2, 256
    cfg = Layout(1024, 1, 512, nh, nk, 2, 4)
    cap = 4096
    qgk = random((1, (2 * nh + nk) * d), device)
    v = random((1, nk * d), device)
    weight = torch.rand(d, device=device)
    pos = torch.tensor([length - 1], device=device, dtype=torch.int32)
    cache = tuple(random((nk, cap, d), device) for _ in range(2))
    for t in cache:
        t[:, length:] = float("nan")
    layer = Full(lambda _: qgk, lambda _: v, weight, weight, lambda result: result)
    cs = rotary_table(cap, 64, cfg.theta, device)
    reference = layer(qgk, cache, cs, pos, cfg)
    result = layer(qgk, cache, cs, pos, cfg, True)
    torch.testing.assert_close(result, reference, atol=0.0005, rtol=0.002)


def miniature(device):
    """Exercise both state types using a real, randomly packed two-layer decoder."""
    from kuda.quant import quantize
    from kuda.qwen35 import Layer, Qwen35

    torch.manual_seed(315)
    model = Qwen35.__new__(Qwen35)
    model.device = torch.device(device)
    cfg = model.cfg = Layout(256, 2, 512, 2, 1, 2, 2)
    d = cfg.width
    model.vocab = 256

    def w(n, k=d):
        return quantize(torch.randn(n, k, device=device) * 0.017, 4)

    def one(n):
        return torch.ones(n, device=device)

    model.embedding, model.output, model.norm = w(256), w(256), one(d)
    linear = Recurrent(
        w(cfg.channels),
        w(d),
        w(4),
        random((cfg.channels, 4), device, torch.float32),
        one(2) * 0.1,
        -one(2),
        one(128),
        w(d),
    )
    full = Full(w(5 * 256), w(d), one(d), one(d), w(d, 512))
    model.layers = [Layer(one(d), att, one(d), w(1024), w(d, 512)) for att in (linear, full)]
    return model


@pytest.mark.parametrize("device", GPU)
@pytest.mark.parametrize("capture", [False, True])
def test_restore_and_extend(device, capture):
    model = miniature(device)
    prompt = torch.arange(13, device=device, dtype=torch.int32)
    cached = model.session(64, graph=capture, adaptive=True)
    fresh = model.session(64, graph=False, adaptive=True)
    with pytest.raises(ValueError):
        cached.save_prefix()
    with pytest.raises(ValueError):
        cached.prefill(None)
    cached.prefill(prompt)
    cached.save_prefix()
    for n in [1, 18, 2, 40, 18, 1]:
        ids = torch.arange(19, 19 + n, device=device, dtype=torch.int64)
        ref = fresh.prefill(torch.cat([prompt, ids]))
        got = cached.from_prefix(ids)
        torch.testing.assert_close(got, ref, atol=0.003, rtol=0.005)
        for k in [16, 199]:
            torch.testing.assert_close(cached.step(k), fresh.step(k), atol=0.003, rtol=0.005)
        assert cached.length == len(prompt) + n + 2
    for malformed in [prompt[:0], prompt[None], prompt.cpu(), prompt.float(), prompt.repeat(5)]:
        with pytest.raises(ValueError, match="CUDA suffix"):
            cached.from_prefix(malformed)
    cached.prefill(prompt)
    with pytest.raises(ValueError, match="No saved prefix"):
        cached.from_prefix(prompt)
    for bad in (True, -1, 256):
        with pytest.raises(ValueError, match="one token"):
            cached.step(bad)


@pytest.mark.parametrize("device", GPU)
@pytest.mark.parametrize("tiled", [False, True])
def test_suffix_graph_and_fallback(device, tiled):
    from types import SimpleNamespace

    from kuda.routing import Qwen35Router

    class Tokens:
        @staticmethod
        def encode(text, add_special_tokens=False):
            return SimpleNamespace(ids=list(range(16)))

        @staticmethod
        def token_to_id(name):
            return {"billing": 12, "technical": 87, "sales": 209}.get(name)

    model = miniature(device)
    if tiled:
        from kuda.gguf import BLOCKS, repack

        with pytest.raises(ValueError, match="Q4_K"):
            Qwen35Router(model, Tokens(), capacity=96, tiled=True)
        raw = torch.randint(0, 256, (1024, BLOCKS["Q4_K"][2]), device=device, dtype=torch.uint8)
        raw[:, :4] = torch.tensor([0, 2, 0, 1], dtype=torch.uint8, device=device)
        model.layers[0].gate_up = repack(raw, "Q4_K", 1024, 256)
    router = Qwen35Router(
        model, Tokens(), capacity=96, graph_tokens=0 if tiled else 32, tiled=tiled
    )
    ref = Qwen35Router(model, Tokens(), capacity=96, reuse=False)
    assert router.buckets == ((32, 48, 64) if tiled else (32,))
    # The fallback updates state and replaces cache entries. A later graph
    # replay must restore the prefix, even after a maximum-length suffix.
    for length in [1, 13, 32, 33, 48, 49, 64, 65, 80, 3, 47, 62, 27, 1]:
        ids = router.prefix + [int(v) for v in range(80, 80 + length)]
        expected = ref.scores(ids)
        torch.testing.assert_close(router.scores(ids), expected, atol=0.003, rtol=0.005)
    for length in [0, 81]:
        with pytest.raises(ValueError):
            router.scores(router.prefix + [11] * length)
    with pytest.raises(ValueError):
        Qwen35Router(model, Tokens(), capacity=32, graph_tokens=32)
