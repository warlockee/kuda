"""Independent references for KUDA FA3 features on each available GPU."""

import pytest
import torch

from kuda import flash_attn_3 as fa
from kuda._arch import CAPABILITIES

F16, BF16, FP8 = torch.float16, torch.bfloat16, torch.float8_e4m3fn
DEVICES = [
    f"cuda:{i}"
    for i in range(torch.cuda.device_count())
    if torch.cuda.get_device_capability(i) in CAPABILITIES
]


@pytest.fixture(params=DEVICES)
def device(request):
    return request.param


def _data(shape, dtype, device, *, grad=False):
    return torch.randn(*shape).to(dtype).to(device).requires_grad_(grad)


def _ints(device, values):
    return torch.tensor(values, dtype=torch.int32, device=device)


def _reference(
    q,
    k,
    v,
    qv=None,
    *,
    scale=None,
    causal=False,
    window=(-1, -1),
    chunk=0,
    cap=0.0,
    scales=(None,) * 3,
):
    _b, m, h, d = q.shape
    n, g = k.shape[1:3]
    replicas = h // g

    def wide(t, f):
        # Keep the reference independent of GPU precision and FP8 instructions.
        x = t.detach().cpu().double()
        if f is not None:
            x = x * f.cpu().double().repeat_interleave(x.size(2) // g, dim=1)[:, None, :, None]
        return x.requires_grad_(t.requires_grad)

    values = [wide(t, s) for t, s in zip((q, k, v), scales, strict=True)]
    x, key, value = values
    key, value = [t.repeat_interleave(replicas, dim=2) for t in (key, value)]
    scores = torch.einsum("bmhd,bnhd->bhmn", x, key)
    if qv is not None:
        values.append(wide(qv, None))
        scores += torch.einsum("bmhd,bnhd->bhmn", values[-1], value)
        d += v.size(-1)
    scores = scores * (d**-0.5 if scale is None else scale)
    if cap:
        scores = cap * torch.tanh(scores / cap)
    i = torch.arange(m)[:, None] + n - m
    j = torch.arange(n)[None, :]
    mask = torch.ones(m, n, dtype=torch.bool)
    if causal:
        mask &= j <= i
    if window[0] >= 0:
        mask &= j >= i - window[0]
    if window[1] >= 0:
        mask &= j <= i + window[1]
    if chunk:
        mask &= j // chunk == i // chunk
    z = scores.masked_fill(~mask, -torch.inf)
    empty = ~mask.any(-1, keepdim=True)
    weights = z.masked_fill(empty, 0).softmax(-1).masked_fill(empty, 0)
    out = torch.einsum("bhmn,bnhd->bmhd", weights, value)
    return out, z.logsumexp(-1), values


def _close(x, ref):
    # Values are rounded once on store. Use relative tolerance for large scales.
    tol = {BF16: 0.009, F16: 0.0015, torch.float32: 0.00002}[x.dtype]
    torch.testing.assert_close(x.cpu().double(), ref.double(), atol=tol, rtol=tol)


@pytest.mark.parametrize("dtype", [F16, BF16, torch.float32])
@pytest.mark.parametrize("splits", [1, 3, 17, 97, 256])
def test_combine(device, dtype, splits):
    torch.manual_seed(50 + splits)
    p = torch.randn(splits, 2, 5, 7, 37).transpose(2, 3)
    l = (torch.randn(splits, 2, 10, 7) * 90).transpose(2, 3)[:, :, :, :5]
    l[:, :, 1:3] = -torch.inf
    l[splits // 2 :, :, :, 1] = -torch.inf
    p[l.isneginf()] = torch.nan
    a, b = p.to(device), l.to(device)
    dst = torch.full((2, 5, 7, 37), torch.nan, device=device, dtype=dtype).transpose(1, 2)
    out, stats = fa.flash_attn_combine(a, b, out=dst, out_dtype=dtype)
    assert out.data_ptr() == dst.data_ptr()
    assert stats.stride(-2) == 1 and stats.dtype == torch.float32
    reference_lse = l.double().logsumexp(0)
    weights = (l.double() - reference_lse).exp().nan_to_num()
    _close(out, (weights.unsqueeze(-1) * p.nan_to_num()).sum(0))
    _close(stats, reference_lse)
    assert not out[:, 1:3].count_nonzero()


def test_combine_validation(device):
    p = torch.randn(2, 1, 3, 4, 16, device=device)
    l = torch.randn(2, 1, 3, 4, device=device)
    for a, b, opt in (
        (p, l, {"out": p[0]}),
        (p, l.half(), {}),
        (p, l[:, :, :2], {}),
        (p[:0], l[:0], {}),
        (p, l, {"out_dtype": torch.int32}),
        (p, l, {"out": p[0].half()}),
    ):
        with pytest.raises(ValueError):
            fa.flash_attn_combine(a, b, **opt)
    with pytest.raises(RuntimeError, match="inference"):
        fa.flash_attn_combine(p.requires_grad_(), l)


@pytest.mark.parametrize("dtype", [F16, BF16])
@pytest.mark.parametrize(
    "d,dv,qv,splits",
    [
        (64, 512, True, 3),
        (64, 256, True, 1),
        (192, 128, False, 5),
        (32, 32, False, 17),
        (24, 56, True, 7),
        (256, 512, False, 1),
    ],
)
@pytest.mark.parametrize("pack", [True, False])
def test_dense_and_gradients(device, dtype, d, dv, qv, splits, pack):
    torch.manual_seed(132 + d + dv)
    shapes = [(2, 11, 4, d), (2, 9, 2, d), (2, 9, 2, dv)]
    if qv:
        shapes.append((2, 11, 4, dv))
    inputs = [_data(s, dtype, device, grad=True) for s in shapes]
    ref, stats, source = _reference(*inputs, causal=True, window=(4, 1), chunk=5, cap=1.3)
    opts = {
        "qv": inputs[3] if qv else None,
        "causal": True,
        "window_size": (4, 1),
        "attention_chunk": 5,
        "softcap": 1.3,
        "num_splits": splits,
        "pack_gqa": pack,
        "deterministic": True,
        "sm_margin": 1,
        "return_attn_probs": True,
    }
    y, lse = fa.flash_attn_func(*inputs[:3], **opts)
    assert y.dtype == dtype and lse.dtype == torch.float32 and not lse.requires_grad
    _close(y, ref)
    _close(lse, stats)
    dy = torch.randn_like(y)
    expected = torch.autograd.grad(ref, source, dy.cpu().double())
    grads = torch.autograd.grad(y, inputs, dy)
    repeated = torch.autograd.grad(fa.flash_attn_func(*inputs[:3], **opts)[0], inputs, dy)
    for actual, target, again in zip(grads, expected, repeated, strict=True):
        assert torch.equal(actual, again)
        tol = 0.025 if dtype == BF16 else 0.0035
        torch.testing.assert_close(actual.cpu().double(), target, atol=tol, rtol=tol)


@pytest.mark.parametrize("splits", [0, 1, 3])
@pytest.mark.parametrize("d,dv", [(64, 64), (96, 96), (128, 128), (192, 128), (40, 80)])
def test_fp8_descale(device, d, dv, splits):
    torch.manual_seed(581)
    q, k, v = [_data(s, FP8, device) for s in [(2, 17, 6, d), (2, 39, 2, d), (2, 39, 2, dv)]]
    scales = [torch.rand(2, 4, device=device)[:, ::2] * 2.1 for _ in range(3)]
    opts = {
        "q_descale": scales[0],
        "k_descale": scales[1],
        "v_descale": scales[2],
        "softcap": 2.4,
        "causal": True,
        "return_attn_probs": True,
        "num_splits": splits,
    }
    out, lse = fa.flash_attn_func(q, k, v, **opts)
    assert out.dtype == BF16
    y, stats, _ = _reference(q, k, v, causal=True, cap=2.4, scales=scales)
    _close(out, y)
    _close(lse, stats)


def test_e4m3_range_and_extreme_descales(device):
    # All 254 finite bit patterns. Do not round their dequantization to FP16.
    raw = torch.arange(256, dtype=torch.uint8)
    raw[127] = raw[255] = 0
    v = raw.view(FP8).reshape(1, 1, 1, 256).to(device)
    q = k = torch.ones(1, 1, 1, 64, dtype=F16).to(FP8).to(device)
    large = torch.tensor([[2.0**18]], device=device)
    small = 1.0 / large
    out, lse = fa.flash_attn_func(
        q, k, v, q_descale=large, k_descale=small, v_descale=large, return_attn_probs=True
    )
    assert torch.equal(out.cpu(), (v.cpu().float() * 2.0**18).to(BF16))
    assert lse.item() == 8.0


@pytest.mark.parametrize("dtype", [F16, FP8])
def test_packed_and_used_lengths(device, dtype):
    torch.manual_seed(182)
    key = _data((2, 15, 8, 64), dtype, device)
    q, k, v = key.split([4, 2, 2], dim=2)
    scales = [torch.rand(2, 2, device=device) for _ in range(3)] if dtype == FP8 else [None] * 3
    desc = {"q_descale": scales[0], "k_descale": scales[1], "v_descale": scales[2]}
    out, lse = fa.flash_attn_qkvpacked_func(key, num_heads_q=4, return_attn_probs=True, **desc)
    y, stats, _ = _reference(q, k, v, scales=scales)
    _close(out, y)
    _close(lse, stats)
    cu = _ints(device, [0, 15, 30])
    a, b = _ints(device, [8, 13]), _ints(device, [12, 0])
    qv = _data((30, 4, 64), dtype, device) if dtype == F16 else None
    out, lse = fa.flash_attn_varlen_func(
        q.flatten(0, 1),
        k.flatten(0, 1),
        v.flatten(0, 1),
        cu,
        cu,
        13,
        12,
        a,
        b,
        qv=qv,
        num_splits=4,
        return_attn_probs=True,
        **desc,
    )
    y, stats, _ = _reference(
        q[:1, :8],
        k[:1, :12],
        v[:1, :12],
        None if qv is None else qv[None, :8],
        scales=[x[:1] if x is not None else None for x in scales],
    )
    _close(out[:8], y[0])
    _close(lse[:, :8], stats[0])
    assert not out[8:].count_nonzero() and lse[:, 8:].isneginf().all()


@pytest.mark.parametrize("dtype,dv", [(F16, 256), (BF16, 512), (FP8, 64)])
@pytest.mark.parametrize("paged", [True, False])
@pytest.mark.parametrize("packed", [True, False])
def test_checked_plan_and_append(device, dtype, dv, paged, packed):
    torch.manual_seed(11468)
    qlens = [11, 4] if packed else [11, 11]
    additions = [2, 3] if packed else [2, 2]
    pad = [3, 5]
    old = [23, 31]
    b, h, g, d = 2, 4, 2, 64
    qshape = (sum(qlens), h) if packed else (b, 11, h)
    kshape = (sum(additions), g) if packed else (b, 2, g)
    q = _data((*qshape, d), dtype, device)
    qv = None if dtype == FP8 else _data((*qshape, dv), dtype, device)
    page = 16 if paged else 48
    table = _ints(device, [[5, 3, 0], [2, 4, 1]]) if paged else None
    kc = _data((96 // page, page, g, d), dtype, device)
    vc = _data((96 // page, page, g, dv), dtype, device)
    key = _data((*kshape, d), dtype, device)
    value = _data((*kshape, dv), dtype, device)
    lengths = _ints(device, old)
    leftpad = _ints(device, pad)
    cuq = _ints(device, [0, 11, 15]) if packed else None
    cuk = _ints(device, [0, 2, 5]) if packed else None
    scales = [torch.rand(b, g, device=device) for _ in range(3)] if dtype == FP8 else [None] * 3
    opts = {
        "cache_seqlens": lengths,
        "cu_seqlens_q": cuq,
        "cu_seqlens_k_new": cuk,
        "cache_leftpad": leftpad,
        "num_splits": 5,
        "causal": True,
        "window_size": (7, 1),
        "attention_chunk": 12,
        "pack_gqa": True,
        "sm_margin": 2,
    }
    plan = fa.get_scheduler_metadata(
        b,
        11,
        48,
        h,
        g,
        d,
        qkv_dtype=dtype,
        headdim_v=dv,
        max_seqlen_k_new=max(additions),
        has_softcap=True,
        page_size=page if paged else None,
        **opts,
    )
    assert plan.device == q.device and plan.dtype == torch.int32
    args = dict(
        **opts,
        page_table=table,
        qv=qv,
        scheduler_metadata=plan,
        softcap=1.75,
        q_descale=scales[0],
        k_descale=scales[1],
        v_descale=scales[2],
        return_softmax_lse=True,
        max_seqlen_q=11,
    )
    orig = [x.view(torch.uint8).clone() for x in (kc, vc)]
    invalid = [
        {"scheduler_metadata": plan[:1]},
        {"cache_seqlens": lengths + 1},
        {"cache_leftpad": leftpad - 1},
        {"num_splits": 2},
        {"softcap": 0.0},
        {"causal": False},
        {"qv": q[..., 1:]},
        {"sm_margin": 0},
    ]
    if dtype == FP8:
        invalid.append({"q_descale": scales[0][:1]})
    changed_limit = plan.clone()
    changed_limit[-1] -= 1
    invalid.append({"scheduler_metadata": changed_limit})
    for bad in invalid:
        with pytest.raises((ValueError, NotImplementedError)):
            fa.flash_attn_with_kvcache(q, kc, vc, key, value, **(args | bad))
        for x, t in zip((kc, vc), orig, strict=True):
            assert torch.equal(x.view(torch.uint8), t)
    for _ in range(2):
        out, stats, p, s = fa.flash_attn_with_kvcache(q, kc, vc, key, value, **args)
        assert p.shape == ((5, h, len(q), dv) if packed else (5, b, h, 11, dv))
        assert s.shape == p.shape[:-1] and p.dtype == s.dtype == torch.float32
        if packed:
            p, s = p[:, None], s[:, None]
        merged, z = fa.flash_attn_combine(p.transpose(2, 3), s.transpose(2, 3), out_dtype=out.dtype)
        assert torch.equal(merged.view_as(out), out)
        assert torch.equal(z.transpose(1, 2).reshape_as(stats), stats)
    for i, (m, n) in enumerate(zip(qlens, additions, strict=True)):

        def sample(t, i=i, m=m):
            begin = sum(qlens[:i])
            return t[None, begin : begin + m] if packed else t[i : i + 1]

        inputs = []
        for t, src in ((kc, key), (vc, value)):
            pages = table[i].tolist() if paged else [i]
            logical = t.cpu().float()[pages].flatten(0, 1)
            begin = sum(additions[:i])
            appended = src[begin : begin + n] if packed else src[i]
            assert torch.equal(logical[old[i] : old[i] + n], appended.cpu().float())
            inputs.append(logical[None, pad[i] : old[i] + n])
        y, lse, _ = _reference(
            sample(q),
            *inputs,
            None if qv is None else sample(qv),
            causal=True,
            window=(7, 1),
            chunk=12,
            cap=1.75,
            scales=[t[i : i + 1] if t is not None else None for t in scales],
        )
        _close(sample(out), y)
        _close(stats[:, sum(qlens[:i]) : sum(qlens[:i]) + m] if packed else stats[i], lse[0])


@pytest.mark.parametrize("dtype", [F16, BF16, FP8])
@pytest.mark.parametrize("d", [64, 128])
@pytest.mark.parametrize("group", [1, 2, 4])
def test_grouped_cache_pages(device, dtype, d, group, monkeypatch):
    from kuda import _fa3 as core

    torch.manual_seed(8877)
    b, m, h, g = 2, 3, 8, 8 // group
    # Non-power-of-two pages, swapped mappings and K/V interleaved by token.
    table = _ints(device, [[3, 0, 4], [2, 5, 1]])
    pool = _data((6, 19, 2, g, d), dtype, device)
    kc, vc = pool.unbind(2)
    lengths, pad = _ints(device, [36, 6]), _ints(device, [2, 6])
    q = _data((b, m, h, d), dtype, device)
    key, value = [_data((b, 2, g, d), dtype, device) for _ in range(2)]
    scales = (
        [torch.rand(b, g, device=device) * 1.3 for _ in range(3)] if dtype == FP8 else [None] * 3
    )
    options = {
        "cache_seqlens": lengths,
        "cache_leftpad": pad,
        "causal": True,
        "window_size": (15, 0),
        "attention_chunk": 13,
        "num_splits": 8,
        "pack_gqa": True,
    }
    plan = fa.get_scheduler_metadata(
        b,
        m,
        57,
        h,
        g,
        d,
        qkv_dtype=dtype,
        page_size=19,
        max_seqlen_k_new=2,
        has_softcap=True,
        **options,
    )
    seen = []
    launch = core.launch_fa3_cache

    def record(name, *args):
        seen.append(name)
        return launch(name, *args)

    monkeypatch.setattr(core, "launch_fa3_cache", record)
    expected_pool = pool.view(torch.uint8).clone()
    for i, old in enumerate(lengths.tolist()):
        for j in range(2):
            page, pos = divmod(old + j, 19)
            for t, src in enumerate((key, value)):
                expected_pool[table[i, page], pos, t].copy_(src[i, j].view(torch.uint8))
    out, lse, p, s = fa.flash_attn_with_kvcache(
        q,
        kc,
        vc,
        key,
        value,
        page_table=table,
        scheduler_metadata=plan,
        return_softmax_lse=True,
        softcap=1.7,
        q_descale=scales[0],
        k_descale=scales[1],
        v_descale=scales[2],
        **options,
    )
    assert seen[0] == f"fa3_cache_{core._TAG[dtype]}_{d}_{group}"
    assert torch.equal(pool.view(torch.uint8), expected_pool)
    merged, z = fa.flash_attn_combine(p.transpose(2, 3), s.transpose(2, 3), out_dtype=out.dtype)
    assert torch.equal(merged, out) and torch.equal(z.transpose(1, 2), lse)
    for i, (start, old) in enumerate(zip(pad.tolist(), lengths.tolist(), strict=True)):
        dense = expected_pool[table[i].long()].view(dtype).view(1, 57, 2, g, d)
        k, v = dense[:, start : old + 2].unbind(2)
        y, stats, _ = _reference(
            q[i : i + 1],
            k,
            v,
            causal=True,
            window=(15, 0),
            chunk=13,
            cap=1.7,
            scales=[x[i : i + 1] if x is not None else None for x in scales],
        )
        _close(out[i], y[0])
        _close(lse[i], stats[0])
    assert out[1, 0].count_nonzero() == 0 and lse[1, :, 0].isneginf().all()


@pytest.mark.parametrize("d", [64, 128])
def test_cache_e4m3_offsets(device, d, monkeypatch):
    from kuda import _fa3 as core

    # Offset valid but misaligned to a packed lane load. No vectorized copy
    # of the whole KV cache should be needed.
    torch.manual_seed(8849)
    q = _data((1, 1, 8, d), FP8, device)
    keys = _data((1, 85, 2, d + 1), FP8, device)[:, :, :, 1:]
    values = _data((1, 85, 2, d), FP8, device)
    assert keys.data_ptr() % (d // 32)
    seen = []
    launch = core.launch

    def record(module, name, *args):
        seen.append(name)
        return launch(module, name, *args)

    monkeypatch.setattr(core, "launch", record)
    y, lse, _, _ = fa.flash_attn_with_kvcache(
        q, keys, values, cache_seqlens=83, return_softmax_lse=True
    )
    ref, z, _ = _reference(q, keys[:, :83], values[:, :83])
    assert seen[0] == "fa3_rows_e4m3"
    _close(y, ref)
    _close(lse, z)


def test_plan_uses_active_lengths(device):
    # The short batch fits one partition despite the large allocation.
    q = torch.ones(2, 1, 4, 64, device=device, dtype=F16)
    k, v = torch.randn(2, 2, 1536, 2, 64, device=device, dtype=F16)
    for lengths, multiple in [([15, 19], False), ([512, 1216], True)]:
        live = _ints(device, lengths)
        plan = fa.get_scheduler_metadata(2, 1, 1536, 4, 2, 64, live, qkv_dtype=F16)
        out, stats, p, s = fa.flash_attn_with_kvcache(
            q, k, v, cache_seqlens=live, return_softmax_lse=True, scheduler_metadata=plan
        )
        assert (p is not None) == multiple and (s is not None) == multiple
        for index, value in [(-3, 2), (-2, 0), (-1, 1), (-4, 9)]:
            changed = plan.clone()
            changed[index] = value
            with pytest.raises(ValueError, match="Stale"):
                fa.flash_attn_with_kvcache(q, k, v, cache_seqlens=live, scheduler_metadata=changed)
        for i, n in enumerate(lengths):
            y, z, _ = _reference(q[i : i + 1], k[i : i + 1, :n], v[i : i + 1, :n])
            _close(out[i], y[0])
            _close(stats[i], z[0])


def test_invalid_arguments(device):
    q, k, v = torch.zeros(3, 1, 5, 2, 64, dtype=F16, device=device)
    for bad in (
        {"num_splits": True},
        {"pack_gqa": 1},
        {"sm_margin": 99999},
        {"deterministic": 1},
        {"num_splits": 257},
        {"qv": q[:, :4]},
        {"qv": q.float()},
        {"softmax_scale": torch.inf},
    ):
        with pytest.raises(ValueError):
            fa.flash_attn_func(q, k, v, **bad)
    for bad in (
        {"headdim_v": 520},
        {"qkv_dtype": torch.float32},
        {"page_size": 3},
        {"max_seqlen_k_new": 10},
        {"num_splits": -1},
        {"cache_leftpad": _ints(device, [5])},
    ):
        with pytest.raises(ValueError):
            fa.get_scheduler_metadata(1, 5, 8, 2, 2, 64, _ints(device, [4]), **bad)
    for bad in (
        {"k_descale": torch.ones(1, 4, device=device)},
        {"v_descale": torch.ones(1, 2, dtype=F16, device=device)},
    ):
        with pytest.raises(ValueError):
            fa.flash_attn_func(q.to(FP8), k.to(FP8), v.to(FP8), **bad)


@pytest.mark.parametrize("dtype", [F16, BF16, FP8])
def test_graph_replay(device, dtype):
    torch.manual_seed(1572)
    q = _data((2, 7, 4, 64), dtype, device)
    k = _data((2, 18, 2, 64), dtype, device)
    v = _data((2, 18, 2, 64), dtype, device)
    qv = _data(q.shape, dtype, device) if dtype != FP8 else None
    scales = torch.rand(2, 2, device=device) if dtype == FP8 else None

    def run():
        return fa.flash_attn_func(
            q, k, v, qv=qv, v_descale=scales, num_splits=5, pack_gqa=False, return_attn_probs=True
        )

    with torch.cuda.device(device):
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            run()
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        # The process-wide default capture stream may belong to a different GPU.
        with torch.cuda.graph(graph, stream=side):
            out, lse = run()
        for _ in range(2):
            v.copy_(_data(v.shape, dtype, device))
            if scales is not None:
                scales.uniform_()
            graph.replay()
            y, stats = run()
            assert torch.equal(out, y) and torch.equal(lse, stats)


@pytest.mark.parametrize(
    "d,dv,dtype,qv",
    [
        (64, 256, F16, True),
        (64, 512, F16, True),
        (64, 512, F16, False),
        (32, 32, FP8, False),
        (64, 64, F16, False),
        (80, 80, F16, False),
        (96, 96, FP8, False),
        (128, 128, F16, False),
        (128, 128, FP8, False),
    ],
)
@pytest.mark.parametrize(
    "splits,pack,local", [(1, None, False), (3, True, True), (5, False, False)]
)
def test_tile_edges(device, d, dv, dtype, qv, splits, pack, local):
    # Deliberately misalign the storage while keeping BSHD strides contiguous.
    torch.manual_seed(dv + splits)

    def tensor(shape):
        count = 1
        for size in shape:
            count *= size
        return _data((count + 1,), dtype, device)[1:].view(shape)

    q = tensor((2, 77, 4, d))
    k = tensor((2, 35, 2, d))
    v = tensor((2, 35, 2, dv))
    extra = tensor((2, 77, 4, dv)) if qv else None
    window = (7, 3) if local else (-1, -1)
    chunk = 17 if local else 0
    cap = 1.8 if local else 0.0
    out, stats = fa.flash_attn_func(
        q,
        k,
        v,
        qv=extra,
        causal=True,
        num_splits=splits,
        pack_gqa=pack,
        window_size=window,
        attention_chunk=chunk,
        softcap=cap,
        return_attn_probs=True,
    )
    ref, lse, _ = _reference(q, k, v, extra, causal=True, window=window, chunk=chunk, cap=cap)
    _close(out, ref)
    _close(stats, lse)
    assert not out[:, :42].count_nonzero() and stats[:, :, :42].isneginf().all()


@pytest.mark.parametrize("dv", [256, 512])
@pytest.mark.parametrize("splits", [1, 3])
def test_qv_tensor_core_backward(device, dv, splits):
    torch.manual_seed(dv + splits + 884)
    q, k, v, extra = [
        _data(shape, F16, device, grad=True)
        for shape in ((1, 19, 4, 64), (1, 59, 2, 64), (1, 59, 2, dv), (1, 19, 4, dv))
    ]
    y = fa.flash_attn_func(q, k, v, qv=extra, num_splits=splits, softcap=2.5, deterministic=True)
    ref, _, inputs = _reference(q, k, v, extra, cap=2.5)
    dy = torch.randn_like(y)
    expected = torch.autograd.grad(ref, inputs, dy.cpu().double())
    grads = torch.autograd.grad(y, (q, k, v, extra), dy)
    _close(y, ref)
    for actual, target in zip(grads, expected, strict=True):
        torch.testing.assert_close(actual.cpu().double(), target, atol=0.003, rtol=0.003)


@pytest.mark.parametrize("d", [32, 64, 80, 96, 128])
def test_e4m3_tile_encoding(device, d):
    # Include signed zero, both signs of each subnormal and the largest exponent.
    bits = torch.arange(256, dtype=torch.uint8)
    bits[127] = bits[255] = 0
    v = bits.repeat(d).view(1, 256, 1, d).view(FP8).to(device)
    q = torch.zeros_like(v)
    for splits in (1, 3):
        y = fa.flash_attn_func(q, q, v, window_size=(0, 0), num_splits=splits)
        assert torch.equal(y.cpu(), v.cpu().to(BF16))


@pytest.mark.parametrize("m,n", [(0, 0), (0, 7), (3, 0)])
def test_zero_tokens(device, m, n):
    q, k, v = [
        _data(shape, F16, device, grad=True)
        for shape in ((2, m, 4, 64), (2, n, 2, 64), (2, n, 2, 256))
    ]
    y, lse = fa.flash_attn_func(q, k, v, causal=True, num_splits=2, return_attn_probs=True)
    assert y.shape == (2, m, 4, 256) and lse.shape == (2, 4, m)
    assert y.count_nonzero() == 0 and lse.isneginf().all()
    for grad in torch.autograd.grad(y.sum(), (q, k, v)):
        assert grad.count_nonzero() == 0


def test_auto_routing(device, monkeypatch):
    from kuda import flash_attn_auto as auto

    q, k, v = torch.randn(3, 1, 65, 2, 64, dtype=F16, device=device)
    calls = []

    class Upstream:
        @staticmethod
        def flash_attn_func(*args, **kwargs):
            calls.append((args, kwargs))
            return q

    flags = {"FLASHATTENTION_DISABLE_HDIM64": False, "FLASHATTENTION_DISABLE_FP16": False}

    def unexpected():
        raise AssertionError("Unexpected upstream discovery")

    monkeypatch.setattr(auto, "_installed", unexpected)
    for sm in (70, 75):
        monkeypatch.setattr(auto, "capability", lambda device, sm=sm: sm)
        assert auto.backend_for(q, k, v) == "kuda"
        assert torch.equal(auto.flash_attn_func(q, k, v), fa.flash_attn_func(q, k, v))
    for sm in (80, 86, 87, 89):
        monkeypatch.setattr(auto, "capability", lambda device, sm=sm: sm)
        monkeypatch.setattr(auto, "_installed", lambda: (Upstream, flags))
        assert auto.backend_for(q, k, v, causal=True) == "upstream"
        assert auto.flash_attn_func(q, k, v, causal=True) is q
        assert auto.backend_for(q, k, v, qv=q) == "kuda"
        assert auto.backend_for(q, k, v, softcap=2.0) == "kuda"
        assert auto.backend_for(q, k, v, num_splits=0) == "kuda"
        assert auto.backend_for(q, k, v, pack_gqa=True) == "kuda"
        assert auto.backend_for(q, k, v, window_size=(0, 1)) == "kuda"
        assert auto.backend_for(q[:, :8], k, v) == "kuda"
        assert auto.backend_for(q, k.requires_grad_(True), v) == "kuda"
        k.requires_grad_(False)
        flags["FLASHATTENTION_DISABLE_HDIM64"] = True
        assert auto.backend_for(q, k, v) == "kuda"
        flags["FLASHATTENTION_DISABLE_HDIM64"] = False
        monkeypatch.setattr(auto, "_installed", lambda: None)
        assert auto.backend_for(q, k, v) == "kuda"
    assert len(calls) == 4
    for name in fa.__all__:
        if name != "flash_attn_func":
            assert getattr(auto, name) is getattr(fa, name)


def test_auto_never_retries_a_cuda_error(device, monkeypatch):
    from kuda import flash_attn_auto as auto

    class Broken:
        @staticmethod
        def flash_attn_func(*args, **kwargs):
            raise RuntimeError("upstream execution failed")

    q, k, v = torch.zeros(3, 1, 128, 4, 64, dtype=F16, device=device)
    monkeypatch.setattr(auto, "capability", lambda _: 89)
    flags = {"FLASHATTENTION_DISABLE_HDIM64": False, "FLASHATTENTION_DISABLE_FP16": False}
    monkeypatch.setattr(auto, "_installed", lambda: (Broken, flags))
    with pytest.raises(RuntimeError, match="upstream execution failed"):
        auto.flash_attn_func(q, k, v)


@pytest.mark.parametrize("dtype", [F16, BF16, FP8])
@pytest.mark.parametrize("d", [64, 128])
@pytest.mark.parametrize("fixed", [True, False])
def test_dense_cache_implicit_mapping(device, dtype, d, fixed):
    torch.manual_seed(1728)
    b, m, h, g = 3, 4, 8, 2
    q = _data((b, m, h, d), dtype, device)
    pool = _data((b + 1, g, 105, 2, d), dtype, device)
    k, v = [t.transpose(1, 2) for t in pool.unbind(3)]
    scales = [torch.rand(b, g, device=device) for _ in range(3)] if dtype == FP8 else [None] * 3
    for n in (0, 2, 103):
        active = [n] * b if fixed else [0, n, 105]
        lengths = n if fixed else _ints(device, active)
        opts = {
            "cache_seqlens": lengths,
            "causal": True,
            "softcap": 1.4,
            "window_size": (9, 0),
            "q_descale": scales[0],
            "k_descale": scales[1],
            "v_descale": scales[2],
        }
        y = fa.flash_attn_with_kvcache(q, k, v, **opts)
        slow = fa.flash_attn_with_kvcache(q, k, v, return_softmax_lse=True, **opts)[0]
        assert torch.equal(y, slow)
        for i, length in enumerate(active):
            if not length:
                assert not y[i].count_nonzero()
                continue
            ref, _, _ = _reference(
                q[i : i + 1],
                k[i : i + 1, :length],
                v[i : i + 1, :length],
                causal=True,
                cap=1.4,
                window=(9, 0),
                scales=[a[i : i + 1] if a is not None else None for a in scales],
            )
            _close(y[i], ref[0])
    with pytest.raises(ValueError):
        fa.flash_attn_with_kvcache(
            q, k, v, cache_seqlens=-1 if fixed else _ints(device, [0, 106, 77])
        )


@pytest.mark.parametrize("dtype", [F16, BF16, FP8])
@pytest.mark.parametrize("splits", [1, 3])
def test_static_cache_graph_and_range_guard(device, dtype, splits):
    # Integer lengths with the identity page map require no metadata readback.
    torch.manual_seed(17184)
    q = _data((2, 2, 4, 64), dtype, device)
    k = _data((2, 257, 2, 64), dtype, device)
    v = _data((2, 257, 2, 64), dtype, device)

    def call():
        return fa.flash_attn_with_kvcache(
            q, k, v, cache_seqlens=251, num_splits=splits, causal=True
        )

    with pytest.raises(ValueError):
        fa.flash_attn_with_kvcache(q, k[:1], v[:1], cache_seqlens=120, num_splits=splits)
    with pytest.raises(ValueError):
        fa.flash_attn_with_kvcache(q, k, v, cache_seqlens=258, num_splits=splits)
    with pytest.raises(ValueError):
        fa.flash_attn_with_kvcache(q, k, v, cache_seqlens=11, cache_batch_idx=_ints(device, [0, 2]))
    with torch.cuda.device(device):
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            call()
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=side):
            out = call()
        for _ in range(2):
            v.copy_(_data(v.shape, dtype, device))
            graph.replay()
            y, _, _ = _reference(q, k[:, :251], v[:, :251], causal=True)
            _close(out, y)
            assert torch.equal(out, call())
