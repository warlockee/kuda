"""Compare KUDA score transforms to an explicit FP32 attention matrix."""

import math

import pytest
import torch

from kuda import flash_attention, paged_attention
from kuda import flash_attn as fa2
from kuda import flash_attn_3 as fa3
from kuda._arch import CAPABILITIES
from kuda.attention import DIMS, _score_rule

DEVICES = [
    f"cuda:{i}"
    for i in range(torch.cuda.device_count())
    if torch.cuda.get_device_capability(i) in CAPABILITIES
]
DTYPES = [(d, t) for d in DEVICES for t in (torch.float16, torch.bfloat16)]


def reference(q, k, v, causal, window, chunk, cap, scale=None, offset=None):
    m, n = q.shape[1], k.shape[1]
    group = q.size(2) // k.size(2)
    k, v = (x.float().repeat_interleave(group, dim=2).transpose(1, 2) for x in (k, v))
    scores = q.float().transpose(1, 2) @ k.mT
    scores = scores * (q.shape[-1] ** -0.5 if scale is None else scale)
    if cap:
        scores = cap * (scores / cap).tanh()
    aligned = torch.arange(m, device=q.device)[:, None] + (n - m if offset is None else offset)
    keys = torch.arange(n, device=q.device)[None, :]
    valid = torch.ones((m, n), device=q.device, dtype=torch.bool)
    left, right = window
    if left >= 0:
        valid &= keys >= aligned - left
    if right >= 0:
        valid &= keys <= aligned + right
    if causal:
        valid &= keys <= aligned
    if chunk:
        valid &= keys // chunk == aligned // chunk
    filtered = scores.masked_fill(~valid, -torch.inf)
    lse = filtered.logsumexp(-1)
    empty = ~valid.any(-1, keepdim=True)
    prob = filtered.masked_fill(empty, 0).softmax(-1).masked_fill(empty, 0)
    return (prob @ v).transpose(1, 2), lse


def close(y, ref, gradient=False):
    tol = 0.022 if y.dtype == torch.bfloat16 else 0.003
    if gradient:
        tol *= 2
    torch.testing.assert_close(y.float(), ref.float(), atol=tol, rtol=tol)


@pytest.mark.parametrize(
    "w,c,t",
    [
        ((1,), 0, 0),
        ((0, 0, 0), 0, 0),
        ((-2, 1), 0, 0),
        ((1, True), 0, 0),
        ((1, 1.5), 0, 0),
        ((1 << 30, -1), 0, 0),
        ((-1, -1), -1, 0),
        ((-1, -1), True, 0),
        ((-1, -1), 3.5, 0),
        ((-1, -1), 0, -0.1),
        ((-1, -1), 0, math.inf),
        ((-1, -1), 0, math.nan),
        ((-1, -1), 0, 1e-47),
    ],
)
def test_invalid_rule(w, c, t):
    with pytest.raises(ValueError):
        _score_rule(w, c, t, True)


def test_plain_kernel_selection():
    assert _score_rule((-1, -1), 0, 0.0, False) == ()
    assert _score_rule([-1, -1], 0, 0, True) == ()
    assert _score_rule((3, 8), 9, 0.75, True) == (3, 0, 9, 0.75)
    assert _score_rule((3, 8), 9, 0.75, False) == (3, 8, 9, 0.75)


@pytest.mark.parametrize("device,dtype", DTYPES)
@pytest.mark.parametrize("d", DIMS)
@pytest.mark.parametrize(
    "m,n,causal,window,chunk,cap,scale",
    [
        (73, 108, True, (4, 3), 0, 0.0, None),
        (9, 171, False, (12, 3), 17, 1.25, -0.21),
        (94, 51, False, (-1, 0), 0, 0.8, 0.37),
        (75, 39, True, (7, -1), 13, 3.0, None),
        (86, 83, False, (0, 0), 0, 0.0, None),
        (11, 99, False, (-1, -1), 0, 0.35, 2.0),
        (71, 71, False, (2, -1), 0, 0.0, 0.0),
        (59, 87, True, (-1, -1), 1, 0.0, None),
        (67, 13, False, (-1, -1), 7, 0.0, None),
    ],
)
def test_forward_backward(device, dtype, d, m, n, causal, window, chunk, cap, scale):
    rng = torch.Generator(device=device).manual_seed(d + 11 * m + n)

    def x(length, heads):
        return torch.randn(
            (2, length, heads, d), generator=rng, device=device, dtype=dtype, requires_grad=True
        )

    q, k, v = x(m, 4), x(n, 2), x(n, 2)
    options = {
        "window_size": window,
        "softcap": cap,
        "causal": causal,
        "softmax_scale": scale,
        "return_attn_probs": True,
    }
    y, lse = fa3.flash_attn_func(q, k, v, attention_chunk=chunk, **options)
    fp32 = [t.detach().float().requires_grad_() for t in (q, k, v)]
    want, stats = reference(*fp32, causal, window, chunk, cap, scale)
    close(y, want)
    torch.testing.assert_close(lse, stats, atol=0.0003, rtol=0.0003)
    assert not lse.requires_grad and y.dtype == dtype
    assert not y.transpose(1, 2)[stats.isneginf()].count_nonzero()
    grad = torch.randn(y.shape, device=device, generator=rng, dtype=dtype) * 0.25
    got = torch.autograd.grad(y, (q, k, v), grad)
    expected = torch.autograd.grad(want, fp32, grad.float())
    for actual, ref in zip(got, expected, strict=True):
        close(actual, ref, gradient=True)
    if not chunk:
        alt, aux, mask = fa2.flash_attn_func(q, k, v, **options)
        assert torch.equal(y, alt) and torch.equal(aux, lse) and mask is None


@pytest.mark.parametrize("device,dtype", DTYPES)
def test_upper_left_offset(device, dtype):
    torch.manual_seed(13)
    q, k, v = [torch.randn((1, m, 2, 64), device=device, dtype=dtype) for m in (90, 51, 51)]
    out, stats = flash_attention(
        *[t.transpose(1, 2) for t in (q, k, v)],
        causal=True,
        offset=3,
        return_lse=True,
        window_size=(5, -1),
        attention_chunk=9,
        softcap=0.8,
    )
    ref, lse = reference(q, k, v, True, (5, -1), 9, 0.8, offset=3)
    close(out.transpose(1, 2), ref)
    torch.testing.assert_close(stats, lse, atol=0.0003, rtol=0.0003)


@pytest.mark.parametrize("device,dtype", DTYPES)
def test_packed_and_ragged(device, dtype):
    torch.manual_seed(537)
    qkv = torch.randn((2, 43, 3, 2, 32), device=device, dtype=dtype)
    q, k, v = qkv.unbind(2)
    opts = {"window_size": (4, 7), "attention_chunk": 9, "softcap": 1.7}
    packed = fa3.flash_attn_qkvpacked_func(qkv, **opts)
    close(packed, reference(q, k, v, False, (4, 7), 9, 1.7)[0])
    cuq = torch.tensor([0, 7, 7, 80, 86], dtype=torch.int32, device=device)
    cuk = torch.tensor([0, 63, 70, 70, 86], dtype=torch.int32, device=device)
    a, b, c = (t.flatten(0, 1).requires_grad_() for t in (q, k, v))
    out, lse = fa3.flash_attn_varlen_func(a, b, c, cuq, cuk, 73, 63, return_attn_probs=True, **opts)
    for i, j, x, y in [(0, 7, 0, 63), (80, 86, 70, 86)]:
        ref, stats = reference(a[None, i:j], b[None, x:y], c[None, x:y], False, (4, 7), 9, 1.7)
        close(out[i:j], ref[0])
        torch.testing.assert_close(lse[:, i:j], stats[0], atol=0.0003, rtol=0.0003)
    assert not out[7:80].count_nonzero() and lse[:, 7:80].isneginf().all()
    out.sum().backward()
    assert not a.grad[7:80].count_nonzero() and not b.grad[63:70].count_nonzero()


@pytest.mark.parametrize("device,dtype", DTYPES)
@pytest.mark.parametrize("d", DIMS)
@pytest.mark.parametrize("lengths,splits", [([1, 2], 1), ([2, 4], 9), ([13, 68], 1)])
@pytest.mark.parametrize("causal", [True, False])
def test_paged(device, dtype, d, lengths, splits, causal):
    torch.manual_seed(53 + d)
    context = [91, 135]
    table = torch.randperm(18, dtype=torch.int32, device=device).view(2, 9)
    kc, vc = torch.randn((2, 18, 16, 2, d), device=device, dtype=dtype)
    q = torch.randn((sum(lengths), 6, d), device=device, dtype=dtype)
    starts = torch.tensor([0, lengths[0], sum(lengths)], dtype=torch.int32, device=device)
    lens = torch.tensor(context, dtype=torch.int32, device=device)
    opts = {"window_size": (11, 2), "attention_chunk": 19, "softcap": 1.4, "causal": causal}
    out, lse = paged_attention(
        q,
        kc,
        vc,
        table,
        starts,
        lens,
        max_query_len=max(lengths),
        return_lse=True,
        splits=splits,
        **opts,
    )
    for i, seq in enumerate(q.split(lengths)):
        k, v = (t[table[i].long()].flatten(0, 1)[: context[i]] for t in (kc, vc))
        ref, stats = reference(seq[None], k[None], v[None], causal, (11, 2), 19, 1.4)
        close(out.split(lengths)[i], ref[0])
        torch.testing.assert_close(lse.split(lengths)[i], stats[0].T, atol=0.0003, rtol=0.0003)


@pytest.mark.parametrize("device,dtype", DTYPES)
def test_cache_update_and_rejection(device, dtype):
    torch.manual_seed(88)
    q = torch.randn((2, 3, 4, 64), device=device, dtype=dtype)
    k, v = torch.randn((2, 2, 3, 2, 64), device=device, dtype=dtype)
    kc, vc = torch.randn((2, 2, 64, 2, 64), device=device, dtype=dtype)
    previous = [t.clone() for t in (kc, vc)]
    for options in [{"softcap": -0.1}, {"window_size": (-2, 1)}, {"attention_chunk": -1}]:
        with pytest.raises(ValueError):
            fa3.flash_attn_with_kvcache(q, kc, vc, k, v, cache_seqlens=31, **options)
        assert torch.equal(kc, previous[0]) and torch.equal(vc, previous[1])
    actual, lse, _, _ = fa3.flash_attn_with_kvcache(
        q,
        kc,
        vc,
        k,
        v,
        cache_seqlens=31,
        causal=True,
        return_softmax_lse=True,
        window_size=(7, 0),
        attention_chunk=16,
        softcap=2.1,
    )
    for pages, appended in [(kc, k), (vc, v)]:
        assert torch.equal(pages[:, 31:34], appended)
    want, stats = reference(q, kc[:, :34], vc[:, :34], True, (7, 0), 16, 2.1)
    close(actual, want)
    torch.testing.assert_close(lse, stats, atol=0.0003, rtol=0.0003)


@pytest.mark.parametrize("device,dtype", DTYPES)
@pytest.mark.parametrize("causal", [False, True])
def test_seqused(device, dtype, causal):
    """Only the live part of a padded sequence may affect output or gradients."""

    def vec(values):
        return torch.tensor(values, device=device, dtype=torch.int32)

    torch.manual_seed(912)
    q = torch.full((28, 4, 64), float("nan"), device=device, dtype=dtype)
    k, v = torch.full((2, 39, 2, 64), float("nan"), device=device, dtype=dtype)
    q[0:5].normal_()
    q[19:26].normal_()
    k[:9].normal_()
    v[:9].normal_()
    q, k, v = [t.requires_grad_() for t in (q, k, v)]
    args = (q, k, v, vec([0, 8, 19, 28]), vec([0, 16, 32, 39]), 7, 9)
    options = {"window_size": (3, 2), "softcap": 1.25, "attention_chunk": 4, "causal": causal}
    used_q, used_k = vec([5, 0, 7]), vec([9, 0, 0])
    y, lse = fa3.flash_attn_varlen_func(*args, used_q, used_k, return_attn_probs=True, **options)
    target, stats = reference(q[None, :5], k[None, :9], v[None, :9], causal, (3, 2), 4, 1.25)
    close(y[:5], target[0])
    torch.testing.assert_close(lse[:, :5], stats[0], atol=0.0003, rtol=0.0003)
    assert not y[5:].count_nonzero() and lse[:, 5:].isneginf().all()
    y.sum().backward()
    for t, start in [(q, 5), (k, 9), (v, 9)]:
        assert t.grad.isfinite().all() and not t.grad[start:].count_nonzero()
    for qa, ka in [
        (vec([5, 0, 8]), used_k),
        (used_q, vec([9, 0, 8])),
        (used_q, vec([-1, 0, 2])),
        (used_q.long(), used_k),
        (vec([5, 1]), used_k),
        (used_q, used_k.cpu()),
    ]:
        with pytest.raises(ValueError):
            fa3.flash_attn_varlen_func(*args, qa, ka, **options)


@pytest.mark.parametrize("device,dtype", DTYPES)
@pytest.mark.parametrize(
    "lens,splits", [([1, 3, 0], 7), ([67, 2, 0], 1), ([3, 4, 1], 1), ([17, 6, 0], 33)]
)
@pytest.mark.parametrize("causal", [True, False])
def test_packed_cache(device, dtype, lens, splits, causal):
    """Three requests with distinct query/new-key lengths and physical offsets."""

    def vec(values):
        return torch.tensor(values, dtype=torch.int32, device=device)

    def offsets(sizes):
        return vec([0, *sizes]).cumsum(0, dtype=torch.int32)

    torch.manual_seed(216)
    adds = [2, 1, 0]
    old, pad = [95, 31, 21], [21, 30, 21]
    q = torch.randn(sum(lens), 4, 80, dtype=dtype, device=device)
    k, v = torch.randn(2, sum(adds), 2, 80, dtype=dtype, device=device)
    kc, vc = torch.randn(2, 21, 16, 2, 80, dtype=dtype, device=device)
    table = torch.randperm(21, device=device, dtype=torch.int32).view(3, 7)
    table[:, 0] = -1  # released full padding pages
    before = [kc.clone(), vc.clone()]
    opts = {
        "cu_seqlens_q": offsets(lens),
        "cu_seqlens_k_new": offsets(adds),
        "max_seqlen_q": max(lens),
        "cache_seqlens": vec(old),
        "cache_leftpad": vec(pad),
        "page_table": table,
        "num_splits": splits,
        "causal": causal,
        "window_size": (5, 1),
        "attention_chunk": 13,
        "softcap": 0.73,
        "return_softmax_lse": True,
    }
    invalid = [
        {"cache_leftpad": vec([96, 30, 21])},
        {"num_splits": 257},
        {"cu_seqlens_k_new": vec([0, 1, 3])},
        {"max_seqlen_q": max(lens) - 1},
        {"rotary_seqlens": vec([7, 9, 0])},
    ]
    for bad in invalid:
        with pytest.raises(ValueError):
            fa3.flash_attn_with_kvcache(q, kc, vc, k, v, **(opts | bad))
        assert torch.equal(kc, before[0]) and torch.equal(vc, before[1])
    y, lse, a, b = fa3.flash_attn_with_kvcache(q, kc, vc, k, v, **opts)
    if splits == 1:
        assert a is b is None
    else:
        assert a.shape == (splits, 4, len(q), 80)
        assert b.shape == (splits, 4, len(q))
        merged, logsum = fa3.flash_attn_combine(
            a.transpose(1, 2)[:, None], b.transpose(1, 2)[:, None], out_dtype=dtype
        )
        assert torch.equal(merged[0], y)
        assert torch.equal(logsum[0].T, lse)
    assert y.shape == q.shape and lse.shape == (q.size(1), q.size(0))
    for i, (m, n) in enumerate(zip(lens, adds, strict=True)):
        qa = sum(lens[:i])
        ka = sum(adds[:i])
        start, stop = pad[i], old[i] + n
        added = torch.arange(old[i], stop, device=device)
        for src, original in [(k, before[0]), (v, before[1])]:
            original[table[i, added // 16].long(), added % 16] = src[ka : ka + n]
        if not m:
            continue
        if stop == start:
            assert not y[qa : qa + m].count_nonzero() and lse[:, qa : qa + m].isneginf().all()
            continue
        pos = torch.arange(start, stop, device=device)
        key, value = [t[table[i, pos // 16].long(), pos % 16] for t in (kc, vc)]
        ref, stats = reference(
            q[None, qa : qa + m], key[None], value[None], causal, (5, 1), 13, 0.73
        )
        close(y[qa : qa + m], ref[0])
        torch.testing.assert_close(lse[:, qa : qa + m], stats[0], atol=0.0003, rtol=0.0003)
    assert torch.equal(kc, before[0]) and torch.equal(vc, before[1])


@pytest.mark.parametrize("device,dtype", DTYPES)
@pytest.mark.parametrize("window", [(2, 1), (-1, -1)])
def test_rotary_positions(device, dtype, window):
    """Override the position counter independently of the physical write cursor."""
    torch.manual_seed(639)
    q = torch.randn(2, 4, 4, 64, device=device, dtype=dtype)
    k, v = torch.randn(2, 2, 3, 2, 64, device=device, dtype=dtype)
    kc, vc = torch.randn(2, 2, 32, 2, 64, device=device, dtype=dtype)
    base = torch.tensor([5, 21], device=device, dtype=torch.int32)
    phase = torch.randn(25, 16, device=device)
    cos, sin = phase.cos().to(dtype), phase.sin().to(dtype)

    def rotate(x, advance):
        p = base.long()[:, None] + (torch.arange(x.size(1), device=device) if advance else 0)
        theta = torch.complex(cos[p].float(), sin[p].float())
        z = torch.view_as_complex(x[..., :32].float().reshape(*x.shape[:-1], 16, 2))
        r = torch.view_as_real(z * theta.unsqueeze(2)).flatten(-2)
        return torch.cat((r.to(dtype), x[..., 32:]), dim=-1)

    out = fa3.flash_attn_with_kvcache(
        q,
        kc,
        vc,
        k,
        v,
        cache_seqlens=7,
        rotary_cos=cos,
        rotary_sin=sin,
        rotary_seqlens=base,
        window_size=window,
        num_splits=3,
    )
    close(kc[:, 7:10], rotate(k, True))
    ref, _ = reference(rotate(q, window != (-1, -1)), kc[:, :10], vc[:, :10], False, window, 0, 0.0)
    close(out, ref)


@pytest.mark.parametrize("device,dtype", DTYPES)
@pytest.mark.parametrize("m", [1, 3, 13, 70])
def test_short_prefix(device, dtype, m):
    torch.manual_seed(8556)
    q = torch.randn(2, m, 4, 32, dtype=dtype, device=device)
    kc, vc = torch.randn(2, 2, 7, 2, 32, dtype=dtype, device=device)
    old = torch.tensor([0, 2], dtype=torch.int32, device=device)
    y, lse = fa2.flash_attn_with_kvcache(
        q, kc, vc, cache_seqlens=old, causal=True, return_softmax_lse=True
    )
    ref, stats = reference(q[1:], kc[1:, :2], vc[1:, :2], True, (-1, -1), 0, 0)
    assert not y[0].count_nonzero() and lse[0].isneginf().all()
    close(y[1:], ref)
    torch.testing.assert_close(lse[1:], stats, atol=0.0003, rtol=0.0003)


@pytest.mark.parametrize("device,dtype", DTYPES)
@pytest.mark.parametrize("m", [1, 3, 23])
@pytest.mark.parametrize("window,cap", [(1, 0.0), (19, 1.4), (None, 0.7)])
def test_scheduler_graph(device, dtype, m, window, cap):
    """Replaying a short window must not dereference already reclaimed pages."""
    from kuda.paged import _scheduled_attention

    with torch.cuda.device(device), torch.cuda.stream(torch.cuda.Stream(device=device)):
        torch.manual_seed(157)
        q = torch.randn(m, 6, 64, device=device, dtype=dtype)
        k, v = torch.randn(2, m, 2, 64, device=device, dtype=dtype)
        kc, vc = torch.randn(2, 65, 16, 2, 64, device=device, dtype=dtype)
        table = torch.arange(64, device=device, dtype=torch.int32)[None]
        starts = torch.tensor([0, m], device=device, dtype=torch.int32)
        lengths = torch.tensor([m], device=device, dtype=torch.int32)
        slots = torch.arange(m, device=device)
        limits = (-1, -1) if window is None else (window - 1, 0)

        def step():
            return _scheduled_attention(
                q,
                k,
                v,
                kc,
                vc,
                slots,
                table,
                starts,
                lengths,
                m,
                0.125,
                window_size=limits,
                softcap=cap,
            )

        step()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream(device)):
            out = step()
        for stop in [67, 110, 1015]:
            order = torch.randperm(65, device=device, dtype=torch.int32)[:64]
            table[0].copy_(order)
            if window:
                table[0, : (stop - m - window + 1) // 16] = -1
            pos = torch.arange(stop - m, stop, device=device)
            slots.copy_(order[pos // 16].long() * 16 + pos % 16)
            lengths.fill_(stop)
            q.normal_()
            graph.replay()
            active = torch.arange(stop, device=device)
            key, value = (t[order[active // 16].long(), active % 16] for t in (kc, vc))
            assert torch.equal(key[-m:], k) and torch.equal(value[-m:], v)
            target, _ = reference(q[None], key[None], value[None], True, limits, 0, cap)
            close(out, target[0])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("m", [1, 3, 17])
def test_bf16_pages_do_not_narrow(device, m):
    torch.manual_seed(218)
    factor = 2.0**24
    q = torch.randn(1, m, 4, 64, device=device).bfloat16() * factor
    k, v = torch.randn(2, 1, 205, 2, 64, device=device).bfloat16()
    k /= factor
    v *= factor
    assert not q.half().isfinite().all() and not v.half().isfinite().all()
    for limits, cap in [((-1, -1), 0.0), ((33, 0), 0.93)]:
        got, lse = fa2.flash_attn_with_kvcache(
            q,
            k,
            v,
            causal=True,
            softcap=cap,
            window_size=limits,
            return_softmax_lse=True,
            num_splits=5 if m <= 4 else 1,
        )
        target, stats = reference(q, k, v, True, limits, 0, cap)
        assert got.isfinite().all()
        torch.testing.assert_close(got.float() / factor, target / factor, atol=0.02, rtol=0.02)
        torch.testing.assert_close(lse, stats, atol=0.0003, rtol=0.0003)
