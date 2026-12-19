import pytest
import torch

import kuda
from kuda._arch import NATIVE_BF16, SUPPORTED, parse_archs
from kuda._dispatch import supports_device
from kuda.attention import DIMS
from kuda.paged import _scheduled_attention

devices = [f"cuda:{i}" for i in range(torch.cuda.device_count()) if supports_device(i)]


def test_targets():
    assert parse_archs("ampere") == [80, 86, 87]
    assert parse_archs("ada") == [89]
    assert parse_archs("89,sm_89,ada") == [89]
    assert parse_archs("ampere,ada") == list(NATIVE_BF16)
    assert parse_archs("70, sm_75,ampere,86,ada") == list(SUPPORTED)
    assert parse_archs("all") == list(SUPPORTED)
    for item in ("", "8.0", "70,", "88", "100", "sm_80a"):
        with pytest.raises(ValueError):
            parse_archs(item)


def _case(device, d, lens, context, layout="separate", dtype=torch.float16, causal=True):
    torch.manual_seed(88 + d)
    heads, groups, size = 6, 2, 16
    n = sum(lens)
    starts = torch.tensor([0, *lens], device=device, dtype=torch.int32).cumsum(0, dtype=torch.int32)
    lengths = torch.tensor(context, device=device, dtype=torch.int32)
    width = (max(context) + size - 1) // size
    blocks = width * len(lens)
    table = torch.randperm(blocks, dtype=torch.int32, device=device).view(-1, width)
    if layout == "interleaved":
        cache = torch.zeros((blocks, 2, size, groups, d), device=device, dtype=dtype)
        k, v = cache.unbind(1)
    elif layout == "hnd":
        # Combined KV state in the layout used by recent vLLM versions.
        cache = torch.zeros((blocks, groups, size, 2 * d), device=device, dtype=dtype)
        k, v = cache.transpose(1, 2).chunk(2, dim=-1)
    else:
        k, v = torch.zeros((2, blocks, size, groups, d), device=device, dtype=dtype).unbind()
    raw = torch.randn(sum(context), groups * 3, d, dtype=dtype, device=device)
    x, y, _ = raw.chunk(3, dim=1)
    q = torch.randn(n, heads, d, device=device, dtype=dtype)
    slots = []
    for b, c in enumerate(context):
        pos = torch.arange(c, device=device)
        slots.append(table[b, pos // size] * size + pos % size)
    kuda.cache_write(x, y, k, v, torch.cat(slots))
    out, lse = kuda.paged_attention(
        q,
        k,
        v,
        table,
        starts,
        lengths,
        max_query_len=max(lens),
        scale=0.125,
        causal=causal,
        return_lse=True,
    )
    i = j = 0
    for m, c in zip(lens, context):
        key = x[j : j + c].float().transpose(0, 1).repeat_interleave(heads // groups, 0)
        value = y[j : j + c].float().transpose(0, 1).repeat_interleave(heads // groups, 0)
        score = q[i : i + m].float().transpose(0, 1) @ key.mT * 0.125
        if causal:
            mask = torch.ones((m, c), device=device, dtype=torch.bool).triu(c - m + 1)
            score.masked_fill_(mask, -torch.inf)
        expected = score.softmax(-1) @ value
        tol = 0.018 if dtype == torch.bfloat16 else 0.002
        torch.testing.assert_close(
            out[i : i + m].float(), expected.transpose(0, 1), atol=tol, rtol=tol
        )
        torch.testing.assert_close(lse[i : i + m], score.logsumexp(-1).T, atol=3e-5, rtol=1e-5)
        i += m
        j += c


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("d", DIMS)
@pytest.mark.parametrize(
    "lens,context,layout",
    [
        ([1, 1, 1], [33, 257, 1], "interleaved"),
        ([2, 1, 1], [37, 1033, 1], "hnd"),
        ([3, 1, 2], [3, 48, 9], "hnd"),
        ([74, 1, 21], [96, 100, 73], "separate"),
        ([13, 32, 2], [32, 32, 48], "hnd"),
    ],
)
def test_paged(device, d, lens, context, layout):
    _case(device, d, lens, context, layout)


@pytest.mark.parametrize("device", devices)
def test_noncausal(device):
    _case(device, 80, [3, 18], [24, 38], causal=False)
    _case(device, 96, [2, 1], [18, 24], causal=False)
    for d in DIMS:
        _case(device, d, [3, 18], [24, 38], "interleaved", torch.bfloat16)
        _case(device, d, [1, 1], [18, 24], "hnd", torch.bfloat16)
        _case(device, d, [2, 1], [1025, 3], "hnd", torch.bfloat16)


@pytest.mark.parametrize("device", devices)
def test_page_bounds_and_sharing(device):
    q = torch.zeros(2, 4, 32, device=device, dtype=torch.half)
    k, v = torch.zeros(2, 3, 16, 2, 32, device=device, dtype=torch.half)
    idx = lambda *xs: torch.tensor(xs, device=device, dtype=torch.int32)
    kuda.cache_write(q[:, :2], q[:, :2] + 1, k, v, idx(0, -1))
    assert v.sum() == 64
    v[1].fill_(3)
    v[2].fill_(7)
    table = idx([0, 1], [0, 2])
    starts = idx(0, 1, 2)
    lengths = idx(17, 17)
    out = kuda.paged_attention(q, k, v, table, starts, lengths, max_query_len=1)
    torch.testing.assert_close(
        out[:, 0, 0], torch.tensor([4 / 17, 8 / 17], device=device, dtype=q.dtype)
    )
    for ids in (idx(0, 0), idx(-2, 7), idx(48, 0)):
        with pytest.raises(ValueError):
            kuda.cache_write(q[:, :2], q[:, :2], k, v, ids)
    with pytest.raises(ValueError):
        kuda.cache_write(q[:, :2], q[:, :2], k, k, idx(0, 1))
    for bad in (idx([0, 3], [0, 2]), idx([0, -1], [0, 2])):
        with pytest.raises(ValueError):
            kuda.paged_attention(q, k, v, bad, starts, lengths)
        for bound in (1, 9):
            y = kuda.paged_attention(
                q, k, v, bad, starts, lengths, max_query_len=bound, validate=False
            )
            assert y[0].count_nonzero() == 0 and torch.equal(y[1], out[1])
    for bad in (idx(-1, 1, 2), idx(0, 3, 2), idx(0, 0, 1)):
        with pytest.raises(ValueError):
            kuda.paged_attention(q, k, v, table, bad, lengths)


@pytest.mark.parametrize(
    "device,dtype",
    [(dev, dtype) for dev in devices for dtype in [torch.half, torch.bfloat16]],
)
@pytest.mark.parametrize("splits", [1, 5, 32])
def test_paged_graph(device, dtype, splits):
    with torch.cuda.device(device), torch.cuda.stream(torch.cuda.Stream(device=device)):
        q = torch.randn(2, 2, 64, dtype=dtype, device=device)
        k, v = torch.zeros(2, 3, 16, 2, 64, device=device, dtype=q.dtype)
        table = torch.tensor([[0], [1]], dtype=torch.int32, device=device)
        starts = torch.arange(3, dtype=torch.int32, device=device)
        lengths = torch.ones(2, dtype=torch.int32, device=device)
        slots = torch.tensor([0, 16], device=device)

        def step():
            kuda.cache_write(q, q, k, v, slots, validate=False)
            return kuda.paged_attention(
                q,
                k,
                v,
                table,
                starts,
                lengths,
                max_query_len=1,
                validate=False,
                splits=splits,
            )

        step()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream(device)):
            out = step()
        for page in [2, 0]:
            q.normal_()
            table[0, 0] = page
            slots[0] = page * 16
            graph.replay()
            assert torch.equal(q, out)


@pytest.mark.parametrize("device", devices)
def test_split_guards(device):
    q = torch.ones(2, 4, 64, dtype=torch.half, device=device)
    k = torch.full((64, 16, 2, 64), -32.0, dtype=q.dtype, device=device)
    v = torch.ones_like(k)
    starts = torch.tensor([0, 1, 2], dtype=torch.int32, device=device)
    lengths = torch.tensor([1, 1024], dtype=torch.int32, device=device)
    table = torch.arange(64, dtype=torch.int32, device=device)[None].repeat(2, 1)
    args = (q, k, v, table, starts, lengths)
    for count in (None, 1, 3, 16, 32):
        out, lse = kuda.paged_attention(*args, return_lse=True, splits=count)
        assert torch.equal(out, q)
        expected = lengths.float().log()[:, None].expand_as(lse) - 256.0
        torch.testing.assert_close(lse, expected, atol=3e-5, rtol=1e-6)
    for count in (0, -1, 1.0, True, 33):
        with pytest.raises(ValueError):
            kuda.paged_attention(*args, splits=count)
    with pytest.raises(ValueError):
        kuda.paged_attention(*args, max_query_len=5, splits=2)
    # A bad physical page in one partition invalidates the whole row.
    table[1, 8] = 64
    out, lse = kuda.paged_attention(*args, return_lse=True, splits=8, validate=False)
    assert torch.equal(out[0], q[0]) and not out[1].any() and lse[1].isneginf().all()


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("dtype", [torch.half, torch.bfloat16])
@pytest.mark.parametrize("bound,d,width", [(1, 64, 1), (1, 128, 64), (4, 128, 8)])
@pytest.mark.parametrize("short", [False, True] if torch.version.hip else [False])
def test_fa3_engine_graph(device, dtype, bound, d, width, short):
    with torch.cuda.device(device), torch.cuda.stream(torch.cuda.Stream(device=device)):
        torch.manual_seed(239)
        # Two requests share their first physical page. The KV views are
        # interleaved. A final row is reserved for graph padding.
        count = 2 * bound + 1
        q = torch.randn(count, 8, d, dtype=dtype, device=device)
        k, v = torch.randn(2, count, 2, d, dtype=dtype, device=device)
        storage = torch.randn(8, 2, 16, 2, d, dtype=dtype, device=device)
        keys, values = storage.unbind(1)
        table = torch.full((2, width), -1, dtype=torch.int32, device=device)
        starts = torch.zeros(3, dtype=torch.int32, device=device)
        lengths = torch.ones(2, dtype=torch.int32, device=device)
        slots = torch.full((count,), -1, dtype=torch.int64, device=device)
        opts = {} if short else {"window_size": (12, 0), "softcap": 1.7}
        target = torch.empty_like(q)

        def step():
            result = _scheduled_attention(
                q,
                k,
                v,
                keys,
                values,
                slots,
                table,
                starts,
                lengths,
                bound,
                0.125,
                **opts,
                fa3=True,
                short_decode=bool(torch.version.hip),
                output=target,
            )
            assert (result is target) == short
            return result

        def update(page, live):
            p = 0 if width == 1 else 1
            if p:
                table[:, 0] = 7
            table[0, p], table[1, p] = page, 2
            starts[1], starts[2] = bound, bound + live
            lengths[0], lengths[1] = p * 16 + bound + page, p * 16 + live + 2
            slots.fill_(-1)
            slots[:bound] = torch.arange(bound, device=device) + page * 16 + page
            slots[bound : bound + live] = torch.arange(live, device=device) + 2 * 16 + 2

        update(1, bound)
        step()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream(device)):
            out = step()
        for page, live in ((3, bound), (4, 0), (5, 1)):
            q.normal_()
            k.normal_()
            v.normal_()
            update(page, live)
            expect = storage.clone()
            kuda.cache_write(k, v, *expect.unbind(1), slots)
            active = bound + live
            baseline = kuda.paged_attention(
                q[:active],
                *expect.unbind(1),
                table,
                starts,
                lengths,
                max_query_len=bound,
                scale=0.125,
                causal=True,
                **opts,
            )
            graph.replay()
            assert torch.equal(expect, storage)
            tol = 0.02 if dtype == torch.bfloat16 else 0.003
            torch.testing.assert_close(out[:active], baseline, rtol=tol, atol=tol)
            assert not out[active:].count_nonzero()
            if width > 1:
                assert torch.equal(storage[7], expect[7])


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("pages", [128, 129, 512])
def test_fa3_visible_page_boundary(device, dtype, pages):
    # Four requests with two queries each, the same shape as an 8B engine warmup.
    # Share the immutable prefix, shuffle every physical page, then replay a
    # different set of lengths. Use an independent FP64 check on the host.
    rng = torch.Generator().manual_seed(1703)
    length = 16 * pages
    cpu = torch.randn(pages, 2, 16, 8, 128, generator=rng).to(dtype)
    order = torch.randperm(pages, generator=rng)
    query = torch.randn(8, 32, 128, generator=rng).to(dtype)
    ref_k, ref_v = (
        x.reshape(length, 8, 128).transpose(0, 1).double() for x in cpu[order].unbind(1)
    )
    factor = 128**-0.5
    with torch.cuda.device(device), torch.cuda.stream(torch.cuda.Stream(device=device)):
        keys, values = cpu.to(device).unbind(1)
        table = order.int().expand(4, -1).contiguous().to(device)
        starts = torch.arange(0, 9, 2, device=device, dtype=torch.int32)
        lengths = torch.full((4,), length, dtype=torch.int32, device=device)
        slots = torch.full((8,), -1, dtype=torch.int64, device=device)
        q = query.to(device)
        kv = q[:, :8].contiguous()
        target = torch.empty_like(q)

        def step():
            return _scheduled_attention(
                q,
                kv,
                kv,
                keys,
                values,
                slots,
                table,
                starts,
                lengths,
                2,
                factor,
                fa3=True,
                short_decode=True,
                output=target,
            )

        step()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream(device)):
            result = step()
        assert (result is target) == (bool(torch.version.hip) and length <= 2048)
        for live in ([length, length - 1, 17, 2], [16, 31, length - 16, length]):
            lengths.copy_(torch.tensor(live, dtype=torch.int32))
            graph.replay()
            actual = result.cpu().double()
            for row in range(8):
                stop = live[row // 2] + row % 2 - 1
                x = query[row].double().view(8, 4, 128)
                prob = (x @ ref_k[:, :stop].transpose(1, 2) * factor).softmax(-1)
                ref = (prob @ ref_v[:, :stop]).reshape(32, 128)
                err = (actual[row] - ref).norm() / ref.norm()
                assert err < (0.005 if dtype == torch.bfloat16 else 0.001)


@pytest.mark.parametrize("device", devices)
def test_fa3_engine_guards(device):
    q = torch.ones(1, 4, 64, dtype=torch.half, device=device)
    k, v = torch.zeros((2, 1, 16, 4, 64), dtype=q.dtype, device=device)
    table = torch.zeros((1, 1), dtype=torch.int32, device=device)
    starts = torch.arange(2, dtype=torch.int32, device=device)
    args = (q, q, q, k, v, table[0], table, starts, starts[1:])
    with pytest.raises(ValueError, match="four queries"):
        _scheduled_attention(*args, 5, None, fa3=True)
    with pytest.raises(ValueError):
        _scheduled_attention(*args, 1, None, fa3=True, softcap=-1.0)
    with pytest.raises(RuntimeError, match="inference only"):
        _scheduled_attention(q.requires_grad_(), *args[1:], 1, None, fa3=True)
    assert not k.count_nonzero() and not v.count_nonzero()
