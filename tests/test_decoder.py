import pytest
import torch

from kuda._arch import CAPABILITIES
from kuda.model import Config, Decoder, _split_half
from kuda.quant import quantize
from kuda.speculative import speculative_generate

devices = [
    f"cuda:{i}"
    for i in range(torch.cuda.device_count())
    if torch.cuda.get_device_capability(i) in CAPABILITIES
]


def tiny(dev, bits=4, seed=5, split=None):
    torch.manual_seed(seed)
    cfg = Config(256, 512, 2, 4, 2, 1.0e-6, 10000.0, 128)

    def weight(n, k=256):
        x = torch.randn((n, k), device=dev, dtype=torch.float16) * 0.02
        return quantize(x, bits) if bits else x

    def norm():
        return torch.ones(256, device=dev)

    state = {
        "token_embd.weight": weight(256),
        "output.weight": weight(256),
        "output_norm.weight": norm(),
    }
    for layer in range(2):
        p = f"blk.{layer}."
        for name, n in [
            ("attn_q", 256),
            ("attn_k", 128),
            ("attn_v", 128),
            ("attn_output", 256),
            ("ffn_gate", 512),
            ("ffn_up", 512),
        ]:
            state[p + name + ".weight"] = weight(n)
        for name in ("attn_norm", "ffn_norm"):
            state[p + name + ".weight"] = norm()
        state[p + "ffn_down.weight"] = weight(256, 512)
    if split is not None:

        class Placed(dict):
            device = dev

            def __getitem__(self, key):
                return super().__getitem__(key).to(self.device)

        state = Placed(state)
    return Decoder(state, cfg, torch.device(dev), split=split)


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("bits", [4, 5, 6, 8, None])
def test_verification_matches_progressive_steps(device, bits):
    model = tiny(device, bits)
    prompt = torch.randint(0, 256, (1, 17), device=device)
    block = torch.randint(0, 256, (1, 4), device=device)
    ctx = model.session(64, graph=True, prefill_graph=True)
    seq = model.session(64, graph=False)
    for length in [4, 4, 3, 2, 1]:
        prompt = (prompt + 1) % 256
        torch.testing.assert_close(ctx.prefill(prompt), seq.prefill(prompt))
        y = ctx.extend(block[:, :length])
        z = torch.stack([seq.step(v) for v in block[:, :length].T], dim=1)
        torch.testing.assert_close(y, z, atol=0.003, rtol=0.002)
        ctx.rewind(17)
        seq.rewind(17)
        torch.testing.assert_close(ctx.step(block[:, 3]), seq.step(block[:, 3]))
    with pytest.raises(ValueError):
        ctx.rewind(64)
    with pytest.raises(ValueError):
        ctx.generate(torch.tensor([[-1]], device=device), 2)
    with pytest.raises(ValueError):
        ctx.extend(prompt)


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("graph", [False, True])
def test_fa3_session(device, graph):
    model = tiny(device)
    a = model.session(96, batch=2, graph=graph, prefill_graph=graph)
    b = model.session(96, batch=2, graph=graph, prefill_graph=graph, fa3=True)
    for _ in range(2):
        prompt = torch.randint(0, 256, (2, 69), device=device)
        block = torch.randint(0, 256, (2, 3), device=device)
        torch.testing.assert_close(a.prefill(prompt), b.prefill(prompt), atol=0.004, rtol=0.007)
        torch.testing.assert_close(a.extend(block), b.extend(block), atol=0.004, rtol=0.007)
        torch.testing.assert_close(a.step(block[:, 0]), b.step(block[:, 0]), atol=0.004, rtol=0.007)
    assert b.prefill_graph.captures == int(graph)


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("kind", ["fp16", "fp8"])
@pytest.mark.parametrize("batch,fused,norm", [(1, True, False), (2, False, True), (4, True, True)])
def test_fa3_cache_session(device, kind, batch, fused, norm):
    model = tiny(device)
    if norm:
        for layer in model.blocks:
            layer.can_fuse = False
            layer.qk_norm = tuple(torch.ones(model.cfg.dim, device=device) for _ in range(2))
    a = model.session(97, batch=batch, graph=False, fa3=True, fused=fused)
    b = model.session(97, batch=batch, graph=True, prefill_graph=True, fa3_kv=kind, fused=fused)
    c = model.session(97, batch=batch, graph=False, fa3_kv=kind, fused=fused)
    assert b.cache.nbytes * (2 if kind == "fp8" else 1) == a.cache.nbytes
    for i in range(2):
        ids = torch.randint(0, 256, (batch, 68), device=device)
        new = torch.randint(0, 256, (batch, 7), device=device)
        x = a.prefill(ids)
        for session in (b, c):
            torch.testing.assert_close(session.prefill(ids), x, rtol=0, atol=0)
            written = session.cache[..., :68, :]
            expected = a.cache[..., :68, :].clamp(-448, 448).to(written.dtype)
            assert torch.equal(written.view(torch.uint8), expected.view(torch.uint8))
        for j in range(i + 1):
            y = b.step(new[:, j])
            torch.testing.assert_close(y, c.step(new[:, j]), rtol=0, atol=0)
            z = a.step(new[:, j])
            if kind == "fp16":
                torch.testing.assert_close(y, z, atol=0.003, rtol=0.003)
        block = new[:, 2:6]
        y = b.extend(block)
        torch.testing.assert_close(y, c.extend(block), rtol=0, atol=0)
        assert y.isfinite().all()
        offset = 69 + i
        b.rewind(offset)
        seq = torch.stack([b.step(token) for token in block.T], dim=1)
        torch.testing.assert_close(y, seq, atol=0.005 if kind == "fp16" else 0.025, rtol=0.008)
        c.rewind(offset)
        b.rewind(offset)
        torch.testing.assert_close(b.step(new[:, -1]), c.step(new[:, -1]), rtol=0, atol=0)
    assert b.prefill_graph.captures == b.extend_graph.captures == 1
    with pytest.raises(ValueError, match="fa3_kv"):
        model.session(97, fa3_kv="nf4")


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("kind", ["fp16", "fp8"])
@pytest.mark.parametrize("splits", [1, 20, 32, 256])
def test_fa3_decoder_partitions(device, kind, splits):
    from kuda._fa3_decode import DecodeStep

    model = tiny(device)
    a = model.session(117, graph=False, fa3_kv=kind)
    b = model.session(117, graph=True, fa3_kv=kind, fa3_kv_splits=splits)
    assert DecodeStep(b, 1, False).plan[0] == splits
    assert DecodeStep(b, 4, False).plan[0] == splits
    assert a.fa3_kv_splits == 0
    for n in (79, 7):
        tokens = torch.randint(0, 256, (1, n + 6), device=device)
        torch.testing.assert_close(
            a.prefill(tokens[:, :n]), b.prefill(tokens[:, :n]), rtol=0, atol=0
        )
        # The fixed graph must also handle a shorter prefix than the split count.
        for fn, sample in (("step", tokens[:, n]), ("extend", tokens[:, n + 1 : n + 5])):
            left, right = getattr(a, fn)(sample), getattr(b, fn)(sample)
            torch.testing.assert_close(
                left, right, atol=0.025 if kind == "fp8" else 0.005, rtol=0.008
            )
        b.rewind(n)
        cached = b.step(tokens[:, n])
        b.rewind(n)
        torch.testing.assert_close(cached, b.step(tokens[:, n]), rtol=0, atol=0)


@pytest.mark.parametrize("device", devices)
def test_decoder_rejects_bad_partition_counts(device):
    model = tiny(device)
    for bad in (-1, 257, True, None, 2.5):
        with pytest.raises(ValueError, match="fa3_kv_splits"):
            model.session(32, fa3_kv="fp16", fa3_kv_splits=bad)
    with pytest.raises(ValueError, match="fa3_kv_splits"):
        model.session(32, fa3=True, fa3_kv_splits=16)


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("kind", [None, "prefill", "fp16", "fp8"])
@pytest.mark.parametrize("chunk,batch,norm", [(17, 2, False), (32, 1, True)])
def test_chunked_prefill(device, kind, chunk, batch, norm):
    model = tiny(device)
    if norm:
        for layer in model.blocks:
            layer.can_fuse = False
            layer.qk_norm = tuple(torch.ones(model.cfg.dim, device=device) for _ in range(2))
    kva = kind if kind in ("fp16", "fp8") else None
    eager = model.session(99, batch=batch, graph=False, fa3=bool(kind), fa3_kv=kva)
    ctx = model.session(
        99, batch=batch, prefill_graph=True, fa3=bool(kind), fa3_kv=kva, prefill_chunk_size=chunk
    )
    # Non-aligned chunks, short graph replay, a one-row tail and a shorter
    # request in the same cache. Guard bytes beyond the prompt cannot change.
    for n in (chunk * 2 + 1, chunk, chunk, chunk + 5):
        ids = torch.randint(0, 256, (batch, n), device=device)
        with torch.inference_mode():
            ctx.cache.view(torch.uint8).fill_(0x7F)
        out = ctx.prefill(ids)
        assert ctx.length == n and (ctx.position == n).all()
        torch.testing.assert_close(out, eager.prefill(ids), atol=0.004, rtol=0.006)
        assert (ctx.cache[..., n:, :].view(torch.uint8) == 0x7F).all()
        # First layer K/V depend on the original embeddings only.
        torch.testing.assert_close(
            ctx.cache[0, ..., :n, :].float(),
            eager.cache[0, ..., :n, :].float(),
            atol=0.002,
            rtol=0.006,
        )
        t = torch.randint(0, 256, (batch, 4), device=device)
        tol = 0.025 if kva == "fp8" else 0.005
        torch.testing.assert_close(ctx.extend(t), eager.extend(t), atol=tol, rtol=0.008)
        torch.testing.assert_close(ctx.step(t[:, -1]), eager.step(t[:, -1]), atol=tol, rtol=0.008)
    assert ctx.prefill_graph.captures == 1
    for invalid in (True, 0, -1, 3.5, "64"):
        with pytest.raises(ValueError, match="prefill_chunk_size"):
            model.session(20, prefill_chunk_size=invalid)


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("kind", ["fp16", "fp8"])
def test_chunked_cache_reuses_prefix_storage(device, kind, monkeypatch):
    from kuda import flash_attn_3

    # Prefix lengths vary, but the backing addresses must stay fixed for
    # every layer. A contiguous copy per growing slice can exhaust VRAM.
    attention = flash_attn_3.flash_attn_func
    reads = []

    def traced(q, k, v, **settings):
        assert k.is_contiguous() and v.is_contiguous()
        assert k.dtype == v.dtype == torch.float16
        reads.append((k.data_ptr(), v.data_ptr(), k.size(1)))
        return attention(q, k, v, **settings)

    monkeypatch.setattr(flash_attn_3, "flash_attn_func", traced)
    ctx = tiny(device).session(124, batch=2, prefill_chunk_size=32, fa3_kv=kind)
    out = ctx.prefill(torch.randint(0, 256, (2, 105), device=device))
    assert out.isfinite().all()
    assert len(reads) == 16
    for b in range(2):
        requests = reads[b::2]
        assert [n for _, _, n in requests] == [32, 64, 96, 105] * 2
        assert len({(k, v) for k, v, _ in requests}) == 1
    assert reads[0][0] != reads[1][0] and reads[0][1] != reads[1][1]


@pytest.mark.skipif(len(devices) < 2, reason="Two local CUDA devices needed")
@pytest.mark.parametrize("kind", ["fp16", "fp8"])
@pytest.mark.parametrize("splits", [0, 32])
def test_chunked_two_devices(kind, splits):
    dev, other = devices[:2]
    opts = {"fa3_kv": kind, "fa3_kv_splits": splits}
    single = tiny(dev, bits=None).session(96, batch=2, graph=False, **opts)
    model = tiny(dev, bits=None, split=(1, torch.device(other)))
    ctx = model.session(96, batch=2, prefill_chunk_size=32, prefill_graph=True, **opts)
    assert ctx.fa3_kv_splits == ctx.back.fa3_kv_splits == splits
    assert ctx.cache.device == torch.device(dev) and ctx.back.cache.device == torch.device(other)
    for n in (65, 25, 61):
        tokens = torch.randint(0, 256, (2, n + 5), device=dev)
        a, b = ctx.prefill(tokens[:, :n]), single.prefill(tokens[:, :n])
        torch.testing.assert_close(a, b, atol=0.004, rtol=0.006)
        tol = 0.025 if kind == "fp8" else 0.006
        for mode, inputs in [("step", tokens[:, n]), ("extend", tokens[:, n + 1 :])]:
            a, b = (getattr(s, mode)(inputs) for s in [ctx, single])
            torch.testing.assert_close(a, b, atol=tol, rtol=0.008)
    assert all(g.captures == 1 for pair in ctx.stages.values() for g in pair)


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("d", [64, 128])
@pytest.mark.parametrize("m", [1, 4])
@pytest.mark.parametrize("kind", ["fp16", "fp8"])
def test_positioned_fa3_read(device, d, m, kind):
    from types import SimpleNamespace

    from kuda._fa3_decode import DecodeStep

    torch.manual_seed(114)
    b, h, g, n, pos = 2, 8, 2, 1025, 771
    dtype = torch.float8_e4m3fn if kind == "fp8" else torch.half
    cfg = SimpleNamespace(heads=h)
    cache = torch.randn(1, 2, b, g, n, d, device=device, dtype=torch.half).to(dtype)
    cs = torch.rand(n, d, device=device)
    position = torch.full((b,), pos, device=device, dtype=torch.int32)
    state = SimpleNamespace(
        model=SimpleNamespace(cfg=cfg), cache=cache, cs=cs, position=position, fa3_kv_splits=0
    )
    ctx = DecodeStep(state, m, False)
    before = cache.clone()
    if kind == "fp8":
        ctx.scratch.normal_()
        ctx.scratch[0, 0, 0, 0, 0] = 512
        ctx.scratch[1, 0, 0, 0, 0] = -500
        ctx.write(cache[0])
        assert torch.equal(ctx.cs, cs[pos : pos + m])
        assert cache[0, 0, 0, 0, pos, 0].float().item() == 448
        assert cache[0, 1, 0, 0, pos, 0].float().item() == -448
        before[..., pos : pos + m, :].copy_(ctx.scratch.clamp(-448, 448).to(dtype))
    assert torch.equal(before.view(torch.uint8), cache.view(torch.uint8))
    q = torch.randn(b, h, m, d, dtype=torch.half, device=device)
    out = ctx.read(q.squeeze(2) if m == 1 else q, cache[0])
    k, v = (
        x[:, :, : pos + m].float().cpu().double().repeat_interleave(h // g, dim=1)
        for x in before[0]
    )
    z = (q.to(dtype).float().cpu().double() @ k.mT) * d**-0.5
    z.masked_fill_(torch.ones(m, pos + m, dtype=torch.bool).triu(pos + 1), -torch.inf)
    expected = z.softmax(-1) @ v
    if kind == "fp8":
        expected = expected.bfloat16().double()
    torch.testing.assert_close(out.cpu().double(), expected, atol=0.002, rtol=0.003)


@pytest.mark.parametrize("device", devices)
def test_speculative(device):
    target = tiny(device, seed=7)
    prompt = torch.tensor([[13, 9, 5, 7]], device=device)
    reference = target.session(64).generate(prompt, 12)
    # Ensure disagreement deterministically by rotating the target output
    # rows. Two randomly initialized models can agree if embeddings are tied.
    rotated = tiny(device, seed=7)
    w = target.head
    rotated.head = type(w)(w.codes.roll(1, 0), w.scales.roll(1, 0), w.format, w.k)
    for draft in [target, rotated]:
        for lookahead in [1, 2, 3]:
            result = speculative_generate(
                target.session(64), draft.session(64), prompt, 12, lookahead=lookahead
            )
            torch.testing.assert_close(result.tokens, reference)
            if target is draft:
                assert result.accepted == result.proposed
            else:
                assert result.accepted < result.proposed
    r = speculative_generate(
        target.session(64), target.session(64), prompt, 12, stop=[reference[0, 0].item()]
    )
    assert r.proposed == 0 and r.tokens.shape == (1, 1)


def test_rotary_row_permutation():
    x = torch.arange(3 * 64 * 5).view(3 * 64, 5)
    paired = x.view(3, 2, 32, 5).transpose(1, 2).reshape_as(x)
    torch.testing.assert_close(_split_half(paired, 3), x)
    torch.testing.assert_close(_split_half(paired[:, 0], 3), x[:, 0])


@pytest.mark.parametrize("device", devices)
def test_rotary_packed(device):
    x = torch.randn(192, 512, device=device)
    w = quantize(x.view(3, 2, 32, 512).transpose(1, 2).reshape_as(x), bits=6)
    restored = _split_half(w, 3)
    assert torch.equal(restored.dequantize(), quantize(x, bits=6).dequantize())
