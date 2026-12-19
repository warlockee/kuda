"""Model-free checks for the optional native gfx1102 serving images."""

from . import _hip


def linear():
    import torch

    from .bf16 import bf16_linear, bf16_rms_norm, bf16_swiglu, from_bf16, to_bf16

    rng = torch.Generator().manual_seed(130)
    x, w = (torch.randn(n, 257, generator=rng).bfloat16() for n in (65, 129))
    x[:, 0] *= 2.0**52
    w[:, 0] *= 2.0**-52
    ref = x.double() @ w.double().T
    z = to_bf16(x.float().cuda())
    if not torch.equal(from_bf16(z).cpu(), x.float()):
        raise ValueError("BF16 round trip failed")
    y, counts = bf16_linear(z, w.cuda(), out_dtype=torch.float32, return_stats=True)
    err = (y.cpu().double() - ref).norm() / ref.norm()
    m = bf16_rms_norm(z, torch.ones(257, dtype=z.dtype, device=z.device))
    a = bf16_swiglu(m, m)
    if not torch.isfinite(a).all().item():
        raise ValueError("Unexpected non-finite value")
    if counts.tolist() != [5 * 9 * 17, 0] or not err < 1e-5:
        raise ValueError("Expected accurate native BF16 WMMA on every tile")
    return {"wmma_and_fallback": counts.tolist(), "relative_l2": err.item()}


def _verify_case(dtype, dim, rng):
    import torch

    from .flash_attn_3 import flash_attn_func
    from .paged import cache_write, paged_attention

    host = [
        torch.randn(1, n, h, dim, generator=rng).to(dtype) for n, h in [(39, 4), (47, 2), (47, 2)]
    ]
    inp = [x.cuda().requires_grad_() for x in host]
    q, k, v = (x.double().requires_grad_() for x in host)
    key, value = (x.repeat_interleave(2, 2).transpose(1, 2) for x in (k, v))
    scores = (q.transpose(1, 2) @ key.transpose(-2, -1)) * dim**-0.5
    scores.masked_fill_(torch.ones(39, 47, dtype=torch.bool).triu(9), -torch.inf)
    expected = (scores.softmax(-1) @ value).transpose(1, 2)
    y, lse = flash_attn_func(*inp, causal=True, return_attn_probs=True)
    err = {}

    def compare(tag, actual, ref, bound):
        if not actual.is_cuda or not torch.isfinite(actual).all().item():
            raise ValueError(f"Expected finite HIP output for {tag}")
        ref = ref.detach().double()
        gap = (actual.detach().cpu().double() - ref).norm() / ref.norm()
        if not gap < bound:
            raise ValueError(f"{tag} relative L2 error {gap.item()} >= {bound}")
        err[tag] = gap.item()

    limit = 0.005 if dtype == torch.bfloat16 else 0.001
    compare("dense", y, expected, limit)
    compare("lse", lse, scores.logsumexp(-1), 1e-5)
    dy = torch.randn(y.shape, generator=rng).to(dtype)
    gradients = torch.autograd.grad(y, inp, dy.cuda())
    reference = torch.autograd.grad(expected, (q, k, v), dy.double())
    for tag, actual, target in zip(("dq", "dk", "dv"), gradients, reference, strict=True):
        compare(tag, actual, target, limit * 2)
    with torch.inference_mode():
        q, k, v = (x.detach()[0] for x in inp)
        table = torch.tensor([[2, 0, 1]], dtype=torch.int32, device=q.device)
        slots = (table[0, :, None] * 16 + torch.arange(16, device=q.device)).flatten()[:47]
        kc, vc = torch.full((2, 3, 16, 2, dim), torch.nan, device=q.device, dtype=dtype)
        cache_write(k, v, kc, vc, slots)
        for n, splits in [(39, 1), (1, 3)]:
            starts = torch.tensor([0, n], dtype=torch.int32, device=q.device)
            lengths = torch.tensor([47], dtype=torch.int32, device=q.device)
            out = paged_attention(
                q[-n:], kc, vc, table, starts, lengths, max_query_len=n, splits=splits
            )
            compare("paged" if n > 1 else "decode", out, expected[0, -n:], limit)
    return err


def check_packed():
    """Check compact projections against independent CPU GGUF decoding and FP64 matmul."""
    import gguf
    import numpy as np
    import torch

    from .gguf import BLOCKS, repack
    from .quant import _mixed_qkv

    props = _hip.device_info(0)
    _hip.preload(0, ("gguf", *_hip.PACKED_BF16))
    rng = np.random.default_rng(805)
    gen = torch.Generator().manual_seed(965)
    device = torch.device("cuda", 0)
    errors = {}

    def weights(name, n, k):
        _, block, width = BLOCKS[name]
        data = rng.integers(0, 256, (n * k // block, width), dtype=np.uint8)
        for start in [0, 2] if name == "Q4_K" else [208]:
            scales = rng.uniform(-0.0008, 0.0008, (len(data), 1)).astype("<f2")
            data[:, start : start + 2] = scales.view(np.uint8)
        packed = repack(torch.from_numpy(data).to(device), name, n, k)
        dense = gguf.quants.dequantize(data, getattr(gguf.GGMLQuantizationType, name))
        ref = torch.from_numpy(dense.copy()).reshape(n, k).bfloat16()
        return packed, ref

    def inputs(m, k):
        x = torch.randn((m, k), generator=gen).bfloat16()
        x[0, 0] = 2**18
        x[0, 1] = -(2**19)
        if m > 1:
            x[1] *= 2.0**-32
        return x

    def compare(name, out, x, dense, bias=None):
        ref = x.double() @ dense.double().T
        if bias is not None:
            ref += bias.double()
        if out.dtype != torch.bfloat16 or not out.is_cuda or out.shape != ref.shape:
            raise RuntimeError("Incorrect packed BF16 output")
        got = out.cpu().double()
        delta = (got - ref).norm(dim=1) / ref.norm(dim=1).clamp_min(1e-30)
        maximum = float(delta.max())
        if not 0 <= maximum < 0.005:
            raise RuntimeError(f"{name} relative L2 {maximum:.6g}")
        errors[name] = maximum

    with (
        torch.inference_mode(),
        torch.cuda.device(0),
        torch.cuda.stream(torch.cuda.Stream(device=0)),
    ):
        for name in ("Q4_K", "Q6_K"):
            n, k = 137, 768
            w, dense = weights(name, n, k)
            ids = torch.tensor([0, n - 1, 6, -1, n, 2**36])
            actual = w.gather(ids.to(device), dtype=torch.bfloat16)
            target = torch.cat([dense[[0, n - 1, 6]], torch.zeros(3, k, dtype=torch.bfloat16)])
            torch.testing.assert_close(actual.cpu(), target, rtol=0, atol=0)
            for m in (1, 2, 3, 4, 5, 63, 64, 65, 129):
                x = inputs(m, k)
                bias = torch.randn(n, generator=gen) if m in (3, 64) else None
                # Exercise a misaligned BF16 view as well as a regular activation.
                buf = torch.empty(m * k + 1, device=device, dtype=torch.bfloat16)
                a = buf[1:].view(m, k).copy_(x)
                out = w(a, bias.to(device) if bias is not None else None)
                compare(f"{name}_{m}", out, x, dense, bias)
            wide, ref = weights(name, 17, 8192)
            x = inputs(1, 8192)
            compare(f"{name}_wide", wide(x.to(device)), x, ref)
        shards = [weights(name, n, 512) for name, n in (("Q4_K", 53), ("Q4_K", 17), ("Q6_K", 17))]
        packed, refs = zip(*shards, strict=True)
        dense = torch.cat(refs)
        for m in (1, 2, 3, 4):
            x = inputs(m, 512)
            bias = torch.randn(len(dense), generator=gen)
            out = _mixed_qkv(x.to(device), packed, bias.to(device))
            compare(f"mixed_{m}", out, x, dense, bias)
    return {
        "name": props.name,
        "arch": _hip.ARCH,
        "wave": props.warp_size,
        "torch": str(torch.__version__),
        "hip": torch.version.hip,
        "source": _hip.fingerprint(_hip.packed_bf16_sources()),
        "image": _hip._digest(_hip._image("qbf16")),
        "gguf_source": _hip.fingerprint(_hip.sources()),
        "relative_l2": errors,
    }


def _short_case(dtype, dim, rng):
    import torch

    from .paged import _short_read

    blocks, size, g = 130, 16, 2
    heads = 14 if dim == 64 else 8
    raw = torch.randn((blocks, 2, g, size, dim), generator=rng).to(dtype)
    q = torch.randn((7, heads, dim), generator=rng).to(dtype)
    pages = torch.stack([torch.randperm(blocks, generator=rng)[:128] for _ in range(4)]).int()
    starts = torch.tensor([0, 1, 4, 4, 6], dtype=torch.int32)
    keys, values = raw.cuda().transpose(2, 3).unbind(1)
    query, table, index = q.cuda(), pages.cuda(), starts.cuda()
    lengths = torch.empty((4,), device="cuda", dtype=torch.int32)
    out = torch.empty_like(query)
    scale = dim**-0.5

    def run():
        return _short_read(query, keys, values, table, index, lengths, 3, scale, out)

    lengths.zero_()
    if run() is not out:
        raise RuntimeError("Did not use the supplied vLLM output buffer")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        run()
    errors = []
    # Replay with changing active prefixes, an empty request, and a trailing
    # padded token. Cache pages are strided, shared, and physically shuffled.
    for active in ((1, 29, 0, 2048), (193, 128, 1, 947), (16, 3, 0, 2)):
        lengths.copy_(torch.tensor(active, dtype=torch.int32))
        graph.replay()
        ref = torch.zeros_like(q, dtype=torch.float64)
        for b, last in enumerate(active):
            start, stop = int(starts[b]), int(starts[b + 1])
            if start == stop:
                continue
            slots = pages[b, : (last + size - 1) // size].long()
            k, v = raw[slots].transpose(2, 3).unbind(1)
            k = k.reshape(-1, g, dim)[:last].double()
            v = v.reshape(-1, g, dim)[:last].double()
            for row in range(start, stop):
                end = last - stop + row + 1
                qq = q[row].double().reshape(g, heads // g, dim)
                p = (qq @ k[:end].permute(1, 2, 0) * scale).softmax(-1)
                ref[row] = (p @ v[:end].transpose(0, 1)).reshape(heads, dim)
        result = out.cpu().double()
        delta = (result - ref).flatten(1).norm(dim=1) / ref.flatten(1).norm(dim=1).clamp_min(1e-30)
        err = float(delta.max())
        if not 0 <= err < (0.005 if dtype == torch.bfloat16 else 0.001):
            raise RuntimeError(f"Single-pass HIP attention relative L2 {err:.6g}")
        errors.append(err)
    table[1, 0] = -1
    lengths[0] = 2049
    graph.replay()
    if not torch.equal(out[:4].cpu(), torch.zeros_like(q[:4])):
        raise RuntimeError("Unsafe page reads on invalid or padded input")
    return errors


def check_short():
    import torch

    props = _hip.device_info(0)
    _hip.preload(0, _hip.SHORT)
    rng = torch.Generator().manual_seed(995)
    with (
        torch.inference_mode(),
        torch.cuda.device(0),
        torch.cuda.stream(torch.cuda.Stream(device=0)),
    ):
        return {
            "name": props.name,
            "arch": _hip.ARCH,
            "wave": props.warp_size,
            "torch": str(torch.__version__),
            "hip": torch.version.hip,
            "source": _hip.fingerprint(_hip.short_sources()),
            "image": _hip._digest(_hip._image("short")),
            "relative_l2": {
                f"{kind}_{dim}": _short_case(getattr(torch, kind), dim, rng)
                for kind in ("bfloat16", "float16")
                for dim in (64, 128)
            },
        }


def check():
    import torch

    props = _hip.device_info(0)
    _hip.preload(0, _hip.SERVING)
    rng = torch.Generator().manual_seed(83)
    with torch.cuda.device(0), torch.cuda.stream(torch.cuda.Stream(device=0)):
        result = {
            "arch": _hip.ARCH,
            "name": props.name,
            "warp_size": props.warp_size,
            "torch": str(torch.__version__),
            "hip": torch.version.hip,
            "source": _hip.fingerprint(_hip.serving_sources()),
            "images": {name: _hip._digest(_hip._image(name)) for name in _hip.SERVING},
            "bf16": linear(),
            "relative_l2": {
                f"{kind}_{dim}": _verify_case(getattr(torch, kind), dim, rng)
                for kind in ("bfloat16", "float16")
                for dim in (64, 128)
            },
        }
    return result
