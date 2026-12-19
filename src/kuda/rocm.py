"""Build or qualify KUDA's experimental gfx1102 backend in a ROCm environment."""

import argparse
import json
from pathlib import Path

from . import _hip


def _check_gguf(device, compare):
    """gguf-py computes independent FP32 weights on the CPU."""
    import gguf
    import numpy as np
    import torch

    from .gguf import BLOCKS, repack

    rng = np.random.default_rng(752)
    n, k = 71, 768
    for name, (_, block, width) in BLOCKS.items():
        raw = rng.integers(0, 256, (n * k // block, width), dtype=np.uint8)
        offsets = [208] if name == "Q6_K" else [0, 2] if name in ("Q4_K", "Q5_K") else [0]
        for off in offsets:
            scales = rng.uniform(-0.0008, 0.0008, (len(raw), 1)).astype("<f2")
            raw[:, off : off + 2] = scales.view(np.uint8)
        dense = gguf.quants.dequantize(raw, getattr(gguf.GGMLQuantizationType, name))
        dense = torch.from_numpy(dense.copy()).reshape(n, k).half()
        for compact in [True, False] if name in ("Q4_K", "Q6_K") else [True]:
            w = repack(torch.from_numpy(raw).to(device), name, n, k, compact=compact)
            compare(f"gguf_unpack_{w.format}", w.dequantize(), dense, exact=True)
            for rows in (1, 35, 130):
                x = torch.from_numpy(rng.normal(0, 0.015, (rows, k))).half()
                ref = (x.float() @ dense.float().T).half()
                compare(f"gguf_mm_{w.format}_{rows}", w(x.to(device)), ref)


def _check_rope(device, sample, compare):
    import torch

    from .fusion import rope_cache, rotary_table

    for dim in (64, 128):
        x = sample(2, 7, 12 * dim)
        cs = rotary_table(23, dim, device=device)
        k = torch.zeros(2, 2, 23, dim, device=device, dtype=torch.float16)
        v = torch.zeros_like(k)
        positions = [3, 16]
        pos = torch.tensor(positions, device=device, dtype=torch.int32)
        q = rope_cache(x.to(device), cs, k, v, pos)
        omega = 1e6 ** (-torch.arange(0, dim, 2).double() / dim)
        inp = x.view(2, 7, 12, dim).transpose(1, 2).float()
        qr, kr, vr = inp.split((8, 2, 2), dim=1)
        angles = (torch.tensor(positions)[:, None] + torch.arange(7)).double()[
            :, None, :, None
        ] * omega

        def rotate(t, angles=angles):
            low, high = t.chunk(2, -1)
            return torch.cat(
                (
                    low * angles.cos() - high * angles.sin(),
                    high * angles.cos() + low * angles.sin(),
                ),
                -1,
            ).half()

        compare(f"rope_q_{dim}", q, rotate(qr))
        expected_k = torch.zeros(k.shape, dtype=k.dtype)
        expected_v = torch.zeros_like(expected_k)
        for i, start in enumerate(positions):
            expected_k[i, :, start : start + 7] = rotate(kr)[i]
            expected_v[i, :, start : start + 7] = vr[i]
        compare(f"rope_k_{dim}", k, expected_k)
        compare(f"rope_v_{dim}", v, expected_v, exact=True)


def check(*, gguf=False):
    import torch

    from . import decode_attention, decode_block, pack_codes, quantize, rms_norm, swiglu
    from .gguf import repack

    props = _hip.device_info(0)
    device = torch.device("cuda", 0)
    _hip.preload(device)
    rng = torch.Generator().manual_seed(8341)
    errors = {}

    def sample(*shape):
        return torch.randn(*shape, generator=rng).half()

    def compare(key, actual, expected, *, exact=False):
        if (
            actual.device != device
            or actual.dtype != expected.dtype
            or expected.device.type != "cpu"
        ):
            raise RuntimeError(f"Wrong device or type for {key}")
        value = actual.detach().cpu()
        if not torch.isfinite(value).all():
            raise RuntimeError(f"Non-finite output for {key}")
        tol = 0 if exact else 0.002
        torch.testing.assert_close(value.float(), expected.float(), atol=tol, rtol=tol, msg=key)
        errors[key] = (value.float() - expected.float()).abs().max().item()

    stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(stream), torch.inference_mode():
        a, b = sample(5, 2049), sample(5, 2049)
        y = swiglu(a.to(device), b.to(device))
        compare("swiglu", y, (torch.nn.functional.silu(a.float()) * b.float()).half())
        for m, k in [(7, 768), (3, 3584)]:
            x, residual, weight = sample(m, k), sample(m, k), sample(k).float()
            y, z = rms_norm(x.to(device), weight.to(device), residual=residual.to(device))
            ref = (x + residual).float()
            compare(f"residual_{k}", z, ref.half(), exact=True)
            ref *= torch.rsqrt(ref.square().mean(-1, keepdim=True) + 1e-6)
            compare(f"rms_{k}", y, (ref * weight).half())

        n, k = 129, 1024
        for bits in (4, 5, 6, 8):
            width = 16 if bits == 6 else 32
            limit = 1 << (bits - 1)
            codes = torch.randint(-limit, limit, (n, k), generator=rng, dtype=torch.int8)
            s = torch.randint(1, 6, (n, k // width), generator=rng).half() / 256
            dense = (
                (codes.reshape(n, -1, width).float() * s.float().unsqueeze(-1)).reshape(n, k).half()
            )
            weight = pack_codes(codes.to(device), s.to(device), bits)
            compare(f"pack_{bits}", weight.dequantize(), dense, exact=True)
            ids = torch.tensor([n - 1, 0, 17, 17, -1, n])
            ref = torch.cat((dense[ids[:4]], torch.zeros_like(dense[:2])))
            compare(f"gather_{bits}", weight.gather(ids.to(device)), ref, exact=True)
            bias = sample(n).float() / 8
            for m in (1, 2, 3, 4, 5, 64, 65, 131):
                x = sample(m, k) / 32
                ref = x.float() @ dense.float().T + bias
                op = "mv" if m <= 4 else "wmma"
                compare(f"{op}_{bits}_{m}", weight(x.to(device), bias.to(device)), ref.half())
            values = sample(11, k) / 32
            values[0].zero_()
            groups = values.float().reshape(11, -1, width)
            scale = (
                (groups.abs().amax(-1, keepdim=True) / (limit - 1)).clamp_min(2**-24).half().float()
            )
            ref = (groups / scale).round().clamp(1 - limit, limit - 1) * scale
            quantized = quantize(values.to(device), bits, chunk=4)
            compare(
                f"quantize_{bits}", quantized.dequantize(), ref.reshape(11, k).half(), exact=True
            )

        # GGML Q4_0 stores a little-endian half scale followed by 16 low/high pairs.
        payload = torch.randint(0, 256, (23 * 3, 16), dtype=torch.uint8, generator=rng)
        raw = torch.cat(
            (torch.tensor([[0, 56]], dtype=torch.uint8).expand(len(payload), 2), payload), dim=1
        )
        dense = (
            torch.cat((payload & 15, payload >> 4), dim=1).float().sub(8).mul(0.5).reshape(23, 96)
        )
        packed = repack(raw.to(device), "Q4_0", 23, 96)
        compare("gguf_q4_0", packed.dequantize(), dense.half(), exact=True)
        for m in (11, 128):
            x = sample(m, 96) / 32
            compare(f"tail_{m}", packed(x.to(device)), (x.float() @ dense.T).half())

        # Independent FP32 GQA, with uneven prefixes, poisoned future slots and
        # an empty prefix. Include both direct and FP32 partitioned reductions.
        for d in (32, 64, 80, 96, 128):
            q = sample(3, 14, 4, d)
            keys = sample(3, 2, 257, d)
            values = sample(3, 2, 257, d)
            pos = torch.tensor([0, 253, -1], dtype=torch.int32)
            for i, start in enumerate(pos.tolist()):
                end = start + 4 if start >= 0 else 0
                keys[i, :, end:] = float("nan")
                values[i, :, end:] = float("nan")
            ref = torch.zeros_like(q)
            for i, start in enumerate(pos.tolist()[:2]):
                for j in range(4):
                    end = start + j + 1
                    kk = keys[i, :, :end].repeat_interleave(7, 0).float()
                    vv = values[i, :, :end].repeat_interleave(7, 0).float()
                    scores = q[i, :, j : j + 1].float() @ kk.transpose(1, 2)
                    ref[i, :, j : j + 1] = ((scores * d**-0.5).softmax(-1) @ vv).half()
            args = (keys.to(device), values.to(device), pos.to(device))
            compare(f"block_{d}", decode_block(q.to(device), *args), ref)
            for splits in (1, 7):
                actual = decode_attention(q[:, :, 0].to(device), *args, splits=splits)
                compare(f"decode_{d}_{splits}", actual, ref[:, :, 0])
        _check_rope(device, sample, compare)
        if gguf:
            _check_gguf(device, compare)

    with torch.cuda.stream(stream), torch.enable_grad():
        g, u, grad = (sample(2, 257) for _ in range(3))
        a, b = (x.to(device).requires_grad_() for x in (g, u))
        da, db = torch.autograd.grad(swiglu(a, b), (a, b), grad.to(device))
        ga, gb = (x.float().requires_grad_() for x in (g, u))
        ra, rb = torch.autograd.grad(torch.nn.functional.silu(ga) * gb, (ga, gb), grad.float())
        compare("swiglu_grad_gate", da, ra.half())
        compare("swiglu_grad_up", db, rb.half())
    stream.synchronize()
    return {
        "arch": _hip.ARCH,
        "name": props.name,
        "warp_size": props.warp_size,
        "memory_bytes": props.total_memory,
        "torch": str(torch.__version__),
        "hip": torch.version.hip,
        "source": _hip.fingerprint(_hip.sources()),
        "images": {name: _hip._digest(_hip._image(name)) for name in _hip.MODULES},
        "max_abs": errors,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("build", "check"))
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--serving", action="store_true", help="Select the BF16 and FA3 images")
    group.add_argument("--gguf", action="store_true", help="Also check against gguf-py on CPU")
    group.add_argument(
        "--packed-bf16", action="store_true", help="Select Q4_K and Q6_K with BF16 activations"
    )
    group.add_argument(
        "--short-decode", action="store_true", help="Select single-pass short causal page reads"
    )
    parser.add_argument("--output", type=Path, help="Also write a new JSON result file")
    args = parser.parse_args()
    if args.gguf and args.action != "check":
        parser.error("--gguf applies to check")
    if args.action == "build":
        data = _hip.build(
            serving=args.serving, packed_bf16=args.packed_bf16, short=args.short_decode
        )
    elif args.short_decode:
        from ._rocm_check import check_short

        data = check_short()
    elif args.packed_bf16:
        from ._rocm_check import check_packed

        data = check_packed()
    elif args.serving:
        from ._rocm_check import check as check_serving

        data = check_serving()
    else:
        data = check(gguf=args.gguf)
    text = json.dumps(data, indent=2, sort_keys=True, allow_nan=False)
    if args.output:
        with args.output.open("x", encoding="utf-8") as f:
            f.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
