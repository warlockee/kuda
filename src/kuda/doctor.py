"""Run a numerical acceptance check on real CUDA hardware using installed KUDA."""

import argparse
import json

from ._arch import NATIVE_BF16, SUPPORTED, parse_archs


def attention_check(device, dtype, width, context, rand):
    import torch

    from . import cache_write, flash_attention, paged_attention

    q = rand(1, 4, 17, width, dtype=dtype).requires_grad_()
    k, v = [rand(1, 2, context, width, dtype=dtype).requires_grad_() for _ in range(2)]
    scores = q.float() @ k.float().repeat_interleave(2, dim=1).mT / width**0.5
    offset = context - 17
    mask = torch.ones((17, context), dtype=torch.bool, device=device).triu(offset + 1)
    expected = scores.masked_fill(mask, -torch.inf).softmax(-1) @ v.float().repeat_interleave(
        2, dim=1
    )
    out = flash_attention(q, k, v, causal=True, offset=offset)
    tol = 0.003 if dtype == torch.float16 else 0.02
    errors = {}

    def compare(name, result, ref, factor=1):
        torch.testing.assert_close(
            result.float(), ref.float(), atol=tol * factor, rtol=tol * factor
        )
        errors[name] = (result.float() - ref.float()).detach().abs().max().item()

    compare("dense", out, expected)
    grad = rand(*out.shape, dtype=dtype)
    got = torch.autograd.grad(out, (q, k, v), grad)
    wanted = torch.autograd.grad(expected, (q, k, v), grad.float())
    for key, result, ref in zip(("dq", "dk", "dv"), got, wanted):
        compare(key, result, ref, 2)

    with torch.inference_mode():
        # Invert the physical page order, including a partial final page.
        pages = (context + 15) // 16
        kc, vc = torch.zeros(2, pages, 16, 2, width, dtype=dtype, device=device).unbind()
        table = torch.arange(pages - 1, -1, -1, dtype=torch.int32, device=device)[None]
        indices = torch.arange(context, device=device)
        slots = table[0, indices // 16].long() * 16 + indices % 16
        cache_write(k[0].transpose(0, 1), v[0].transpose(0, 1), kc, vc, slots)
        for n in (17, 1):
            result = paged_attention(
                q[0, :, -n:].transpose(0, 1),
                kc,
                vc,
                table,
                torch.tensor([0, n], device=device, dtype=torch.int32),
                torch.tensor([context], device=device, dtype=torch.int32),
                max_query_len=n,
            )
            compare(
                "paged_prefill" if n == 17 else "paged_decode",
                result.transpose(0, 1),
                expected[0, :, -n:],
            )
    return {"width": width, "kv_tokens": context, "max_abs_error": errors}


def check_device(index, full=False):
    import torch

    from . import preload, quantize
    from .attention import DIMS

    device = torch.device("cuda", index)
    major, minor = torch.cuda.get_device_capability(device)
    sm = major * 10 + minor
    if sm not in SUPPORTED:
        raise ValueError(f"Unsupported GPU sm_{sm}")
    report = {
        "index": index,
        "name": torch.cuda.get_device_name(index),
        "sm": sm,
        "attention": {},
        "linear": {},
    }
    with torch.cuda.device(device):
        generator = torch.Generator(device=device).manual_seed(417)

        def rand(*shape, dtype=torch.float16):
            return torch.randn(*shape, dtype=dtype, device=device, generator=generator)

        # Exercise an actual torch CUDA kernel before attempting to load KUDA.
        probe = rand(32).sum().item()
        if not -100 < probe < 100:
            raise RuntimeError("Invalid result from PyTorch CUDA")
        preload(device)
        for dtype in [torch.float16] + ([torch.bfloat16] if sm in NATIVE_BF16 else []):
            report["attention"][str(dtype)] = [
                attention_check(device, dtype, width, context, rand)
                for width in (DIMS if full else [64])
                for context in ([21, 1027] if full else [21])
            ]
        for bits in (4, 6, 8):
            packed = quantize(rand(128, 256) * 0.025, bits)
            x = rand(7, 256)
            reference = x.float() @ packed.dequantize().float().T
            for n in (1, 7):
                torch.testing.assert_close(
                    packed(x[:n]).float(), reference[:n], atol=0.003, rtol=0.004
                )
            report["linear"][f"W{bits}A16"] = "decode and prefill passed"
        torch.cuda.synchronize(device)
    return report


def main():
    import torch

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--require", default="all", help="Only test matching GPUs. Fail if none match.")
    p.add_argument(
        "--full", action="store_true", help="All five attention widths, short and split contexts"
    )
    args = p.parse_args()
    try:
        accepted = parse_archs(args.require)
    except ValueError as exc:
        p.error(str(exc))
    indices = []
    for i in range(torch.cuda.device_count()):
        a, b = torch.cuda.get_device_capability(i)
        if a * 10 + b in accepted:
            indices.append(i)
    if not indices:
        p.error(f"No visible CUDA device matching {accepted}. Offline builds do not count.")
    print(
        json.dumps(
            {
                "torch": str(torch.__version__),
                "cuda": torch.version.cuda,
                "torch_archs": torch.cuda.get_arch_list(),
                "devices": [check_device(i, args.full) for i in indices],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
