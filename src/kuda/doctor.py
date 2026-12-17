"""Run a numerical acceptance check on real CUDA hardware using installed KUDA."""

import argparse
import json

from ._arch import AMPERE, SUPPORTED, parse_archs


def check_device(index):
    import torch

    from . import cache_write, flash_attention, paged_attention, preload, quantize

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
        for dtype in [torch.float16] + ([torch.bfloat16] if sm in AMPERE else []):
            q = rand(1, 4, 17, 64, dtype=dtype).requires_grad_()
            k, v = [rand(1, 2, 21, 64, dtype=dtype).requires_grad_() for _ in range(2)]
            scores = q.float() @ k.float().repeat_interleave(2, dim=1).mT / 8
            mask = torch.ones((17, 21), dtype=torch.bool, device=device).triu(5)
            expected = scores.masked_fill(mask, -torch.inf).softmax(
                -1
            ) @ v.float().repeat_interleave(2, dim=1)
            out = flash_attention(q, k, v, causal=True, offset=4)
            tol = 0.003 if dtype == torch.float16 else 0.02
            torch.testing.assert_close(out.float(), expected, atol=tol, rtol=tol)
            grad = rand(*out.shape, dtype=dtype)
            got = torch.autograd.grad(out, (q, k, v), grad)
            wanted = torch.autograd.grad(expected, (q, k, v), grad.float())
            for result, ref in zip(got, wanted):
                torch.testing.assert_close(result, ref, atol=2 * tol, rtol=2 * tol)
            with torch.inference_mode():
                # A 21-token context crosses a non-contiguous page boundary.
                kc, vc = torch.zeros(2, 3, 16, 2, 64, dtype=dtype, device=device).unbind()
                table = torch.tensor([[2, 0]], dtype=torch.int32, device=device)
                slots = torch.arange(21, device=device)
                slots = slots + (slots < 16) * 32 - (slots >= 16) * 16
                cache_write(k[0].transpose(0, 1), v[0].transpose(0, 1), kc, vc, slots)
                for n in (17, 1):
                    result = paged_attention(
                        q[0, :, -n:].transpose(0, 1),
                        kc,
                        vc,
                        table,
                        torch.tensor([0, n], device=device, dtype=torch.int32),
                        torch.tensor([21], device=device, dtype=torch.int32),
                    )
                    torch.testing.assert_close(
                        result.transpose(0, 1).float(), expected[0, :, -n:], atol=tol, rtol=tol
                    )
                report["attention"][str(dtype)] = "dense, backward, paged prefill and decode passed"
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
                "devices": [check_device(i) for i in indices],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
