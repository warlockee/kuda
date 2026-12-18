"""Capture native PyTorch Flash SDPA, then replay the same inputs through KUDA.

The transfer format is a flat sequence of little-endian 16-bit values plus
JSON. It contains no pickle, executable code, model weights or CUDA pointers.
"""

import argparse
import hashlib
import math
import sys
from pathlib import Path

if __package__:
    from ._records import write_record
    from .verify_targets import read, require
else:
    from _records import write_record
    from verify_targets import read, require


WIDTHS = (32, 64, 80, 96, 128)
MASKS = ((127, False), (257, True))
NAMES = ("output", "dq", "dk", "dv")
TOL = {"float16": 0.003, "bfloat16": 0.02}
CASES = len(WIDTHS) * len(MASKS)
SIZE = 2 * len(TOL) * (4 + 4 + 2 + 2) * sum(WIDTHS) * sum(n for n, _ in MASKS)
FLASH = "ScaledDotProductFlashAttentionBackward0"


def inputs(n, width, dtype):
    """Unit variance from 12 byte samples per element, independent of RNG libraries."""
    import numpy as np
    import torch

    for i, heads in enumerate((4, 2, 2, 4)):
        seed = f"kuda-gqa-v1/{n}/{width}/{i}".encode()
        raw = hashlib.shake_256(seed).digest(12 * n * width * heads)
        sums = np.frombuffer(raw, np.uint8).reshape(-1, 12).sum(axis=1, dtype=np.int32)
        data = torch.from_numpy(sums - 1530).float() / 256
        yield data.reshape(1, n, heads, width).to(dtype)


def compute(data, causal, backend):
    import torch

    q, k, v, dy = (t.double() if backend == "cpu" else t.cuda() for t in data)
    for t in (q, k, v):
        t.requires_grad_()
    if backend == "cpu":
        keys, values = [t.transpose(1, 2).repeat_interleave(2, 1) for t in (k, v)]
        score = (q.transpose(1, 2) @ keys.mT) / math.sqrt(q.size(-1))
        if causal:
            score = score.masked_fill(torch.ones_like(score, dtype=torch.bool).triu(1), -math.inf)
        y = (score.softmax(-1) @ values).transpose(1, 2)
    elif backend == "native":
        from torch.nn.attention import SDPBackend, sdpa_kernel
        from torch.nn.functional import scaled_dot_product_attention

        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            z = scaled_dot_product_attention(
                *(t.transpose(1, 2) for t in (q, k, v)), is_causal=causal, enable_gqa=True
            )
            require(type(z.grad_fn).__name__ == FLASH, "Expected native PyTorch Flash SDPA")
            y = z.transpose(1, 2)
    else:
        from kuda.flash_attn_3 import flash_attn_func

        y = flash_attn_func(q, k, v, causal=causal)
    grads = torch.autograd.grad(y, (q, k, v), dy)
    return [t.detach().contiguous().cpu() for t in (y, *grads)]


def packed(t):
    import torch

    return t.view(torch.int16).numpy().tobytes()


def unpack(raw, offset, tensors):
    """Shapes are known in advance. Never interpret lengths from the remote file."""
    import torch

    decoded = []
    for t in tensors:
        require(t.element_size() == 2, "Expected FP16 or BF16")
        a = torch.frombuffer(raw, dtype=t.dtype, count=t.numel(), offset=offset)
        decoded.append(a.reshape_as(t))
        offset += 2 * t.numel()
    return decoded, offset


def compare(metrics, dtype, actual, expected):
    """Use the per-element tolerances from kuda.doctor and retain worst errors."""
    import torch

    for key, x, y in zip(NAMES, actual, expected, strict=True):
        tol = TOL[dtype] * (1 if key == "output" else 2)
        x, y = x.double(), y.double()
        torch.testing.assert_close(x, y, rtol=tol, atol=tol)
        diff = (x - y).abs()
        row = metrics.setdefault(dtype, {}).setdefault(
            key, {"count": 0, "max_abs": 0.0, "max_fraction": 0.0}
        )
        row["count"] += 1
        row["max_abs"] = max(row["max_abs"], diff.max().item())
        row["max_fraction"] = max(row["max_fraction"], (diff / (tol + tol * y.abs())).max().item())


def symbols(sm):
    prefix = "attn_bf16" if sm >= 80 else "attn_wide"
    names = set()
    for base in ("attn", prefix):
        names.add(base + "_delta")
        for d in WIDTHS:
            op = base + ("_local" if base == "attn_wide" else "")
            names.update(f"{op}{suffix}_{d}" for suffix in ("", "_dq", "_dkv"))
    return sorted(names)


def read_capture(folder):
    ref = read(folder / "reference.json")
    path = folder / "reference.bin"
    require(path.stat().st_size == SIZE, "Reference length")
    payload = bytearray(path.read_bytes())
    require(hashlib.sha256(payload).hexdigest() == ref["outputs_sha256"], "Reference digest")
    require(ref["backward"] == FLASH, "Reference backend")
    return ref, payload


def run(folder, output, index):
    import torch

    require(sys.byteorder == "little", "Little-endian host required")
    torch.set_num_threads(1)
    torch.cuda.set_device(index)
    major, minor = torch.cuda.get_device_capability()
    sm = major * 10 + minor
    row = {
        "device": torch.cuda.get_device_name(),
        "sm": sm,
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "vs_fp64": {},
    }
    if output is None:
        folder.mkdir()
        payload = bytearray()
        row["backward"] = FLASH
    else:
        from kuda import _driver as driver
        from kuda._paths import target

        ref, payload = read_capture(folder)
        row["reference_sha256"] = ref["outputs_sha256"]
        row["vs_flash"] = {}
        path = target("attention", sm)
        row["compiler"] = read(path.with_suffix(".json"))["compiler"]
        row["attention_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    offset = 0
    ins, outs = hashlib.sha256(), hashlib.sha256()
    for dtype in TOL:
        for n, causal in MASKS:
            for width in WIDTHS:
                data = list(inputs(n, width, getattr(torch, dtype)))
                for x in data:
                    ins.update(packed(x))
                expected = compute(data, causal, "cpu")
                actual = compute(data, causal, "native" if output is None else "kuda")
                compare(row["vs_fp64"], dtype, actual, expected)
                if output is not None:
                    target_values, offset = unpack(payload, offset, actual)
                    compare(row["vs_flash"], dtype, actual, target_values)
                for t in actual:
                    raw = packed(t)
                    outs.update(raw)
                    if output is None:
                        payload.extend(raw)
    row.update(inputs_sha256=ins.hexdigest(), outputs_sha256=outs.hexdigest())
    if output is None:
        require(len(payload) == SIZE, "Wrong reference size")
        with (folder / "reference.bin").open("xb") as out:
            out.write(payload)
        write_record(folder / "reference.json", row)
    else:
        require(offset == SIZE and row["inputs_sha256"] == ref["inputs_sha256"], "Inputs differ")
        with driver._lock:
            _, functions = driver._module(driver._lib(), sm, "attention")
            row["symbols"] = sorted(functions)
        require(row["symbols"] == symbols(sm), "Unexpected KUDA dispatch")
        write_record(output, row)
    print("PASS", row["device"], row["torch"], row.get("compiler", "native Flash SDPA"))
    for dtype, stats in row.get("vs_flash", row["vs_fp64"]).items():
        print(dtype, {k: r["max_abs"] for k, r in stats.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for action in ("capture", "replay"):
        p = sub.add_parser(action)
        p.add_argument("folder", type=Path)
        if action == "replay":
            p.add_argument("output", type=Path)
        p.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    run(args.folder, getattr(args, "output", None), args.device)
