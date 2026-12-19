"""Compare gfx1102 causal prefill on identical inputs against CPU FP64 and PyTorch."""

import argparse
import hashlib
import os
import shutil
import subprocess
from pathlib import Path
from statistics import median

from ._records import write_record

SHAPES = ((14, 2, 64), (32, 8, 128))
LENGTHS = (32, 64, 128, 256, 512, 1024)
TYPES = ("bfloat16", "float16")
METHODS = ("row", "wmma", "sdpa")
REPEATS, OPS = 9, 3


def environment():
    import torch

    from kuda import _hip

    device = _hip.device_info(0)
    _hip.preload(0, _hip.SERVING)
    return {
        "name": device.name,
        "arch": _hip.ARCH,
        "wave": device.warp_size,
        "torch": str(torch.__version__),
        "hip": torch.version.hip,
        "source": _hip.fingerprint(_hip.serving_sources()),
        "images": {m: hashlib.sha256(_hip._image(m)).hexdigest() for m in _hip.SERVING},
    }


def inspect_isa(source):
    """Count actual matrix instructions in the gfx1102 code objects, excluding labels."""
    from kuda import _hip

    isa = {}
    llvm = Path(os.environ.get("ROCM_HOME", "/opt/rocm")) / "llvm/bin/llvm-objdump"
    tool = llvm if llvm.is_file() else shutil.which("llvm-objdump")
    if not tool:
        raise RuntimeError("Set ROCM_HOME to an installation including llvm-objdump")
    for name in _hip.SERVING:
        image = _hip.cache() / source / f"{name}.hsaco"
        asm = subprocess.check_output([tool, "-d", image], text=True)
        isa[name] = {kind: asm.count("v_wmma_f32_16x16x16_" + kind) for kind in ("bf16", "f16")}
    return isa


def reference(q, k, v):
    """Sample evenly spaced query rows and include every visible key, in double on CPU."""
    import torch

    length, h, d = q.shape[1:]
    indices = torch.arange(32) * (length - 1) // 31
    g = k.size(2)
    a = q[0, indices].double().transpose(0, 1).reshape(g, h // g, 32, d)
    b, c = (x[0].double().transpose(0, 1).unsqueeze(1) for x in (k, v))
    scores = (a @ b.transpose(-2, -1)) * d**-0.5
    scores.masked_fill_(torch.arange(length) > indices[:, None], -torch.inf)
    return indices, (scores.softmax(-1) @ c).reshape(h, 32, d).transpose(0, 1)


def capture(fn):
    import torch

    for _ in range(3):
        fn()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        for _ in range(OPS):
            result = fn()
    graph.replay()
    torch.cuda.synchronize()
    return graph, result


def measure(dtype, h, g, d, length):
    import torch
    import torch.nn.functional as F

    from kuda import _fa3
    from kuda.flash_attn_3 import flash_attn_func

    rng = torch.Generator().manual_seed(318)
    cpu = [
        torch.randn(1, length, heads, d, generator=rng).to(getattr(torch, dtype))
        for heads in (h, g, g)
    ]
    selected, ref = reference(*cpu)
    q, k, v = (x.cuda() for x in cpu)
    opts = _fa3.options(True, (-1, -1), 0, 0.0, 1, None, False, 0)
    plan = opts.plan(q.device, 1, length, length, h, g)
    if not _fa3._rdna_eligible(q, v, None, length, opts, plan):
        raise RuntimeError("Expected the RDNA WMMA path")

    def row():
        return _fa3._rows(q, k, v, None, (None,) * 3, d**-0.5, opts, plan, False)[0]

    def wmma():
        return flash_attn_func(q, k, v, causal=True)

    def sdpa():
        return F.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            is_causal=True,
            enable_gqa=True,
        ).transpose(1, 2)

    graphs = {fn.__name__: capture(fn) for fn in (row, wmma, sdpa)}
    runs = {name: [] for name in METHODS}
    for step in range(REPEATS + 3):
        # Rotate first/last position uniformly. GPU events cover replay only.
        start = step % len(METHODS)
        for name in METHODS[start:] + METHODS[:start]:
            a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            a.record()
            graphs[name][0].replay()
            b.record()
            b.synchronize()
            if step >= 3:
                runs[name].append(round(a.elapsed_time(b) * 1e6 / OPS))
    errors = {}
    for name, (_, result) in graphs.items():
        if not torch.isfinite(result).all().item():
            raise ValueError("Non-finite attention output")
        diff = result[0].cpu()[selected].double() - ref
        errors[name] = (diff.norm() / ref.norm()).item()
    print(dtype, h, d, length, *(round(median(t) / 1e6, 5) for t in runs.values()), flush=True)
    return {
        "dtype": dtype,
        "heads": h,
        "kv_heads": g,
        "dim": d,
        "tokens": length,
        "ns": runs,
        "relative_l2": errors,
    }


def main():
    import torch

    from kuda._rocm_check import linear

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    torch.set_num_threads(2)
    with (
        torch.inference_mode(),
        torch.cuda.device(0),
        torch.cuda.stream(torch.cuda.Stream(device=0)),
    ):
        info = environment()
        record = {
            "device": info,
            "isa": inspect_isa(info["source"]),
            "bf16": linear(),
            "experimental_aotriton": os.getenv("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"),
            "replays": REPEATS,
            "ops": OPS,
            "cases": [
                measure(kind, *shape, length)
                for kind in TYPES
                for shape in SHAPES
                for length in LENGTHS
            ],
        }
    write_record(args.output, record)


if __name__ == "__main__":
    main()
