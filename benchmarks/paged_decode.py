"""Compare two CUDA graph schedules for a single paged attention layer.

This microbenchmark isolates attention over a populated cache. There is no
weight projection, token sampling, scheduler, cache write or server overhead.
"""

import argparse
import statistics
from pathlib import Path

import torch

from kuda import paged_attention
from kuda._arch import AMPERE
from kuda._driver import capability

if __package__:
    from ._records import write_record
else:
    from _records import write_record


@torch.inference_mode()
def measure(batch, length, dtype, reps, loops):
    device = torch.device("cuda")
    heads, groups, width, size = 28, 4, 128, 16
    pages = (length + size - 1) // size
    gen = torch.Generator(device=device).manual_seed(1473)

    def rand(*shape):
        return torch.randn(*shape, device=device, dtype=dtype, generator=gen)

    q = rand(batch, heads, width)
    k, v = rand(2, batch * pages, size, groups, width).unbind()
    table = torch.randperm(batch * pages, dtype=torch.int32, device=device, generator=gen).view(
        batch, pages
    )
    offsets = torch.arange(batch + 1, device=device, dtype=torch.int32)
    seq = torch.full((batch,), length, device=device, dtype=torch.int32)

    def call(parts):
        return paged_attention(
            q,
            k,
            v,
            table,
            offsets,
            seq,
            max_query_len=1,
            validate=False,
            splits=parts,
        )

    def capture(parts):
        g = torch.cuda.CUDAGraph()
        for _ in range(3):
            call(parts)
        torch.cuda.synchronize()
        with torch.cuda.graph(g):
            result = call(parts)
        g.replay()
        return g, result

    a, single = capture(1)
    b, auto = capture(None)
    errors = []
    for r in range(batch):
        # Keep GQA grouped. Avoid replicating entire key/value contexts.
        key, value = [
            cache[table[r]].flatten(0, 1)[:length].transpose(0, 1).float() for cache in (k, v)
        ]
        query = q[r].reshape(groups, heads // groups, width).float()
        reference = ((query @ key.mT) / width**0.5).softmax(-1) @ value
        ref = reference.reshape(heads, width)
        tol = 0.02 if dtype == torch.bfloat16 else 0.003
        for out in (single, auto):
            err = (out[r].float() - ref).abs().max().item()
            torch.testing.assert_close(out[r].float(), ref, atol=tol, rtol=tol)
            errors.append(err)

    first = torch.cuda.Event(enable_timing=True)
    last = torch.cuda.Event(enable_timing=True)

    def sample(graph):
        first.record()
        for _ in range(loops):
            graph.replay()
        last.record()
        last.synchronize()
        return first.elapsed_time(last) * 1000 / loops

    sample(a)
    sample(b)
    steps = []
    for i in range(reps):
        order = [("single", a), ("auto", b)]
        if i % 2:
            order.reverse()
        steps.append({name: sample(graph) for name, graph in order})
    base = statistics.median(row["single"] for row in steps)
    selected = statistics.median(row["auto"] for row in steps)
    print(
        batch,
        length,
        f"single {base:.1f} us, auto {selected:.1f} us, {base / selected:.2f}x",
        flush=True,
    )
    return {
        "batch": batch,
        "tokens": length,
        "max_abs_error": max(errors),
        "median_us": {"single": base, "auto": selected},
        "samples_us": steps,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--batch", nargs="+", type=int, default=[1, 2])
    p.add_argument("--length", nargs="+", type=int, default=[128, 1024, 2048, 8192])
    p.add_argument("--reps", type=int, default=12)
    p.add_argument("--loops", type=int, default=100)
    p.add_argument("--bf16", action="store_true")
    a = p.parse_args()
    if a.output.exists() or min(*a.batch, *a.length, a.loops) < 1 or a.reps < 2 or a.reps % 2:
        p.error("Choose a new path, positive dimensions and an even repetition count")
    if a.bf16 and capability(0) not in AMPERE:
        p.error("BF16 pages require a supported Ampere GPU")
    dtype = torch.bfloat16 if a.bf16 else torch.float16
    report = {
        "gpu": torch.cuda.get_device_name(0),
        "sm": capability(0),
        "dtype": str(dtype),
        "torch": str(torch.__version__),
        "heads": 28,
        "kv_heads": 4,
        "head_size": 128,
        "page_size": 16,
        "loops": a.loops,
        "reps": a.reps,
        "cases": [measure(b, l, dtype, a.reps, a.loops) for b in a.batch for l in a.length],
    }
    write_record(a.output, report)


if __name__ == "__main__":
    main()
