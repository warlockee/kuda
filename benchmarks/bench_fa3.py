"""Matched, interleaved FA3 attention measurements on one idle GPU.

Eager times include a host synchronization per block of calls. Graph times
use CUDA events over pre-captured invocations. Dynamic cache lengths are
checked on the host. Static lengths also support graph replay.
"""

import argparse
import random
import statistics
import time
from pathlib import Path

import torch

from kuda import _fa3, flash_attn, flash_attn_3, flash_attn_auto

if __package__:
    from . import fa3_replay as reference
    from ._records import write_record
else:
    import fa3_replay as reference
    from _records import write_record

# (operation, dtype, sequence, query heads, KV heads, QK width, V width)
# Model-like shapes isolate attention. No model weights enter the benchmark.
SHAPES = (
    ("causal", "float16", 128, 8, 2, 64, 64),
    ("causal", "float16", 1024, 8, 2, 64, 64),
    ("causal", "float16", 1024, 8, 2, 128, 128),
    ("causal", "float16", 1024, 32, 8, 128, 128),
    ("causal", "float16", 2048, 8, 2, 128, 128),
    ("full", "float16", 1500, 12, 12, 64, 64),
    ("causal", "bfloat16", 1024, 8, 2, 64, 64),
    ("causal", "bfloat16", 1024, 8, 2, 128, 128),
    ("causal", "float8_e4m3fn", 1024, 8, 2, 64, 64),
    ("causal", "float8_e4m3fn", 1024, 8, 2, 128, 128),
    ("qv", "float16", 1024, 8, 2, 64, 256),
    ("qv", "float16", 1024, 8, 2, 64, 512),
    ("cache", "float16", 2048, 32, 8, 128, 128),
    ("cache-static", "float16", 512, 32, 8, 128, 128),
    ("cache-static", "float16", 2048, 32, 8, 128, 128),
    ("cache-static", "bfloat16", 2048, 32, 8, 128, 128),
    ("cache-static", "float8_e4m3fn", 512, 32, 8, 128, 128),
    ("cache-static", "float8_e4m3fn", 2048, 32, 8, 128, 128),
    ("cache-verify", "float16", 2048, 32, 8, 128, 128),
    ("cache-verify", "float8_e4m3fn", 2048, 32, 8, 128, 128),
)


def cache_functions(op, q, k, v, upstream):
    _, m, h, d = q.shape
    n, g = k.shape[1:3]
    lengths = torch.tensor([n], device="cuda", dtype=torch.int32) if op == "cache" else n
    kwargs = {"cache_seqlens": lengths, "causal": True}
    opts = _fa3.options(True, (-1, -1), 0, 0.0, 0, None, False, 0)
    plan = opts.cache_plan(q.device, 1, m, n, h, g, d, d)
    group = _fa3._cache_group(q, k, v, None, 1, m, plan)
    kernel = f"fa3_cache_{_fa3._TAG[q.dtype]}_{d}_{group}"
    funcs = {"kuda": lambda: flash_attn_3.flash_attn_with_kvcache(q, k, v, **kwargs)}
    if q.dtype == _fa3.FP8:
        # Original scalar FP8 path and scheduler. Give the control prebuilt
        # page metadata to isolate the cost of attention and the final merge.
        prev = opts.plan(q.device, 1, m, n, h, g)
        table, starts, ends = (
            torch.tensor(x, device="cuda", dtype=torch.int32) for x in ([[0]], [0, m], [n])
        )
        pages = (table, starts, ends, None, m)
        x = q.view(m, h, d)
        funcs["rows"] = lambda: _fa3._rows(
            x, k, v, None, (None,) * 3, d**-0.5, opts, prev, False, pages
        )[0]
        half = tuple(t.half() for t in (q, k, v))
        funcs["fp16"] = lambda: flash_attn_3.flash_attn_with_kvcache(*half, **kwargs)
    else:
        funcs["previous"] = lambda: flash_attn._cache_attention(q, k, v, **kwargs)
        if upstream is not None:
            funcs["upstream"] = lambda: upstream.flash_attn_with_kvcache(q, k, v, **kwargs)
    return funcs, kernel


def functions(shape, upstream):
    op, tag, n, h, g, d, dv = shape
    m = (4 if op == "cache-verify" else 1) if op.startswith("cache") else n
    dtype = getattr(torch, tag)
    seed = f"kuda-attn-v1/{op.removesuffix('-static')}/{n}/{h}/{g}/{d}/{dv}"
    args = [(1, m, h, d), (1, n, g, d), (1, n, g, dv)]
    if op == "qv":
        args.append((1, m, h, dv))
    cpu = [reference.tensor(f"{seed}/{i}", s, dtype) for i, s in enumerate(args)]
    digest = reference.sha(b"".join(map(reference.raw, cpu)))
    x = [t.cuda() for t in cpu]
    q, k, v = x[:3]
    qv = x[3] if op == "qv" else None
    causal = op != "full"
    if op.startswith("cache"):
        funcs, kernel = cache_functions(op, q, k, v, upstream)
        return funcs, digest, sum(t.nbytes for t in x), kernel, "kuda"

    funcs = {"kuda": lambda: flash_attn_3.flash_attn_func(q, k, v, qv=qv, causal=causal)}
    opts = _fa3.options(causal, (-1, -1), 0, 0.0, 1, None, False, 0)
    plan = opts.plan(q.device, 1, m, n, h, g)
    kernel = _fa3._tile_name(q, k, v, qv, opts, plan)
    scale = (d + (dv if qv is not None else 0)) ** -0.5
    no_scales = (None,) * 3
    if op == "qv" or dtype == _fa3.FP8:
        funcs["rows"] = lambda: _fa3._rows(q, k, v, qv, no_scales, scale, opts, plan, False)[0]
        if dtype == _fa3.FP8:
            # Same exact E4M3FN values with a 16-bit representation, expanded before timing.
            half = tuple(t.half() for t in x)
            funcs["fp16"] = lambda: flash_attn_3.flash_attn_func(*half, causal=causal)
    else:
        # The previous FA3 adapter called this same BSHD helper.
        funcs["previous"] = lambda: flash_attn._dense(q, k, v, None, causal, False)
        if upstream is not None:
            funcs["upstream"] = lambda: upstream.flash_attn_func(q, k, v, causal=causal)

    if op != "qv" and dtype != torch.bfloat16 and (n, h) == (1024, 8):
        for mode in ("plain", "prefetch", "double"):
            symbol = f"fa3_{mode}_{_fa3._TAG[dtype]}_{d}"
            funcs[mode] = lambda name=symbol: _fa3._tiles(
                name, q, k, v, None, no_scales, scale, opts, plan, False
            )[0]
    selected = flash_attn_auto.backend_for(q, k, v, qv=qv, causal=causal)
    if selected in funcs:
        via_auto = flash_attn_auto.flash_attn_func(q, k, v, qv=qv, causal=causal)
        torch.testing.assert_close(via_auto, funcs[selected](), atol=0, rtol=0)
    return funcs, digest, sum(t.nbytes for t in x), kernel or "attention-bf16", selected


def check(functions):
    outputs = {k: f() for k, f in functions.items()}
    ref = outputs["kuda"]
    if not torch.isfinite(ref).all():
        raise ValueError("Nonfinite KUDA output")
    errors = {}
    for name, result in outputs.items():
        if result.shape != ref.shape or (name != "fp16" and result.dtype != ref.dtype):
            raise ValueError(f"Result shape or dtype mismatch in {name}")
        tol = 0.003 if ref.dtype == torch.float16 else 0.02
        torch.testing.assert_close(result.float(), ref.float(), atol=tol, rtol=tol)
        errors[name] = (result.float() - ref.float()).abs().amax().item()
    return errors


def capture(fn):
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            fn()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=side):
        stored = fn()
    torch.cuda.current_stream().wait_stream(side)
    graph.replay()
    torch.testing.assert_close(stored, fn(), atol=0, rtol=0)
    return graph, stored


def run_block(fn, steps, events):
    if events is None:
        start = time.perf_counter_ns()
        for _ in range(steps):
            fn()
        torch.cuda.synchronize()
        return (time.perf_counter_ns() - start) / (1000 * steps)
    a, b = events
    a.record()
    for _ in range(steps):
        fn()
    b.record()
    b.synchronize()
    return 1000 * a.elapsed_time(b) / steps


def measure(funcs, steps, rounds, graph):
    rng = random.Random(717)
    calls = funcs
    if graph:
        captured = {name: capture(fn) for name, fn in funcs.items()}
        calls = {name: pair[0].replay for name, pair in captured.items()}
    events = (
        (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        if graph
        else None
    )
    readings = {name: [] for name in funcs}
    for fn in calls.values():
        for _ in range(3):
            fn()
    torch.cuda.synchronize()
    for _ in range(rounds):
        order = list(calls)
        rng.shuffle(order)
        for name in order:
            elapsed = run_block(calls[name], steps, events)
            if elapsed <= 0:
                raise ValueError("Invalid timer")
            readings[name].append(round(elapsed, 4))
    return readings


@torch.inference_mode()
def main(output, with_upstream, rounds, steps):
    if min(rounds, steps) < 1:
        raise ValueError("Use positive round and step counts")
    sm = int("".join(map(str, torch.cuda.get_device_capability())))
    data = {
        "sm": sm,
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(),
        "suite_sha256": reference.sha(Path(__file__).read_bytes()),
        "images": reference.images(),
        "rounds": rounds,
        "steps": steps,
        "results": [],
    }
    upstream = None
    if with_upstream:
        upstream, source = reference.upstream()
        data.update(source)
    for shape in SHAPES:
        funcs, digest, size, kernel, selected = functions(shape, upstream)
        item = {
            "shape": shape,
            "input_bytes": size,
            "input_sha256": digest,
            "kernel": kernel,
            "auto": selected,
            "max_abs_vs_kuda": check(funcs),
        }
        for mode in ["eager_us"] if shape[0] == "cache" else ["graph_us", "eager_us"]:
            values = measure(funcs, steps, rounds, mode == "graph_us")
            item[mode] = values
            print(
                shape,
                mode,
                {k: round(statistics.median(v), 2) for k, v in values.items()},
                flush=True,
            )
        data["results"].append(item)
        del funcs
    write_record(output, data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--upstream", action="store_true")
    parser.add_argument("--rounds", type=int, default=11)
    parser.add_argument("--steps", type=int, default=5)
    args = parser.parse_args()
    main(args.output, args.upstream, args.rounds, args.steps)
