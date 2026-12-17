"""CUDA-event microbenchmarks. Matrix bytes include packed codes and coefficients."""

import argparse
import gc
import json
import statistics

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from kuda.attention import flash_attention
from kuda.gguf import repack
from kuda.quant import PackedWeight, quantize


def timed(fn, *, repeats, loops):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            fn()
        stream.synchronize()
        start = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        out = fn()
        stream.synchronize()
        peak = torch.cuda.max_memory_allocated() - start
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            for _ in range(loops):
                fn()
        graph.replay()
        t0, t1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        times = []
        for _ in range(repeats):
            t0.record()
            graph.replay()
            t1.record()
            t1.synchronize()
            times.append(t0.elapsed_time(t1) * 1000 / loops)
    torch.cuda.current_stream().wait_stream(stream)
    q1, median, q3 = statistics.quantiles(times, n=4, method="inclusive")
    return {
        "us": round(median, 4),
        "p25_us": round(q1, 4),
        "p75_us": round(q3, 4),
        "incremental_peak_mib": round(peak / 2**20, 3),
        "launches_per_graph": loops,
    }, out


def weight(n, k, kind):
    if isinstance(kind, int):
        return quantize(torch.randn(n, k, device="cuda", dtype=torch.float16) * 0.01, kind)
    width = 144 if kind == "Q4_K" else 210
    raw = torch.randint(0, 256, (n * k // 256, width), dtype=torch.uint8, device="cuda")
    if width == 144:
        raw.view(torch.float16)[:, :2].uniform_(0.00001, 0.00005)
    else:
        raw.view(torch.float16)[:, 104].uniform_(-0.00001, 0.00001)
    w = repack(raw, kind, n, k)
    return PackedWeight(w.codes, w.scales, w.format, k, kind == "Q4_K")


def projections(args):
    for n, k in ((37888, 3584), (3584, 18944)):
        for kind in (4, 6, 8, "Q4_K", "Q6_K"):
            w = weight(n, k, kind)
            for m in (1, 2, 4, 32, 128):
                x = torch.randn(m, k, device="cuda", dtype=torch.float16)
                data, y = timed(lambda w=w, x=x: w(x), repeats=args.reps, loops=20 if m <= 4 else 4)
                if not torch.isfinite(y).all():
                    raise ValueError("Nonfinite projection")
                data.update(n=n, k=k, m=m, format=str(kind), packed_bytes=w.nbytes)
                if m <= 4:
                    data.update(effective_gb_s=round(w.nbytes / data["us"] / 1000, 2))
                data.update(effective_tflops=round(2 * m * n * k / data["us"] / 1e6, 3))
                yield data
            del y
            torch.cuda.empty_cache()


def attention(args):
    for h, g, s, d, causal in (
        (12, 12, 197, 64, False),
        (12, 12, 1500, 64, False),
        (28, 4, 1024, 128, True),
        (16, 16, 2048, 64, True),
        (16, 16, 4096, 64, True),
    ):
        q, k, v = [
            torch.randn(1, count, s, d, device="cuda", dtype=torch.float16) for count in (h, g, g)
        ]

        def torch_sdpa(q=q, k=k, v=v, causal=causal, h=h, g=g):
            return F.scaled_dot_product_attention(q, k, v, is_causal=causal, enable_gqa=h != g)

        def math_sdpa():
            with sdpa_kernel(SDPBackend.MATH):
                return torch_sdpa()

        def native(q=q, k=k, v=v, causal=causal):
            return flash_attention(q, k, v, causal=causal)

        ref = math_sdpa()
        for label, fn in (("math", math_sdpa), ("torch_default", torch_sdpa), ("kuda", native)):
            info, out = timed(fn, repeats=args.reps, loops=2 if s >= 2048 else 6)
            torch.testing.assert_close(out, ref, rtol=0.005, atol=0.004)
            yield dict(
                h=h,
                g=g,
                sequence=s,
                dim=d,
                causal=causal,
                backend=label,
                max_abs_error=(out - ref).abs().max().item(),
                **info,
            )
            del out
            gc.collect()
            torch.cuda.empty_cache()
        del ref


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reps", type=int, default=11)
    args = p.parse_args()
    torch.manual_seed(176)
    report = {
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "repeats": args.reps,
        "attention": list(attention(args)),
        "projection": list(projections(args)),
    }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
