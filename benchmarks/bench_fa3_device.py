"""Time repeated attention calls within one CUDA graph on a single GPU.

The primary benchmark measures ordinary calls and individually submitted
graphs. Here capture a chain between external event-record nodes to exclude
gaps between host submissions. Reusing inputs favors cached reads.
"""

import argparse
import math
import random
from pathlib import Path
from statistics import median

import torch

if __package__:
    from . import bench_fa3 as bench
    from . import fa3_replay as reference
    from ._records import write_record
else:
    import bench_fa3 as bench
    import fa3_replay as reference
    from _records import write_record

ROUNDS = 11
LENGTH = 16


def chain(fn):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    first, last = (torch.cuda.Event(enable_timing=True, external=True) for _ in range(2))
    with torch.cuda.stream(stream):
        for _ in range(3):
            expected = fn()
        first.record()
        last.record()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        first.record()
        for _ in range(LENGTH):
            output = fn()
        last.record()
    torch.cuda.current_stream().wait_stream(stream)
    graph.replay()
    torch.testing.assert_close(output, expected, atol=0, rtol=0)

    def measure():
        graph.replay()
        torch.cuda.current_stream().synchronize()
        us = 1000 * first.elapsed_time(last) / LENGTH
        if not math.isfinite(us) or us <= 0:
            raise ValueError("Expected timed CUDA event nodes in the captured graph")
        return round(us, 4)

    # Retain the output for the lifetime of its CUDA graph.
    return measure, output


def interleave(funcs):
    chains = {key: chain(fn) for key, fn in funcs.items()}
    readings = {key: [] for key in funcs}
    rng = random.Random(934)
    for step in range(-2, ROUNDS):
        order = list(chains)
        rng.shuffle(order)
        for key in order:
            us = chains[key][0]()
            if step >= 0:
                readings[key].append(us)
    return readings


@torch.inference_mode()
def main(output, with_upstream):
    data = {
        "sm": int("".join(map(str, torch.cuda.get_device_capability()))),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(),
        "suite_sha256": reference.sha(Path(__file__).read_bytes()),
        "fixtures_sha256": reference.sha(Path(bench.__file__).read_bytes()),
        "images": reference.images(),
        "rounds": ROUNDS,
        "length": LENGTH,
        "results": [],
    }
    upstream = None
    if with_upstream:
        upstream, source = reference.upstream()
        data.update(source)
    for shape in bench.SHAPES:
        if shape[0] == "cache":
            # A dynamic tensor length requires a host check, so it cannot be captured.
            continue
        funcs, digest, size, kernel, selected = bench.functions(shape, upstream)
        errors = bench.check(funcs)
        times = interleave(funcs)
        data["results"].append(
            {
                "shape": shape,
                "input_bytes": size,
                "input_sha256": digest,
                "kernel": kernel,
                "auto": selected,
                "max_abs_vs_kuda": errors,
                "inside_us": times,
            }
        )
        print(shape, {k: round(median(v), 3) for k, v in times.items()}, flush=True)
    write_record(output, data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--upstream", action="store_true")
    args = parser.parse_args()
    main(args.output, args.upstream)
