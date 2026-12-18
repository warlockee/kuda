"""Time grouped decoder reads with a fixed partition count.

Run on a single visible GPU. Four distinct layers use the Qwen3-8B
head layout and head-major cache stride. Do not include cache writes,
projections, graph capture, device allocation or host token selection.
"""

import argparse
import hashlib
import math
import random
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import torch

from kuda import _fa3, _fa3_decode
from kuda._driver import capability
from kuda._fa3_decode import DecodeStep

if __package__:
    from . import fa3_replay as replay
    from ._records import write_record
else:
    import fa3_replay as replay
    from _records import write_record

SPLITS = (16, 8, 10, 12, 20, 24, 30, 32, 40, 48, 60, 64, 80, 96)
LENGTHS = (256, 2048, 8128, 40928)
LAYERS = 4
PASSES = 11
REPEATS = 3


def inputs(dtype, capacity):
    # Generate the same CPU samples on every GPU and hash the integer inputs.
    gen = torch.Generator().manual_seed(12790)
    digest = hashlib.sha256()

    def values(shape):
        raw = torch.randint(-64, 64, shape, generator=gen, dtype=torch.int8)
        digest.update(memoryview(raw.numpy()))
        return raw.to(device="cuda", dtype=torch.half).mul_(1.0 / 32)

    q = values((LAYERS, 1, 32, 128))
    kv = values((LAYERS, 2, 1, 8, capacity, 128)).to(dtype)
    return q, kv, digest.hexdigest()


def reference(q, cache, n):
    out = []
    for query, layer in zip(q, cache, strict=True):
        k, v = layer[:, :, :, :n].half().double().unbind()
        query = query.to(cache.dtype).half().double().reshape(1, 8, 4, 128)
        a = (query @ k.transpose(-1, -2)) / math.sqrt(128)
        out.append((a.softmax(-1) @ v).reshape(1, 32, 1, 128))
    return torch.cat(out)


def capture(query, cache, n, expected, count):
    session = SimpleNamespace(
        model=SimpleNamespace(cfg=SimpleNamespace(heads=32)),
        cache=cache,
        cs=torch.empty(cache.shape[4], 64, 2, device="cuda"),
        position=torch.tensor([n - 1], device="cuda", dtype=torch.int32),
        fa3_kv_splits=0 if count == 16 else count,
    )
    step = DecodeStep(session, 1, False)
    if step.plan[0] != count:
        raise ValueError("Unexpected plan")

    def calls():
        return [step.read(q, layer) for q, layer in zip(query, cache, strict=True)]

    calls()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = calls()
    graph.replay()
    y = torch.cat(outputs).double()
    tol = 0.02 if cache.dtype == _fa3.FP8 else 0.003
    torch.testing.assert_close(y, expected, atol=tol, rtol=tol)
    delta = (y - expected).abs()
    error = {"max_abs": delta.max().item(), "scaled": (delta / (1 + expected.abs())).max().item()}
    # Keep the inputs (including the active length) and outputs alive through timing.
    return (graph, outputs, step), error


def measure(query, cache, n):
    expected = reference(query, cache, n)
    graphs, checks = {}, {}
    for count in SPLITS:
        graphs[count], checks[count] = capture(query, cache, n, expected, count)
    order = list(SPLITS)
    rng = random.Random(46299)
    times = {key: [] for key in SPLITS}
    events = {key: [torch.cuda.Event(enable_timing=True) for _ in range(2)] for key in SPLITS}
    for i in range(-3, PASSES):
        rng.shuffle(order)
        for key in order:
            graph = graphs[key][0]
            a, b = events[key]
            graph.replay()
            a.record()
            for _ in range(REPEATS):
                graph.replay()
            b.record()
        torch.cuda.synchronize()
        if i >= 0:
            for key, (a, b) in events.items():
                times[key].append(round(a.elapsed_time(b) * 1000 / (REPEATS * LAYERS), 5))
    return [{"splits": key, **checks[key], "us": times[key]} for key in SPLITS]


@torch.inference_mode()
def main(output):
    if torch.cuda.device_count() != 1:
        raise ValueError("Expose exactly one GPU")
    record = {
        "sm": capability(torch.device("cuda")),
        "device": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "images": replay.images(),
        "suite_sha256": replay.sha(Path(__file__).read_bytes()),
        "adapter_sha256": replay.sha(Path(_fa3_decode.__file__).read_bytes()),
        "layers": LAYERS,
        "passes": PASSES,
        "repeats": REPEATS,
        "results": [],
    }
    with torch.cuda.stream(torch.cuda.Stream()):
        for mode, dtype in (("fp16", torch.half), ("fp8", _fa3.FP8)):
            for capacity in (8192, 40960):
                q, cache, digest = inputs(dtype, capacity)
                for n in [x for x in LENGTHS if (x < 8192) == (capacity == 8192)]:
                    rows = measure(q, cache, n)
                    record["results"].append(
                        {
                            "length": n,
                            "capacity": capacity,
                            "mode": mode,
                            "inputs_sha256": digest,
                            "measurements": rows,
                        }
                    )
                    fastest = min(rows, key=lambda r: median(r["us"]))
                    print(
                        mode,
                        n,
                        "auto",
                        round(median(rows[0]["us"]), 2),
                        "best",
                        fastest["splits"],
                        round(median(fastest["us"]), 2),
                        flush=True,
                    )
                del q, cache
    write_record(output, record)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    main(p.parse_args().output)
