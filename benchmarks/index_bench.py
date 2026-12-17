"""Check GGUF tensor locations and time metadata parsing without touching model weights."""

import argparse
import gc
import json
import statistics
import time
from pathlib import Path

import gguf

from kuda._index import ModelReader


def parse(model, reader):
    gc.collect()
    start = time.perf_counter()
    result = reader(str(model))
    elapsed = (time.perf_counter() - start) * 1000
    return result, round(elapsed, 4)


def validate(a, b):
    if a.data_offset != b.data_offset or len(a.tensors) != len(b.tensors):
        raise ValueError("GGUF layout disagreement")
    skipped = sorted(b.fields.keys() - a.fields.keys())
    if any(not k.startswith("tokenizer.ggml.") for k in skipped):
        raise ValueError("Skipped a model field")
    for name, value in a.fields.items():
        if value.contents() != b.fields[name].contents():
            raise ValueError(f"Metadata mismatch on {name}")
    for x, y in zip(a.tensors, b.tensors):
        fields = ("name", "tensor_type", "data_offset", "n_elements", "n_bytes")
        if (
            any(getattr(x, k) != getattr(y, k) for k in fields)
            or x.shape.tolist() != y.shape.tolist()
            or x.data.shape != y.data.shape
            or x.data.dtype != y.data.dtype
        ):
            raise ValueError(f"Tensor mismatch on {x.name}")
    return skipped


def compare(model, reps):
    full = []
    fast = []
    for i in range(reps):
        if i % 2 == 0:
            b, tb = parse(model, gguf.GGUFReader)
            a, ta = parse(model, ModelReader)
        else:
            a, ta = parse(model, ModelReader)
            b, tb = parse(model, gguf.GGUFReader)
        skipped = validate(a, b)
        count = len(a.tensors)
        fast.append(ta)
        full.append(tb)
        del a, b
    return {
        "model": model.name,
        "tensors": count,
        "skipped": skipped,
        "full_ms": full,
        "model_only_ms": fast,
        "full_median_ms": statistics.median(full),
        "model_only_median_ms": statistics.median(fast),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("files", nargs="+", type=Path)
    p.add_argument("--reps", type=int, default=4)
    args = p.parse_args()
    if args.reps < 1:
        p.error("Use a positive number of repetitions")
    print(json.dumps([compare(f, args.reps) for f in args.files], indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
