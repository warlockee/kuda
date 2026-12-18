"""Reduce a rocprofv3 kernel trace to KUDA symbol counts. No host or process fields."""

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

if __package__:
    from ._records import write_record
else:
    from _records import write_record

ALLOWED = re.compile(
    r"(swiglu|swiglu_grad|norm_fused|norm_registers|rope_prefill|merge_decode|"
    r"(?:pack|unpack|gather|gguf|block_decode|decode|split_decode)_\d+|"
    r"(?:mv|wmma)_\d+_\d+)"
)


def counts(path):
    names = Counter()
    for row in csv.DictReader(path.read_text(encoding="utf-8").splitlines()):
        name = row["Kernel_Name"].partition("(")[0]
        if row["Kind"] == "KERNEL_DISPATCH" and ALLOWED.fullmatch(name):
            names[name] += 1
    return dict(sorted(names.items()))


def validate(data, probe):
    if data["source"] != probe["source"] or data["images"] != probe["images"]:
        raise ValueError("Profiler and probe images differ")
    seen = data["counts"]
    if not all(ALLOWED.fullmatch(k) and type(v) is int and v > 0 for k, v in seen.items()):
        raise ValueError("Invalid kernel counts")
    required = {
        "swiglu",
        "swiglu_grad",
        "norm_registers",
        "norm_fused",
        "merge_decode",
        "rope_prefill",
    }
    for d in (32, 64, 80, 96, 128):
        required.update(f"{op}_{d}" for op in ("decode", "block_decode", "split_decode"))
    for fmt in (4, 5, 6, 8):
        required.update(f"{op}_{fmt}" for op in ("pack", "unpack", "gather"))
        required.update(f"mv_{fmt}_{n}" for n in range(1, 5))
    for fmt in (4, 5, 6, 8, 41, 42, 52, 61, 62):
        required.update(f"wmma_{fmt}_{n}" for n in (64, 128))
        if fmt != 6:
            required.update((f"gguf_{fmt}", f"unpack_{fmt}", f"mv_{fmt}_1"))
    missing = required - seen.keys()
    if missing:
        raise ValueError(f"Missing kernel dispatches {sorted(missing)}")
    return len(seen), sum(seen.values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("check", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    probe = json.loads(args.check.read_bytes())
    data = {"source": probe["source"], "images": probe["images"], "counts": counts(args.csv)}
    unique, total = validate(data, probe)
    write_record(args.output, data)
    print(f"Observed {unique} named KUDA kernels over {total} dispatches.")
