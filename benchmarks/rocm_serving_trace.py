"""Summarize one rocprofv3 kernel trace directory without host or process metadata."""

import argparse
import csv
import json
import re
from pathlib import Path

from ._records import write_record

SYMBOLS = re.compile(
    r"bf_(?:round|widen|norm|swiglu|linear_fp32)|cache_write|fa3_page_lengths|"
    r"fa3_(?:grad_query|grad_kv|combine|rows)_(?:b16|f16)|"
    r"fa3_(?:rdna|short)_(?:b16|f16)_(?:64|128)|fa3_cache_(?:b16|f16)_(?:64|128)_[124]|"
    r"qbf_(?:(?:wide|gather|wmma)_[46]2|mv_[46]2_[1234]|qkv_[1234])"
)


def inspect(paths):
    kernels = {}
    for path in paths:
        with path.open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                name = row["Kernel_Name"].partition("(")[0]
                if row["Kind"] != "KERNEL_DISPATCH" or not SYMBOLS.fullmatch(name):
                    continue
                layout = {
                    "vgpr": int(row["VGPR_Count"]),
                    "scratch": int(row["Scratch_Size"]),
                }
                previous = kernels.get(name, {})
                if previous and any(previous[k] != v for k, v in layout.items()):
                    raise ValueError(f"Conflicting launch metadata for {name}")
                size = int(row["Workgroup_Size_X"])
                groups = sorted(set(previous.get("workgroups", [])) | {size})
                kernels[name] = {
                    **layout,
                    "workgroups": groups,
                    "launches": previous.get("launches", 0) + 1,
                }
    if not kernels:
        raise ValueError("No KUDA kernels found")
    return dict(sorted(kernels.items()))


def probe_counts():
    counts = {"cache_write": 4, "fa3_page_lengths": 8}
    for name in ("round", "widen", "linear_fp32", "norm", "swiglu"):
        counts["bf_" + name] = 1
    for kind in ("b16", "f16"):
        for name in ("grad_query", "grad_kv", "combine"):
            counts[f"fa3_{name}_{kind}"] = 2
        for d in (64, 128):
            counts[f"fa3_rdna_{kind}_{d}"] = 2
            counts[f"fa3_cache_{kind}_{d}_1"] = 1
    return counts


def validate(kernels, *, worker=False, short=False, packed=False):
    for name, stats in kernels.items():
        if not SYMBOLS.fullmatch(name) or set(stats) != {
            "launches",
            "vgpr",
            "scratch",
            "workgroups",
        }:
            raise ValueError("Invalid kernel metadata")
        groups = stats["workgroups"]
        if not groups or any(type(stats[k]) is not int for k in ("launches", "vgpr", "scratch")):
            raise ValueError("Invalid kernel metadata")
        if (
            stats["launches"] < 1
            or stats["vgpr"] < 1
            or stats["scratch"] < 0
            or any(type(x) is not int or x not in (32, 64, 128, 256) for x in groups)
            or groups != sorted(set(groups))
        ):
            raise ValueError("Invalid launch")
        if name.startswith(("fa3_rdna_", "bf_linear_")) and groups != [32]:
            raise ValueError("Expected one wave32 per tile")
        if name.startswith(("fa3_short_", "qbf_wmma_")) and groups != [256]:
            raise ValueError("Expected eight wave32 groups")
        if name.startswith("fa3_short_") and not short or name.startswith("qbf_") and not packed:
            raise ValueError("Unexpected optional worker kernel")
    if worker:
        dim = 128 if packed else 64
        required = {"cache_write", f"fa3_rdna_b16_{dim}", "fa3_page_lengths"}
        if packed:
            required.update(("qbf_wmma_42", "qbf_wmma_62", "qbf_qkv_1", "qbf_wide_62"))
            if not any(k.startswith("qbf_gather_") for k in kernels):
                raise ValueError("Missing packed embeddings")
        if short:
            required.add(f"fa3_short_b16_{dim}")
        if not required <= set(kernels) or (
            not short and not any(k.startswith(f"fa3_cache_b16_{dim}_") for k in kernels)
        ):
            raise ValueError("Expected BF16 prefill and decode dispatches in the worker")
    elif {k: v["launches"] for k, v in kernels.items()} != probe_counts():
        raise ValueError("Incomplete or mixed serving check")
    return sum(s["launches"] for s in kernels.values())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("record", type=Path, help="JSON produced during this profiled process")
    p.add_argument("output", type=Path)
    args = p.parse_args()
    data = json.loads(args.record.read_bytes())
    worker = data.get("engine") == "vllm"
    source = data["serving_source"] if worker else data["source"]
    image = data["fa3_image"] if worker else data["images"]["fa3"]
    kernels = inspect(args.directory.rglob("*kernel_trace.csv"))
    optional = {
        k: data[k]
        for k in ("packed_source", "packed_image", "short_source", "short_image")
        if k in data
    }
    launches = validate(
        kernels, worker=worker, short="short_image" in optional, packed="packed_image" in optional
    )
    print(f"{len(kernels)} unique symbols, {launches} dispatches")
    write_record(
        args.output,
        {"source": source, "fa3_image": image, "worker": worker, "kernels": kernels, **optional},
    )


if __name__ == "__main__":
    main()
