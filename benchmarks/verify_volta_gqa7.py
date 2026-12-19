"""Validate TITAN V vLLM prefix-hit measurements and recompute rates on a CPU."""

import argparse
import json
import math
import re
from pathlib import Path
from statistics import median

if __package__:
    from . import volta_gqa7 as suite
    from ._records import source_inventory
else:
    import volta_gqa7 as suite
    from _records import source_inventory

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE / "results/volta-gqa7"
ORDER = ("prior-a", "fa3-a", "gqa7-a", "gqa7-b", "fa3-b", "prior-b")
PROMPTS = {
    "52": "b7068e294c02eaf2b3638c09a34e7fc016d44314d90a1ad9af68c3835acde766",
    "8128": "d69919e342faac6c1ea582d8ac528323ce6ccf0333b31310b7e305a0123a9fab",
}
GQA7_IMAGE = "f74a01975720368f2bcc2b0baa6f92a2fa1ae72331045e3e4b5e7eee105a2f7a"
BRIDGE = "146c2f3e863fc4f315fb0ca574fda7d6f44ef20ac797a61c757ef7fd9d34a9ef"
CUDA_GQA7 = "d19ad80ea596af5719bb402f762c0fc01e4cfbdd2e00cabe2703419b55f08023"


def need(ok, label):
    if not ok:
        raise ValueError(label)


def validate_row(row, batch, hits):
    need(
        row["cached"] == [hits] * batch and all(type(x) is int for x in row["cached"]),
        "Prefix hits",
    )
    need(
        row["ids"] == [suite.awq.EXPECTED] * batch
        and all(type(v) is int for seq in row["ids"] for v in seq),
        "Greedy output",
    )
    need(
        all(
            type(row[k]) is int and 0 < row[k] < 120_000_000_000
            for k in ("first_ns", "decode_ns", "wall_ns")
        )
        and row["wall_ns"] == row["decode_ns"] + row["first_ns"],
        "Invalid request time",
    )
    gpu = row["gpu_before"]
    need(
        gpu["sw_slowdown"] is False
        and gpu["hw_slowdown"] is False
        and 0 < gpu["temp_c"] < 77
        and 0 < gpu["gpu_w"] < 1000
        and 0 < gpu["sm_mhz"] < 4000,
        "Unexpected telemetry",
    )


def validate(data, mode, reverse):
    need(
        mode in suite.ROUTES and data["mode"] == mode and data["reverse"] is reverse,
        "Wrong route or order",
    )
    need(
        data["gpu"] == "NVIDIA TITAN V"
        and data["sms"] == 80
        and data["torch"] == "2.10.0+cu128"
        and data["cuda"] == "12.8"
        and data["vllm"] == "0.19.1",
        "Unexpected environment",
    )
    need(
        data["model"] == suite.awq.MODEL
        and data["revision"] == suite.awq.REVISION
        and data["prompt_sha256"] == PROMPTS,
        "Changed input",
    )
    need(
        data["config"] == suite.CONFIG
        and (source_inventory(data["sources"]) == CUDA_GQA7 or data["sources"] == suite.sources()),
        "Changed setup or source",
    )
    keys = {"attention", "fa3", "quant"}
    if mode == "gqa7":
        keys.add("fa3_gqa7")
    need(
        set(data["images"]) == keys
        and all(
            re.fullmatch("[a-f0-9]{64}", v) for v in (*data["images"].values(), data["bridge"])
        ),
        "Invalid image digest",
    )
    names = ["fa3_cache_f16_128_7", "fa3_combine_f16"] if mode == "gqa7" else []
    need(
        data["paths"] == (["decode", "prefill"] if mode == "prior" else ["fa3_decode", "prefill"])
        and data["gqa7_symbols"] == names
        and data["projections"] == ["awq"],
        "Execution trace",
    )
    cases = suite.CASES[::-1] if reverse else suite.CASES
    need([(x["tokens"], x["batch"]) for x in data["cases"]] == list(cases), "Case order")
    output = {}
    for item in data["cases"]:
        n, b = item["tokens"], item["batch"]
        validate_row(item["prime"], 1, 0)
        rows = item["rows"]
        need([r["iteration"] for r in rows] == list(range(-2, suite.TIMED)), "Iterations")
        for row in rows:
            validate_row(row, b, (n - 1) // 16 * 16)
        output[n, b] = rows[2:]
    return output


def summarize(rows, b):
    first, decode, wall = [median(r[k] for r in rows) for k in ("first_ns", "decode_ns", "wall_ns")]
    return {
        "samples": len(rows),
        "first_ms": first / 1e6,
        "wall_ms": wall / 1e6,
        "decode_tps": (suite.STEPS - 1) * 1e9 * b / decode,
        "inclusive_tps": suite.STEPS * 1e9 * b / wall,
        "min_tps": (suite.STEPS - 1) * 1e9 * b / max(r["decode_ns"] for r in rows),
        "max_tps": (suite.STEPS - 1) * 1e9 * b / min(r["decode_ns"] for r in rows),
    }


def collect(directory, *, published=False):
    expected = {name + ".json" for name in ORDER}
    need(
        {p.name for p in directory.glob("*.json")} == expected,
        "Expected six separate process records",
    )
    images = {}
    bridge = None
    inventory = CUDA_GQA7 if published else None
    rows = {(n, b, m): [] for n, b in suite.CASES for m in suite.ROUTES}
    for name in ORDER:
        path = directory / (name + ".json")
        need(path.stat().st_size < 512 * 1024, "Record too large")
        d = json.loads(path.read_bytes())
        mode, order = name.split("-")
        stats = validate(d, mode, order == "b")
        if inventory is None:
            inventory = source_inventory(d["sources"])
        need(source_inventory(d["sources"]) == inventory, "Mixed source revisions")
        if bridge is None:
            bridge = d["bridge"]
        need(bridge == d["bridge"], "Mixed driver bridges")
        for key, value in d["images"].items():
            need(images.setdefault(key, value) == value, "Mixed cubins")
        for (n, b), series in stats.items():
            rows[n, b, mode].extend(series)
    if published:
        base = json.loads((HERE / "results/fa3/vllm.json").read_bytes())["nvcc"]["70"]
        need(images == {**base, "fa3_gqa7": GQA7_IMAGE} and bridge == BRIDGE, "Published binaries")
    table = {key: summarize(samples, key[1]) for key, samples in rows.items()}
    need(
        all(v["samples"] == 10 and math.isfinite(v["decode_tps"]) for v in table.values()),
        "Coverage",
    )
    return table


def show(table):
    print("TITAN V | 10 hot trials per case | 32 output tokens per request")
    print("tokens batch path    first_ms  total_ms   decode_tok/s  inclusive_tok/s   range")
    for n, b in suite.CASES:
        for mode in suite.ROUTES:
            t = table[n, b, mode]
            print(
                f"{n:6} {b:5} {mode:6} {t['first_ms']:9.2f} {t['wall_ms']:9.2f} "
                f"{t['decode_tps']:14.2f} {t['inclusive_tps']:16.2f}   "
                f"{t['min_tps']:.2f}..{t['max_tps']:.2f}"
            )
        for mode in ("prior", "fa3"):
            a = table[n, b, mode]
            t = table[n, b, "gqa7"]
            print(
                f"  gqa7 vs {mode}, decode {(t['decode_tps'] / a['decode_tps'] - 1) * 100:+.2f}%"
                f", total time {(t['wall_ms'] / a['wall_ms'] - 1) * 100:+.2f}%"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--directory", type=Path, help="Check a full independent repeat with one consistent build"
    )
    args = parser.parse_args()
    show(collect(args.directory or ARCHIVE, published=args.directory is None))
