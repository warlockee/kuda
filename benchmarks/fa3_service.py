"""Collect and check worker traces, prefix hits and resident vLLM timing.

The raw service stdout can contain machine paths. Extract one structured
record per invocation. No logs or weights are copied into the result.
"""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median

if __package__:
    from . import awq_demo as awq
    from . import verify_serving as serving
    from ._records import write_record
    from .verify_targets import CURRENT, ROOT, read, require, sha
else:
    import awq_demo as awq
    import verify_serving as serving
    from _records import write_record
    from verify_targets import CURRENT, ROOT, read, require, sha

ORDER = ("prior1", "fa3a", "fa3b", "prior2")
SOURCES = (
    "benchmarks/vllm_decode.py",
    "integration/check_prefix.py",
    "integration/check_server.py",
    "src/kuda/paged.py",
    "src/kuda/vllm_backend.py",
    "src/kuda/serve.py",
)
TARGETS = ((70, "NVIDIA TITAN V"), (75, "NVIDIA GeForce RTX 2080"))


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def marker(path, prefix):
    records = [
        json.loads(s[len(prefix) :])
        for s in path.read_text(encoding="utf-8").splitlines()
        if s.startswith(prefix)
    ]
    require(len(records) == 1, "Expected one structured record in " + path.name)
    return records[0]


def images(arch, cache=None):
    stamps = read(CURRENT / "nvcc.json")
    modules = stamps["targets"][f"sm_{arch}"]["modules"]
    expected = {m: modules[m]["sha256"] for m in ("attention", "fa3", "quant")}
    if cache:
        for key, value in expected.items():
            path = cache / f"{key}.{stamps['sources'][key]}.sm_{arch}.cubin"
            require(checksum(path) == value, "Unexpected CUDA image")
    return expected


def collect(args):
    awq.check_files(args.awq)
    require(args.prefix.name == "Qwen2.5-0.5B-Instruct", "Expected prefix fixture")
    files = ["config.json", "tokenizer.json", "model.safetensors"]
    return {
        "awq_revision": awq.REVISION,
        "awq_sha256": awq.FILES,
        "prefix_model": args.prefix.name,
        "prefix_sha256": {n: checksum(args.prefix / n) for n in files},
        "sources": {key: checksum(ROOT.parent / key) for key in SOURCES},
        "nvcc": {str(sm): images(sm, args.cache) for sm, _ in TARGETS},
        "http": [
            marker(args.folder / (name + ".log"), "KUDA_HTTP ") for name in ("http", "http-prefix")
        ],
        "prefix": [marker(args.folder / f"prefix-{idx}.log", "KUDA_PREFIX ") for idx in range(2)],
        "runs": {name: read(args.folder / (name + ".json")) for name in ORDER},
    }


def verify(data, show=False):
    require(data["awq_revision"] == awq.REVISION and data["awq_sha256"] == awq.FILES, "AWQ model")
    require(data["prefix_model"] == "Qwen2.5-0.5B-Instruct", "Prefix model")
    require(
        set(data["prefix_sha256"]) == {"config.json", "tokenizer.json", "model.safetensors"},
        "Prefix files",
    )
    for value in data["prefix_sha256"].values():
        sha(value)
    require(
        data["sources"] == {key: checksum(ROOT.parent / key) for key in SOURCES},
        "vLLM code changed",
    )
    require(data["nvcc"] == {str(sm): images(sm) for sm, _ in TARGETS}, "vLLM images changed")
    require(len(data["http"]) == 2 and len(data["prefix"]) == 2, "Service coverage")
    for enabled, row in zip((False, True), data["http"], strict=True):
        require(
            row["prefix_cache"] is enabled and row["dtype"] == "half" and row["eager"] is False,
            "HTTP settings",
        )
        require(
            row["answers"] == ["Paris"] * 4 and row["stream"] == [False, True, True, False],
            "HTTP answers",
        )
        require(
            row["traces"]
            == ["paged_prefill executed", "paged_fa3_decode executed", "awq projection executed"],
            "Worker paths",
        )
    for (sm, gpu), row in zip(TARGETS, data["prefix"], strict=True):
        require(row["gpu"] == gpu and row["sm"] == list(divmod(sm, 10)), "Prefix GPU")
        require(
            (row["torch"], row["cuda"], row["vllm"]) == ("2.10.0+cu128", "12.8", "0.19.1"),
            "Prefix environment",
        )
        require(
            row["dtype"] == "half"
            and row["chunk"] == 32
            and row["attention"] == ["fa3_decode", "prefill"],
            "Prefix route",
        )
        require(
            row["cold"] == row["warm"] and len(row["cold"]) == 4 and all(row["cold"]),
            "Prefix reuse changed tokens",
        )
        require(
            len(row["prompt_length"]) == len(row["cached_tokens"]) == len(row["answers"]) == 4,
            "Request coverage",
        )
        for n, hits, answer, city in zip(
            row["prompt_length"],
            row["cached_tokens"],
            row["answers"],
            ("Paris", "Tokyo", "Paris", "Rome"),
            strict=True,
        ):
            require(
                n > 128 and n - 64 <= hits <= n and city.casefold() in answer.casefold(),
                "Prefix answer",
            )
        if show:
            print(gpu, "cached tokens", row["cached_tokens"])
    require(tuple(data["runs"]) == ORDER, "Session order")
    for name, r in data["runs"].items():
        require("unsupported" not in r, "Missing scheduled run")
        serving.validate_run(r, "official", "awq", "full", fa3=name.startswith("fa3"), reps=7)
    for case, (lengths, _) in serving.CASES.items():
        for flag in (False, True):
            rows = [
                s
                for name, run in data["runs"].items()
                if name.startswith("fa3") == flag
                for s in run["runs"][case]["rows"]
                if s["iteration"] >= 0
            ]
            require(len(rows) == 14, "Session samples")
            if show:
                t = median(s["wall_ms"] for s in rows)
                print(
                    case,
                    "fa3" if flag else "prior",
                    round(t, 2),
                    "ms",
                    round(sum(lengths) * 1000 / t, 2),
                    "tok/s",
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("awq", type=Path)
    p.add_argument("prefix", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    data = collect(args)
    verify(data, show=True)
    write_record(args.output, data)
