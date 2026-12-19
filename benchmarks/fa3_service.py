"""Collect and check worker traces, prefix hits and resident vLLM timing.

The raw service stdout can contain machine paths. Extract one structured
record per invocation. No logs or weights are copied into the result.
"""

import argparse
import hashlib
import json
import re
from pathlib import Path
from statistics import median

if __package__:
    from . import awq_demo as awq
    from . import verify_serving as serving
    from ._records import source_inventory, write_record
    from .verify_targets import CURRENT, ROOT, read, require, sha
else:
    import awq_demo as awq
    import verify_serving as serving
    from _records import source_inventory, write_record
    from verify_targets import CURRENT, ROOT, read, require, sha

ORDER = ("prior1", "fa3a", "fa3b", "prior2")
ADA_ORDER = ("stock1", "prior1", "fa3a", "engine1", "engine2", "fa3b", "prior2", "stock2")
SOURCES = (
    "benchmarks/vllm_decode.py",
    "benchmarks/thermal.py",
    "integration/check_prefix.py",
    "integration/check_fa3_prefix.py",
    "benchmarks/fa3_context.py",
    "integration/check_server.py",
    "src/kuda/paged.py",
    "src/kuda/vllm_backend.py",
    "src/kuda/serve.py",
    "src/kuda/vllm_plugin.py",
)
TARGETS = ((70, "NVIDIA TITAN V"), (75, "NVIDIA GeForce RTX 2080"))
# Complete source inventory at eebf08661e52, before the HIP dispatch changes.
# Accept an entire pinned measurement or a fresh run, never a mix of both.
CUDA_SERVICE = "220d05d9d40fdb5b1cbc0714912c9036ad3d113ddf8a60944e2fec8f63212d32"


def checksum(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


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
    data = {
        "awq_revision": awq.REVISION,
        "awq_sha256": awq.FILES,
        "default": awq.classify((args.folder / "stock.log").read_text(encoding="utf-8")),
        "prefix_model": args.prefix.name,
        "prefix_sha256": {n: checksum(args.prefix / n) for n in files},
        "sources": {key: checksum(ROOT.parent / key) for key in SOURCES},
        "nvcc": {str(sm): images(sm, args.cache) for sm, _ in TARGETS},
        "http": [
            marker(args.folder / (name + ".log"), "KUDA_HTTP ") for name in ("http", "http-prefix")
        ],
        "prefix": [marker(args.folder / f"prefix-{idx}.log", "KUDA_PREFIX ") for idx in range(2)],
        "runs": {name: read(args.folder / (name + ".json")) for name in ORDER},
        "long": {
            route: marker(args.folder / ("long-" + route + ".log"), "KUDA_LONG ")
            for route in ("prior", "fa3")
        },
    }
    if args.ada:
        data["ada_runs"] = {name: read(args.ada / (name + ".json")) for name in ADA_ORDER}
        data["ada_nvcc"] = images(89, args.cache)
        data["ada_http"] = marker(args.ada / "http.log", "KUDA_HTTP ")
        data["ada_long"] = {
            route: marker(args.ada / ("long-" + route + ".log"), "KUDA_LONG ")
            for route in ("default", "fa3")
        }
        data["ada_stock_versions"] = [
            sorted(
                set(
                    re.findall(
                        r"Using FlashAttention version (\d+)\b",
                        (args.ada / name).read_text(encoding="utf-8"),
                    )
                )
            )
            for name in ("stock1.log", "stock2.log")
        ]
    return data


def verify_long(records, ada):
    """Use fixed prompt digests and expected token IDs from the paired archive."""
    require(set(records) == {"default" if ada else "prior", "fa3"}, "Missing 8K route")
    for name, row in records.items():
        expected = (
            ("NVIDIA GeForce RTX 4090", "2.14.0+cu130", "0.35.0", 0.5)
            if ada
            else ("NVIDIA TITAN V", "2.10.0+cu128", "0.19.1", 0.8)
        )
        require((row["gpu"], row["torch"], row["vllm"], row["memory"]) == expected, "8K runtime")
        custom = name != "default"
        paths = ["fa3_decode" if name == "fa3" else "decode", "prefill"]
        require(
            row["path"] == name
            and row["graph"] == "FULL_DECODE_ONLY"
            and row["quantization"] == ("kuda_awq" if custom else "auto_awq")
            and row["traces"] == (paths if custom else [])
            and row["projections"] == (["awq"] if custom else []),
            "8K route",
        )
        require(
            (row["capacity"], row["chunk"], row["page"], row["length"], row["changed"])
            == (8192, 512, 16, 8157, 2739)
            and row["prompts"]
            == [
                "6e696e2778e5122fb846910802dbbbf79eb833100ac12aaf92420ce917d22012",
                "0742f645a87d77d7895cae5ab93c5d3eda8e1ee36a9095e3eaeffd9d6f0ba1ae",
            ],
            "8K inputs",
        )
        expected_rows = [
            ("cold", 1, 0),
            ("cold", 0, 0),
            ("edit", 1, 2736),
            ("reordered", 1, 8144),
            ("reordered", 0, 8144),
        ]
        for item, (phase, i, hits) in zip(row["results"], expected_rows, strict=True):
            require(
                (item["phase"], item["index"], item["hits"]) == (phase, i, hits)
                and item["output"] == ([49, 635, 151645] if i else [28867, 385, 151645])
                and item["text"] == ("Rome" if i else "Oslo"),
                "Prefix invalidation or answer mismatch",
            )


def verify(data, show=False, *, require_ada=False):
    require(data["default"] == awq.REFUSAL, "Missing Volta AWQ rejection")
    require(data["awq_revision"] == awq.REVISION and data["awq_sha256"] == awq.FILES, "AWQ model")
    require(data["prefix_model"] == "Qwen2.5-0.5B-Instruct", "Prefix model")
    require(
        set(data["prefix_sha256"]) == {"config.json", "tokenizer.json", "model.safetensors"},
        "Prefix files",
    )
    for value in data["prefix_sha256"].values():
        sha(value)
    require(
        source_inventory(data["sources"]) == CUDA_SERVICE
        or data["sources"] == {key: checksum(ROOT.parent / key) for key in SOURCES},
        "vLLM code changed",
    )
    require(data["nvcc"] == {str(sm): images(sm) for sm, _ in TARGETS}, "vLLM images changed")
    require(len(data["http"]) == 2 and len(data["prefix"]) == 2, "Service coverage")
    checks = list(zip((False, True), data["http"], strict=True))
    verify_long(data["long"], False)
    if require_ada or any(key.startswith("ada_") for key in data):
        require(data["ada_nvcc"] == images(89), "Ada images changed")
        require(data["ada_stock_versions"] == [["2"], ["2"]], "Default FlashAttention version")
        checks.append((True, data["ada_http"]))
        verify_long(data["ada_long"], True)
        verify_runs(data["ada_runs"], True, show)
    for enabled, row in checks:
        require(
            row["prefix_cache"] is enabled
            and row["dtype"] == "half"
            and row["eager"] is False
            and row["projections"] == [],
            "HTTP settings",
        )
        require(
            [answer.strip().removesuffix(".") for answer in row["answers"]] == ["Paris"] * 4
            and row["stream"] == [False, True, True, False],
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
    verify_runs(data["runs"], False, show)


def verify_runs(runs, ada, show):
    require(tuple(runs) == (ADA_ORDER if ada else ORDER), "Session order")
    groups = {}
    for name, r in runs.items():
        require("unsupported" not in r, "Missing scheduled run")
        variant = (
            "default"
            if name.startswith("stock")
            else "attention"
            if name.startswith("engine")
            else "full"
        )
        fa3 = name.startswith(("fa3", "engine"))
        serving.validate_run(r, "official", "awq", variant, fa3=fa3, reps=7, ada=ada)
        groups.setdefault((variant, fa3), []).append(r)
    for case, (lengths, _) in serving.CASES.items():
        expected = None
        for (variant, flag), sessions in groups.items():
            all_rows = [s for run in sessions for s in run["runs"][case]["rows"]]
            if expected is None:
                expected = all_rows[0]["outputs"]
            require(all(s["outputs"] == expected for s in all_rows), "Changed vLLM decisions")
            require(
                expected[0] == awq.EXPECTED
                and (case == "single" or awq.ids_digest(expected) == awq.STAGGERED_DIGEST),
                "AWQ output mismatch",
            )
            rows = [s for s in all_rows if s["iteration"] >= 0]
            require(len(rows) == 14, "Session samples")
            if show:
                t = median(s["wall_ms"] for s in rows)
                print(
                    sessions[0]["gpu"],
                    case,
                    variant,
                    "fa3" if flag else "base",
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
    p.add_argument("--ada", type=Path, help="Optional RTX 4090 AWQ records and HTTP marker")
    args = p.parse_args()
    data = collect(args)
    verify(data, show=True)
    write_record(args.output, data)
