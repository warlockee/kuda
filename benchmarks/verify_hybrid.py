"""Recompute the published TITAN V results with only the Python standard library.

Checks consistency of the committed evidence. A live rerun still requires real
hardware, pinned weights, the two CUDA builds and independent runner binaries.
"""

import argparse
import hashlib
import json
import math
import statistics
import sys
from contextlib import redirect_stdout
from pathlib import Path

if __package__:
    from . import awq_demo, baseline_manifest, replay_awq
    from ._tickets import EXAMPLES, load
    from .run_hybrid import PIN
    from .verify_targets import CURRENT, read, require, verify_images
else:
    import awq_demo
    import baseline_manifest
    import replay_awq
    from _tickets import EXAMPLES, load
    from run_hybrid import PIN
    from verify_targets import CURRENT, read, require, verify_images

ROOT = CURRENT / "inference"
MODELS = {
    "9B": (
        "Qwen3.5-9B-Q4_K_M.gguf",
        33,
        "03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8",
    ),
    "0.8B": (
        "Qwen3.5-0.8B-Q4_0.gguf",
        25,
        "57d1997790d1744fba5b40a7317df71ea5e2acee28c47e78f0cce39c0703f8cf",
    ),
}
TOK = "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"
FIXED = "23769b7e292b935d5bec89a5c3a27f6c702b48416786ac49cfa7b67d97615ac3"
FIXTURES = {
    "code": (26, 32, "a996cc3de2fbf3bfa79726fabc50499aa1d9707faeeb993ab0e99c85c58367b9"),
    "fixed": (128, 64, FIXED),
    "long": (512, 64, "16350d0230c1efcadcbc0c01f9bf7b3a9fbbcd8d831e265b0b036ed9754ca508"),
    "tiny": (128, 64, FIXED),
}
ROUTES = "25f5758dfb52f67edda02e0b615758c03007fc1506f8c2581a3eb551c77e466c"
EXAMPLE_HASHES = {
    "mixed": (
        "2faeea6970af7558263cdd8020fd051f9922ae0162b3b0854d13428535c77bfb",
        "34a7b7488583fe9c3bb2eec347994991bfb5076f0fb98a0772b3fc2d042e28e7",
    ),
    "challenge": (
        "e270781d8e142d314681719ea90f8185d5e3fdb8881c260752a64dd3eb855cd8",
        "2cd94ffefd6d9726dafeb0eb2c2d99302ea7753ff0e783f097e67968a97ad59e",
    ),
}
TARGETS = [2, 0, 1, 0, 1, 2, 1, 2, 0, 1, 0, 2, 2, 1, 0, 1, 2, 0, 0, 2, 1, 2, 0, 1]
CODE = [
    71093,
    12305,
    198,
    727,
    9057,
    1393,
    1590,
    198,
    262,
    460,
    307,
    2972,
    220,
    17,
    198,
    71093,
    248046,
]
DEVICES = {70: "NVIDIA TITAN V", 75: "NVIDIA GeForce RTX 2080", 89: "NVIDIA GeForce RTX 4090"}
TORCH = {70: "2.16.0+ku129.multi.kv135", 75: "2.16.0+ku129.multi.kv135", 89: "2.16.0+cu132"}
RUNNERS = {
    False: "42df063dc42f59add12b4b22d69cb5c8961613d33682200c996bd28c7a72023c",
    True: "898591f62b4dd4f4fc84dae00e2485dcbd3137eee2110dc65b92558fb7dff5e0",
}


def stats(values):
    return {
        "p50": statistics.median(values),
        "p95": statistics.quantiles(values, n=20, method="inclusive")[-1],
    }


def baseline():
    d = read(CURRENT / "baseline.json")
    require(
        d["pin"] == PIN
        and d["architecture"] == "70-real"
        and d["cmake"] == baseline_manifest.REQUIRED
        and d["source_files_checked"] == 5246,
        "Unrecognized reference build",
    )
    expected = {"runner", "router"} | {
        f"build/bin/lib{x}.so" for x in ("llama", "ggml", "ggml-base", "ggml-cpu", "ggml-cuda")
    }
    files = d["files"]
    require(
        set(files) == expected
        and files["runner"] == RUNNERS[False]
        and files["router"] == RUNNERS[True],
        "Reference harness digest changed",
    )
    for h in files.values():
        require(len(h) == 64 and all(x in "0123456789abcdef" for x in h), "Bad reference checksum")


def timing(record_path):
    sensor = read(record_path.with_suffix(".telemetry.json"))
    require(
        hashlib.sha256(record_path.read_bytes()).hexdigest() == sensor["record_sha256"],
        "Timing record changed after telemetry collection",
    )
    samples = sensor["samples"]
    require(
        len(samples) > 1 and sensor["start_limit_c"] == 62 and sensor["stop_limit_c"] == 85,
        "Incorrect temperature limits",
    )
    require(samples[0]["celsius"] <= 62 and samples[0]["seconds"] == 0, "Hot or late start")
    last = -1
    for s in samples:
        require(
            0 < s["celsius"] < 85 and s["thermal"] is False and 0 < s["watts"] < 500,
            "Invalid telemetry or thermal slowdown",
        )
        require(last < s["seconds"] < 480 and s["sm_mhz"] > 0, "Invalid telemetry time or clock")
        last = s["seconds"]
    return max(s["celsius"] for s in samples)


def check_engine(d, model, engine, *, sm=70, compiler="kvcc", adaptive=False, route=False):
    filename, layers, sha = MODELS[model]
    require(
        (d["model"], d["model_sha256"], d["tokenizer_sha256"]) == (filename, sha, TOK),
        "Checkpoint or tokenizer changed",
    )
    e = d["engine"]
    require((e["name"], e["sm"], e["device"]) == (engine, sm, DEVICES[sm]), "Wrong engine or GPU")
    if engine == "llama.cpp":
        require(e["build"] == PIN and e["offloaded"] == layers, "Wrong checkout or layer placement")
        require(e["runner_sha256"] == RUNNERS[route], "Unrecognized reference harness")
        libs = e["libraries"]
        require(
            any(x.startswith("libggml-cuda") for x in libs)
            and not any(x.startswith(("libtorch", "libkuda", "libpython")) for x in libs),
            "Expected standalone CUDA llama.cpp",
        )
        return
    require(e["torch"] == TORCH[sm] and e["peak_torch_bytes"] > 0, "Wrong PyTorch runtime")
    if route:
        return
    require(
        e["compiler"] == compiler and e.get("adaptive", False) is adaptive,
        "Wrong compiler or projection policy",
    )
    names = {"gguf", "quant", "fusion", "prefill", "hybrid"}
    if adaptive:
        names.update(("hybrid_mm", "hybrid_split"))
    modules = read(CURRENT / f"{compiler}.json")["targets"][f"sm_{sm}"]["modules"]
    require(
        e["cubins"] == {name: modules[name]["sha256"] for name in names}, "Wrong native modules"
    )


def summarize(rows):
    first = [r["first_ms"] for r in rows]
    decode = [r["decode_ms"] for r in rows]
    tokens = [1000 * (len(r["top1"]) - 1) / r["decode_ms"] for r in rows]
    total = [a + b for a, b in zip(first, decode, strict=True)]
    return {
        "first_ms": statistics.median(first),
        "decode_ms": statistics.median(decode),
        "tokens_s": statistics.median(tokens),
        "total_ms": statistics.median(total),
    }


def verify_trials(d, case, warm, reps):
    pp, steps, fixture = FIXTURES[case]
    require((d["prompt"], d["steps"], d["fixture_sha256"]) == (pp, steps, fixture), "Fixture drift")
    require(d["protocol"] == ("greedy" if case == "code" else "fixed"), "Wrong sampling protocol")
    require((d["warmup"], d["reps"]) == (warm, reps), "Incorrect run lengths")
    rows = d["trials"]
    require([r["iteration"] for r in rows] == list(range(-warm, reps)), "Incomplete trials")
    for r in rows:
        require(
            all(math.isfinite(r[k]) and r[k] > 0 for k in ("first_ms", "decode_ms")), "Invalid time"
        )
        ids = r["top1"]
        require(
            ids == rows[0]["top1"] and all(type(v) is int and 0 <= v < 248320 for v in ids),
            "Unstable top-1 token IDs",
        )
        require(ids == CODE if case == "code" else len(ids) == steps + 1, "Unexpected output")
    measured = rows[warm:]
    require(summarize(measured) == d["median"], "Misstated per-process medians")
    return measured


def paired(root, adaptive):
    results = {}
    base = root / ("adaptive" if adaptive else "packed")
    for name in FIXTURES:
        warm, reps = (3, 9) if name in ("fixed", "code") else (2, 5)
        signals = {}
        summary = {}
        for key, engine in [("l", "llama.cpp"), ("k", "kuda")]:
            rows = []
            peaks = []
            for run in (1, 2):
                path = base / f"{name}-{key}{run}.json"
                peaks.append(timing(path))
                data = read(path)
                check_engine(data, "0.8B" if name == "tiny" else "9B", engine, adaptive=adaptive)
                rows += verify_trials(data, name, warm, reps)
            require(all(a["top1"] == rows[0]["top1"] for a in rows), "Cross-process token drift")
            signals[engine] = rows[0]["top1"]
            total = stats([r["first_ms"] + r["decode_ms"] for r in rows])
            summary[engine] = {
                **summarize(rows),
                "p95_total_ms": total["p95"],
                "runs": len(rows),
                "peak_c": max(peaks),
            }
            if key == "k":
                summary[engine]["torch_mib"] = data["engine"]["peak_torch_bytes"] / 2**20
        a, b = signals.values()
        diff = [i for i, (u, v) in enumerate(zip(a, b, strict=True)) if u != v]
        require(diff == ([31] if name == "tiny" else []), "Unexpected token disagreements")
        if diff:
            require(a[31] == 906 and b[31] == 60, "Unexpected punctuation tokens")
        results[name] = {
            "engines": summary,
            "positions": len(a),
            "matched": len(a) - len(diff),
            "diff": diff,
            "output": b,
        }
    return results


def quality(root, generation, adaptive):
    """Check the separate untimed top-5 and teacher-forced log-likelihood trace."""
    policy = "adaptive" if adaptive else "packed"
    results = {}
    for case in ("fixed", "long", "tiny"):
        record = read(root / "quality" / f"{policy}-{case}.json")
        prompt, steps, sha = FIXTURES[case]
        require(
            (record["model"], record["prompt"], record["fixture_sha256"])
            == (MODELS["0.8B" if case == "tiny" else "9B"][0], prompt, sha)
            and record["adaptive"] is adaptive,
            "Wrong scoring input",
        )
        result = {}
        for backend in ("kuda", "llama.cpp"):
            top = list(generation[case]["output"])
            if backend == "llama.cpp" and case == "tiny":
                top[31] = 906
            rows = record[backend]
            require(len(rows) == len(top) == steps + 1, "Missing scoring positions")
            for index, (row, best) in enumerate(zip(rows, top, strict=True)):
                ids, values = zip(*row["top"], strict=True)
                require(
                    row["index"] == index and len(ids) == len(set(ids)) == 5 and ids[0] == best,
                    "Top-5 did not reproduce timed decisions",
                )
                require(
                    all(type(i) is int and 0 <= i < 248320 for i in ids)
                    and all(math.isfinite(x) for x in values)
                    and values == tuple(sorted(values, reverse=True)),
                    "Invalid top logits",
                )
                require(
                    ("nll" not in row if index == steps else 0 <= row["nll"] < 100),
                    "Invalid token log loss",
                )
            mean = statistics.mean(row["nll"] for row in rows[:-1])
            result[backend] = {"mean_nll": mean, "fixture_perplexity": math.exp(mean)}
            if case == "tiny":
                first, second = rows[31]["top"][:2]
                margin = first[1] - second[1]
                require(
                    {first[0], second[0]} == {60, 906}
                    and (margin == 0 if backend == "kuda" else 0 < margin < 0.012),
                    "Unexpected score margin at the punctuation disagreement",
                )
                result[backend]["margin_at_31"] = margin
        results[case] = result
    return results


def http_checks(record):
    expected = {
        "model": awq_demo.MODEL,
        "revision": awq_demo.REVISION,
        "sha256": awq_demo.FILES,
        "vllm": "0.19.1",
        "torch": "2.10.0+cu128",
        "transformers": "5.5.4",
        "gpu": DEVICES[70],
        "capability": [7, 0],
        "host": "127.0.0.1",
        "requests_per_run": 4,
        "context": 256,
        "max_tokens": 16,
        "gpu_memory_utilization": 0.8,
    }
    require(
        {k: v for k, v in record.items() if k != "runs"} == expected, "Wrong HTTP configuration"
    )
    require(len(record["runs"]) == 2, "Expected two HTTP checks")
    for caching, r in zip((False, True), record["runs"], strict=True):
        require(
            r["prefix_cache"] is caching
            and r["eager"] is False
            and r["dtype"] == "half"
            and all(type(b) is bool for b in r["stream"])
            and r["stream"] == [False, True, True, False]
            and r["answers"] == ["Paris"] * 4
            and r["traces"]
            == ["paged_prefill executed", "paged_decode executed", "awq projection executed"]
            and r["projections"] == [],
            "Incomplete HTTP or SSE responses, worker trace or cache coverage",
        )
    return record["runs"]


def check_route(d, mode):
    require(
        d["fixture_sha256"] == ROUTES and d["targets"] == TARGETS and d["set"] == "held-out",
        "Wrong routing fixture",
    )
    require(
        d["labels"] == ["BILLING", "TECH", "SALES"] and len(d["tokens"]) == 24,
        "Wrong routing labels or prompts",
    )
    require(
        (d["warmup"], d["reps"]) == (1, 3) and d["prefix"] == (0 if mode.endswith("full") else 130),
        "Inconsistent routing protocol",
    )
    require(d["graph_tokens"] == (32 if mode == "kgraph" else 0), "Incorrect graph bucket")
    if mode == "kgraph":
        require(all(0 < t - d["prefix"] <= 32 for t in d["tokens"]), "Graph fallback required")
    s = d["scores"]
    rows = s["runs"]
    require(len(rows) == 96, "Incomplete ticket batch")
    pred = [r["label"] for r in rows[:24]]
    for i, r in enumerate(rows):
        require((r["iteration"], r["query"]) == (i // 24 - 1, i % 24), "Question order changed")
        require(0 <= r["label"] < 3 and pred[i % 24] == r["label"], "Inconsistent choices")
        require(0 < r["ms"] < 60000, "Invalid ticket latency")
    hits = [int(a == b) for a, b in zip(pred, TARGETS, strict=True)]
    require(
        s["stable"]
        and s["selected"] == pred
        and s["correct"] == sum(hits)
        and s["correct_en"] == sum(hits[:12])
        and s["correct_zh"] == sum(hits[12:]),
        "Incorrect classification summary",
    )
    values = [r["ms"] for r in rows[24:]]
    lat = stats(values)
    require(
        s["median_ms"] == round(lat["p50"], 4) and s["p95_ms"] == round(lat["p95"], 4),
        "Incorrect routing latency",
    )
    return pred, values


def example_inputs(name):
    source, expected = EXAMPLES[name], EXAMPLE_HASHES[name]
    normalized = source.read_text(encoding="utf-8").encode()
    require(hashlib.sha256(normalized).hexdigest() == expected[0], "Example text changed")
    return expected[1], [label for label, _ in load(source)]


def example_records(root, name, tiled):
    fixture, labels = example_inputs(name)
    plan = "tiled" if tiled else "standard"
    pairs = {"llama.cpp": [], "kuda": []}
    peaks = []
    prefix = 133 if tiled else 130
    n = len(labels)
    for mode in ("l1", "k1", "k2", "l2"):
        engine = "llama.cpp" if mode.startswith("l") else "kuda"
        path = root / name / f"{plan}-{mode}.json"
        peaks.append(timing(path))
        d = read(path)
        check_engine(d, "9B", engine, route=True)
        require(
            d["set"] == name
            and d["targets"] == labels
            and d["fixture_sha256"] == fixture
            and d["prefix"] == prefix
            and d["warmup"] == 1
            and d["reps"] == 3
            and d["labels"] == ["BILLING", "TECH", "SALES"]
            and len(d["tokens"]) == n
            and all(type(v) is int and prefix < v <= 512 for v in d["tokens"]),
            "Unrecognized ticket fixture",
        )
        sizes = ([32, 48, 64] if tiled else [32]) if engine == "kuda" else []
        require(
            d["graph_tokens"] == max(sizes, default=0)
            and d.get("buckets", sizes if not tiled else None) == sizes,
            "Unexpected graph buckets",
        )
        if engine == "kuda":
            modules = read(CURRENT / "kvcc.json")["targets"]["sm_70"]["modules"]
            expected = {"gguf", "quant", "fusion", "prefill", "hybrid", "hybrid_mm", "hybrid_split"}
            if tiled:
                expected.add("router_mm")
            e = d["engine"]
            require(
                e["compiler"] == "kvcc"
                and e["cubins"] == {k: modules[k]["sha256"] for k in expected},
                "Unexpected routing images",
            )
        s = d["scores"]
        rows = s["runs"]
        require(len(rows) == 4 * n, "Incomplete measurements")
        for i, r in enumerate(rows):
            require(
                (r["iteration"], r["query"]) == (i // n - 1, i % n)
                and type(r["label"]) is int
                and 0 <= r["label"] < 3
                and 0 < r["ms"] < 60000,
                "Invalid ticket observations",
            )
        choices = [r["label"] for r in rows[n:]]
        pred = choices[:n]
        times = stats([r["ms"] for r in rows[n:]])
        require(
            s["stable"] is (choices == pred * 3)
            and s["selected"] == pred
            and s["correct"] == sum(a == b for a, b in zip(pred, labels, strict=True))
            and s["median_ms"] == round(times["p50"], 4)
            and s["p95_ms"] == round(times["p95"], 4),
            "Inconsistent ticket summary",
        )
        pairs[engine].append(d)
    return pairs, max(peaks)


def verify_example(root, name):
    results, reference = {}, None
    for tiled in (False, True):
        pairs, peak = example_records(root, name, tiled)
        summary = {}
        for engine, runs in pairs.items():
            values = []
            choices = []
            for d in runs:
                if reference is None:
                    reference = d["tokens"]
                require(d["tokens"] == reference, "Token counts changed across routing methods")
                seen = d["scores"]
                values.extend(r["ms"] for r in seen["runs"][len(reference) :])
                choices.append(seen["selected"])
            correct = sum(
                a == b == label for a, b, label in zip(*choices, runs[0]["targets"], strict=True)
            )
            summary[engine] = {
                **stats(values),
                "correct": correct,
                "stable": choices[0] == choices[1] and all(d["scores"]["stable"] for d in runs),
            }
        results["tiled" if tiled else "standard"] = {
            "engines": summary,
            "tickets": len(reference),
            "peak_c": peak,
            "kuda_peak_torch_mib": round(
                max(d["engine"]["peak_torch_bytes"] for d in pairs["kuda"]) / 2**20
            ),
        }
    return results


def routes(root):
    result = {}
    for name, variant in [("main", "9B"), ("tiny", "0.8B")]:
        report, reference = {}, None
        for mode in ("lfull", "kfull", "lrs", "krs", "kgraph"):
            peaks, ms = [], []
            for run in (1, 2):
                path = root / "routes" / f"{name}-{mode}{run}.json"
                peaks.append(timing(path))
                d = read(path)
                check_engine(d, variant, "llama.cpp" if mode[0] == "l" else "kuda", route=True)
                pred, vals = check_route(d, mode)
                if reference is None:
                    reference = (pred, d["tokens"])
                require((pred, d["tokens"]) == reference, "Engine or cache changed the predictions")
                ms += vals
            report[mode] = {**stats(ms), "runs": len(ms), "peak_c": max(peaks)}
        misses = [i for i, (a, b) in enumerate(zip(reference[0], TARGETS, strict=True)) if a != b]
        result[variant] = {"methods": report, "correct": 24 - len(misses), "misses": misses}
    return result


def devices(root, base):
    result = {}
    for sm in DEVICES:
        for compiler in ("kvcc", "nvcc"):
            key = f"{compiler}-{sm}"
            if key == "kvcc-70":
                continue
            for case in ("fixed", "code"):
                d = read(root / "devices" / f"{key}-{case}.json")
                check_engine(d, "9B", "kuda", sm=sm, compiler=compiler)
                rows = verify_trials(d, case, 2, 5 if case == "fixed" else 3)
                require(rows[0]["top1"] == base[case]["output"], "Cross-device output mismatch")
                result[f"{key}-{case}"] = summarize(rows)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--json", action="store_true")
    parser.add_argument(
        "--suites",
        nargs="+",
        choices=["adaptive", "packed", "routes", "serving", "quality", "demo", *EXAMPLES],
        default=["adaptive", "packed", "routes", "serving", "quality", "demo", *EXAMPLES],
    )
    args = parser.parse_args()
    with redirect_stdout(sys.stderr):
        verify_images(CURRENT)
        baseline()
    report = {}
    if "demo" in args.suites:
        report["demo"] = replay_awq.verify(
            replay_awq.read("run.json"), replay_awq.read("timeline.json")
        )
    if "adaptive" in args.suites:
        report["adaptive"] = paired(args.root, True)
    if "packed" in args.suites:
        report["packed"] = paired(args.root, False)
        report["devices"] = devices(args.root, report["packed"])
    if "routes" in args.suites:
        report["routes"] = routes(args.root)
    for name in EXAMPLES:
        if name in args.suites:
            report[name] = verify_example(args.root, name)
    if "serving" in args.suites:
        report["http"] = http_checks(read(CURRENT / "http.json"))
        report["serving"] = [
            awq_demo.validate(read(args.root / "serving" / f"awq-{i}.json")) for i in (1, 2)
        ]
    if "quality" in args.suites:
        report["quality"] = {}
        for name in ("packed", "adaptive"):
            generation = report.get(name) or paired(args.root, name == "adaptive")
            report["quality"][name] = quality(args.root, generation, name == "adaptive")
    if args.json:
        print(json.dumps(report, indent=2, allow_nan=False))
    else:
        for suite, rows in report.items():
            if suite in ("adaptive", "packed"):
                for name, d in rows.items():
                    print(
                        suite,
                        name,
                        f"{d['matched']}/{d['positions']} top-1",
                        *(
                            f"{k} {v['first_ms']:.2f} ms / {v['tokens_s']:.2f} t/s / "
                            f"{v['total_ms']:.2f} ms"
                            for k, v in d["engines"].items()
                        ),
                    )
            elif suite == "routes":
                for variant, d in rows.items():
                    print(
                        variant,
                        f"{d['correct']}/24",
                        *(f"{k} {r['p50']:.2f} ms" for k, r in d["methods"].items()),
                    )
            else:
                print(suite, len(rows), "records validated")


if __name__ == "__main__":
    main()
