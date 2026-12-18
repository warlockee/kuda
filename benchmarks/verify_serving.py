"""Recompute the serving tables and verify route, scheduler and token evidence.

Runs on a CPU using the standard library. Times include host scheduling.
Session medians, pooled medians and quartiles exclude all warm-up requests.
"""

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path

if __package__:
    from ._records import write_record
    from .collect_serving import schedule
else:
    from _records import write_record
    from collect_serving import schedule

ROOT = Path(__file__).resolve().parent / "results"
VERSIONS = {"official": "0.19.1", "cat": "1.6.1+cu128"}
CASES = {"single": ([32], [0]), "staggered": ([32, 10, 20, 16], [0, 4, 8, 16])}


def require(ok, label):
    if not ok:
        raise ValueError(label)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def describe(values):
    q1, med, q3 = statistics.quantiles(values, n=4, method="inclusive")
    return {"p25": round(q1, 3), "median": round(med, 3), "p75": round(q3, 3)}


def fixture(task):
    return read(ROOT / "titan-v/generation" / f"Qwen2.5-7B-Instruct-{task}.json")["prompt_ids"]


def validate_row(row, lengths):
    require(math.isfinite(row["wall_ms"]) and row["wall_ms"] > 0, "Invalid wall time")
    for key in ("outputs", "arrival_ms", "first_ms", "finish_ms"):
        require(len(row[key]) == len(lengths), key)
    for i, n in enumerate(lengths):
        require(
            len(row["outputs"][i]) == n
            and all(type(x) is int and 0 <= x < 152064 for x in row["outputs"][i]),
            "Token count or ID",
        )
        start, first, end = row["arrival_ms"][i], row["first_ms"][i], row["finish_ms"][i]
        require(
            0 <= start and 0 < first and start + first < end <= row["wall_ms"],
            "Invalid token timing",
        )
    if len(lengths) > 1:
        require(
            all(x < y for x, y in zip(row["arrival_ms"], row["arrival_ms"][1:])), "Request order"
        )
        require(
            row["arrival_ms"][-1] < row["finish_ms"][0]
            and row["finish_ms"][1] < row["finish_ms"][0],
            "Requests did not overlap or leave early",
        )
    else:
        duration = row["finish_ms"][0] - row["arrival_ms"][0] - row["first_ms"][0]
        require(
            math.isclose(row["decode_tps"], (lengths[0] - 1) * 1000 / duration, rel_tol=1e-8),
            "Decode duration",
        )
    gpu = row["gpu"]
    require(
        gpu
        and 0 < gpu["temp_c"] < 120
        and 0 < gpu["gpu_w"] < 400
        and type(gpu["sm_mhz"]) is int
        and gpu["sm_mhz"] > 0
        and all(type(gpu[k]) is bool for k in ("hw_slowdown", "sw_slowdown")),
        "Missing GPU telemetry",
    )


def validate_run(d, engine, checkpoint, variant, *, fa3=False, reps=5, ada=False):
    if ada:
        require((engine, checkpoint) == ("official", "awq"), "Unexpected Ada workload")
    require(variant in ("default", "attention", "full"), "Unknown variant")
    require(not fa3 or variant != "default", "Default backend cannot require KUDA")
    if "unsupported" in d:
        require(
            not ada
            and (engine, checkpoint) == ("official", "awq")
            and variant in ("default", "attention")
            and d == {"unsupported": "awq", "minimum_sm": 75, "sm": 70},
            "Unexpected unavailable route",
        )
        return
    expected = (
        ("0.35.0", "2.14.0+cu130", "NVIDIA GeForce RTX 4090")
        if ada
        else (VERSIONS[engine], "2.10.0+cu128", "NVIDIA TITAN V")
    )
    require((d["vllm"], d["torch"], d["gpu"]) == expected, "Unexpected software or GPU")
    require(d["backend"] == ("default" if variant == "default" else "kuda"), "Wrong route")
    require(
        d["warmup"] == 2 and d["reps"] == reps and d["graph_mode"] == "FULL_DECODE_ONLY",
        "Experiment setup",
    )
    require(
        d["compilation"]
        == {
            "mode": 0,
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "cudagraph_capture_sizes": [1, 2, 3, 4],
        },
        "Graph setup",
    )
    require(
        d["config"]
        == {
            "dtype": "half",
            "max_model_len": 256,
            "max_num_seqs": 4,
            "max_num_batched_tokens": 128,
            "gpu_memory_utilization": 0.5 if ada else 0.8,
            "enforce_eager": False,
            "enable_prefix_caching": False,
            "enable_chunked_prefill": True,
            "disable_log_stats": True,
            "seed": 42,
        },
        "Different engine settings",
    )
    if variant == "default":
        baseline = (
            "FLASH_ATTN" if ada else {"official": "TRITON_ATTN", "cat": "FLASH_ATTN_V100"}[engine]
        )
        require(
            d["attention"] == [baseline] and not d.get("paths"),
            "Baseline has custom attention",
        )
    else:
        require(
            d["attention"] == ["CUSTOM"]
            and d.get("paths") == ["fa3_decode" if fa3 else "decode", "prefill"],
            "KUDA backend inactive",
        )
    if checkpoint == "q4":
        require(
            d["model"].endswith(".gguf") and d["quantization"] == "gguf" and not d["int4"],
            "Missing GGUF",
        )
        required = [[42], [42, 42, 62], [62]] if variant == "full" else []
        require(d.get("gguf_projections", []) == required, "Wrong GGUF kernel set")
    else:
        suffix = "AWQ" if checkpoint == "awq" else "GPTQ-Int4"
        require(
            d["model"] == "Qwen2.5-7B-Instruct-" + suffix and d["int4"] == checkpoint, "INT4 model"
        )
        require(
            d.get("projections", []) == ([checkpoint] if variant == "full" else []),
            "INT4 projections",
        )
        if variant == "full":
            require(d["quantization"] == "kuda_" + checkpoint, "Wrong INT4 loader")
        else:
            native = (
                "auto_" + checkpoint
                if ada or (engine, checkpoint) == ("cat", "gptq")
                else checkpoint
            )
            require(d["quantization"] == native, "Wrong native loader")
    require(d["runs"].keys() == CASES.keys(), "Unexpected workload")
    for case, (lengths, steps) in CASES.items():
        batch = d["runs"][case]
        require(batch["lengths"] == lengths and batch["steps"] == steps, "Scheduling mismatch")
        require(
            batch["prompts"] == ([fixture("list"), fixture("code")] * 2)[: len(lengths)],
            "Prompt mismatch",
        )
        require([r["iteration"] for r in batch["rows"]] == list(range(-2, reps)), "Iteration count")
        for row in batch["rows"]:
            validate_row(row, lengths)


def audit(directory):
    """Validate available scheduled runs without aggregating partial results."""
    result = {"valid": [], "unsupported": [], "missing": [], "invalid": {}}
    for name, engine, checkpoint, variant in schedule():
        path = directory / (name + ".json")
        if not path.exists():
            result["missing"].append(name)
            continue
        try:
            d = read(path)
            validate_run(d, engine, checkpoint, variant)
        except (
            OSError,
            ValueError,
            TypeError,
            KeyError,
            IndexError,
            AttributeError,
            OverflowError,
        ) as exc:
            result["invalid"][name] = f"{type(exc).__name__}: {exc}"
            continue
        result["unsupported" if "unsupported" in d else "valid"].append(name)
    return result


def report(directory):
    groups = {}
    for name, engine, checkpoint, variant in schedule():
        d = read(directory / (name + ".json"))
        try:
            validate_run(d, engine, checkpoint, variant)
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"{name}: {exc}") from exc
        groups.setdefault(name[:-2], []).append(d)
    stats = {}
    identities = {}
    for name, pair in groups.items():
        first, second = pair
        if "unsupported" in first:
            require(first == second, "Inconsistent rejection")
            stats[name] = first
            continue
        for k in ("vllm", "backend", "gpu", "attention", "model", "quantization", "config"):
            require(first[k] == second[k], f"{name} {k} changed")
        all_rows = [r for d in pair for b in d["runs"].values() for r in b["rows"]]
        hot = [r["gpu"] for r in all_rows if r["gpu"]["hw_slowdown"] or r["gpu"]["sw_slowdown"]]
        entry = stats[name] = {
            "attention": first["attention"],
            "quantization": first["quantization"],
            "max_temp_c": max(r["gpu"]["temp_c"] for r in all_rows),
            "thermal_flags": len(hot),
        }
        for key, (lengths, _) in CASES.items():
            sessions = [[r for r in d["runs"][key]["rows"] if r["iteration"] >= 0] for d in pair]
            rows = [r for session in sessions for r in session]
            total_ms = describe([r["wall_ms"] for r in rows])
            traces = {
                json.dumps(r["outputs"], separators=(",", ":"))
                for d in pair
                for r in d["runs"][key]["rows"]
            }
            fingerprints = sorted(hashlib.sha256(s.encode()).hexdigest() for s in traces)
            item = entry[key] = {
                "samples": len(rows),
                "wall_ms": total_ms,
                "tokens_per_s": round(
                    1000 * sum(lengths) / statistics.median(r["wall_ms"] for r in rows), 3
                ),
                "session_ms": [
                    round(statistics.median(row["wall_ms"] for row in part), 3) for part in sessions
                ],
                "first_ms": describe([t for r in rows for t in r["first_ms"]]),
                "output_sha256": fingerprints,
            }
            if key == "single":
                item["decode_tps"] = describe([r["decode_tps"] for r in rows])
            identities.setdefault(key, set()).update(fingerprints)
    return {
        "sessions": len(list(schedule())),
        "unique_outputs": {k: len(v) for k, v in identities.items()},
        "results": stats,
    }


def direct_report(path):
    """Check an alternating llama.cpp/KUDA run, including every warm-up output."""
    d = read(path)
    require(
        d["model"] == "7b-q4.gguf"
        and d["task"] == "list"
        and d["limit"] == d["shared_prefix"] == 32
        and d["reps"] == 5
        and d["warmup"] == 2
        and d["prompt_ids"] == fixture("list")
        and d["order"] == ["llama", "kuda", "kuda", "llama"]
        and d["first_sequences_equal"],
        "Unexpected standalone comparison settings",
    )
    out = {}
    baseline = d["llama"]["runs"][0]["top1"]
    require(len(baseline) == 32 and not set(baseline).intersection(d["stop"]), "Sequence length")
    for name in ("kuda", "llama"):
        data = d[name]
        require(data["stable"], "Unstable standalone sequence")
        require([r["iteration"] for r in data["runs"]] == list(range(-2, 5)) * 2, "ABBA trials")
        for row in data["runs"]:
            require(row["top1"] == baseline, "Standalone token mismatch")
            require(
                all(math.isfinite(row[k]) and row[k] > 0 for k in ("first_ms", "decode_ms")),
                "Invalid standalone timing",
            )
        hot = [r for r in data["runs"] if r["iteration"] >= 0]
        total = [r["first_ms"] + r["decode_ms"] for r in hot]
        record = {
            "first_ms": describe([r["first_ms"] for r in hot]),
            "decode_tps": describe([31000 / r["decode_ms"] for r in hot]),
            "total_ms": describe(total),
        }
        require(all(data[k] == v for k, v in record.items()), "Standalone summary")
        record["tokens_per_s"] = round(32000 / statistics.median(total), 3)
        out[name] = record
    out["output_sha256"] = hashlib.sha256(
        json.dumps([baseline], separators=(",", ":")).encode()
    ).hexdigest()
    return out


def paged_report(path, sm):
    """Recompute both schedules from CUDA event times in each measurement block."""
    d = read(path)
    require(
        d["sm"] == sm
        and d["gpu"] == {70: "NVIDIA TITAN V", 75: "NVIDIA GeForce RTX 2080"}[sm]
        and d["dtype"] == "torch.float16"
        and d["heads"] == 28
        and d["kv_heads"] == 4
        and d["head_size"] == 128
        and d["page_size"] == 16
        and d["loops"] == 100
        and d["reps"] == 12,
        "Unexpected CUDA graph configuration",
    )
    cases = [(b, n) for b in (1, 2) for n in (128, 1024, 2048, 8192)]
    require([(x["batch"], x["tokens"]) for x in d["cases"]] == cases, "Missing paged cases")
    report = {}
    for (b, n), case in zip(cases, d["cases"]):
        require(0 <= case["max_abs_error"] < 0.003, "Paged accuracy")
        rows = case["samples_us"]
        require(len(rows) == 12, "Missing CUDA event measurements")
        for i, row in enumerate(rows):
            order = ["auto", "single"] if i % 2 else ["single", "auto"]
            require(list(row) == order, "Interleaved order")
            require(all(math.isfinite(v) and v > 0 for v in row.values()), "CUDA timing")
        times = {k: [r[k] for r in rows] for k in ("single", "auto")}
        medians = {k: statistics.median(v) for k, v in times.items()}
        require(medians == case["median_us"], "Incorrect GPU event summary")
        report[f"b{b}_n{n}"] = {
            "single_us": describe(times["single"]),
            "auto_us": describe(times["auto"]),
            "ratio": round(medians["single"] / medians["auto"], 4),
            "max_abs_error": case["max_abs_error"],
        }
    return report


def combined(directory):
    data = report(directory / "raw")
    standalone = direct_report(directory / "direct.json")
    for name, row in data["results"].items():
        if "single" in row:
            require(
                row["single"]["output_sha256"] == [standalone["output_sha256"]],
                f"Standalone and {name} produced different tokens",
            )
    data["standalone"] = standalone
    data["paged"] = {str(sm): paged_report(directory / f"paged-{sm}.json", sm) for sm in (70, 75)}
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path, nargs="?", default=ROOT / "titan-v/serving")
    group = p.add_mutually_exclusive_group()
    group.add_argument(
        "--audit",
        action="store_true",
        help="Inspect scheduled engine records without computing any comparison",
    )
    group.add_argument(
        "--write", action="store_true", help="Write a new summary alongside the raw directory"
    )
    args = p.parse_args()
    if args.audit:
        result = audit(args.directory)
        print(json.dumps(result, indent=2))
        if result["invalid"] or result["missing"]:
            raise SystemExit(1)
        return
    data = combined(args.directory)
    path = args.directory / "summary.json"
    if args.write:
        write_record(path, data)
    else:
        require(read(path) == data, "Summary differs from measurements")
    print("Verified", data["sessions"], "serving sessions", data["unique_outputs"])
    for label, row in data["results"].items():
        if "unsupported" in row:
            print(label, "requires sm_" + str(row["minimum_sm"]))
        else:
            print(
                label,
                row["single"]["tokens_per_s"],
                row["staggered"]["tokens_per_s"],
                row["max_temp_c"],
                row["thermal_flags"],
            )


if __name__ == "__main__":
    main()
