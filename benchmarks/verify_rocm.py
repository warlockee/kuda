"""Recompute RX 7600 XT results and exact output agreement without a GPU."""

import argparse
import json
import math
import re
import sys
from pathlib import Path
from statistics import median

if __package__:
    from . import rocm_margin, rocm_trace
    from . import rocm_qwen as suite
else:
    import rocm_margin
    import rocm_qwen as suite
    import rocm_trace

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE / "results/rocm-gfx1102"
ROUTES = ("block4", "wmma", "graph", "llama")
MODULES = {"attention", "quant", "fusion", "gguf", "prefill"}
need = suite.need


def digest(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value)


def read(path):
    if path.stat().st_size > 2 * 1024 * 1024:
        raise ValueError("Unexpected result size")
    return json.loads(path.read_bytes())


def operator_keys():
    keys = {"swiglu", "swiglu_grad_gate", "swiglu_grad_up", "gguf_q4_0", "tail_11", "tail_128"}
    keys.update(f"{op}_{d}" for op in ("rms", "residual") for d in (768, 3584))
    keys.update(f"rope_{op}_{d}" for op in "qkv" for d in (64, 128))
    for bits in (4, 5, 6, 8):
        keys.update(f"{op}_{bits}" for op in ("pack", "gather", "quantize"))
        keys.update(f"mv_{bits}_{m}" for m in (1, 2, 3, 4))
        keys.update(f"wmma_{bits}_{m}" for m in (5, 64, 65, 131))
    for dim in (32, 64, 80, 96, 128):
        keys.update((f"block_{dim}", f"decode_{dim}_1", f"decode_{dim}_7"))
    for fmt in (4, 5, 8, 41, 42, 52, 61, 62):
        keys.add(f"gguf_unpack_{fmt}")
        keys.update(f"gguf_mm_{fmt}_{m}" for m in (1, 35, 130))
    return keys


def check_device(probe):
    from kuda import _hip

    need(
        probe["arch"] == "gfx1102"
        and probe["name"] == "AMD Radeon RX 7600 XT"
        and probe["warp_size"] == 32
        and 15 * 2**30 < probe["memory_bytes"] <= 16 * 2**30,
        "Wrong GPU",
    )
    need(probe["hip"] and "rocm" in probe["torch"], "Wrong runtime")
    need(probe["source"] == _hip.fingerprint(_hip.sources()), "Changed HIP source")
    need(
        set(probe["images"]) == MODULES and all(digest(v) for v in probe["images"].values()),
        "Missing images",
    )
    errors = probe["max_abs"]
    need(errors.keys() == operator_keys(), "Incomplete numerical suite")
    for name, e in errors.items():
        need(type(e) in (float, int) and math.isfinite(e) and 0 <= e < 0.02, "Invalid error")
        if name.startswith(
            ("pack_", "gather_", "quantize_", "residual_", "gguf_unpack_", "rope_v_", "gguf_q4_0")
        ):
            need(e == 0, "Lossless comparison failed")


def check_run(record, probe, tag, mode):
    need(
        record["mode"] == mode
        and record["model"] == tag
        and record["weights"] == suite.MODELS[tag],
        "Changed model or path",
    )
    need(
        record["fixture"] == suite.FIXTURE_ID
        and record["suite"] == suite.digest(Path(suite.__file__)),
        "Changed benchmark",
    )
    need(record["gpu"] == probe["name"], "Wrong board")
    for field in ("before", "after"):
        sample = record[field]
        need(
            sample["status"] == "UNTHROTTLED"
            and 0 < sample["edge"] < 75
            and 0 < sample["hotspot"] < 90
            and 0 < sample["mem"] < 90,
            "Unexpected telemetry",
        )
    if mode == "llama":
        need(
            record["offload"] == 37 and record["flash_attention"] is False,
            "Wrong llama configuration",
        )
        need(
            digest(record["runner"])
            and any(k.startswith("libggml-hip") for k in record["libraries"])
            and all(digest(v) for v in record["libraries"].values()),
            "Missing HIP libraries",
        )
    else:
        need(
            all(record[k] == probe[k] for k in ("torch", "hip", "arch", "source", "images")),
            "Mixed ROCm builds",
        )
        need(
            record["layers"] == (24 if tag == "small" else 36)
            and 0 < record["peak_allocated"] < probe["memory_bytes"]
            and 0 < record["load_ms"] < 240000,
            "Model load",
        )
    if mode == "answers":
        prompts, _, _ = suite.reference(tag)
        rows = record["rows"]
        need(len(rows) == len(prompts), "Missing answers")
        for row, (name, _, expected) in zip(rows, prompts):
            need(
                row["case"] == name
                and row["ids"] == expected
                and row["exact"] is True
                and all(type(x) is int for x in row["ids"]),
                "Changed output",
            )
    else:
        suite.rates(record["rows"])


def collect(directory):
    probe = read(directory / "check.json")
    check_device(probe)
    if directory == ARCHIVE or (directory / "trace.json").exists():
        rocm_trace.validate(read(directory / "trace.json"), probe)
    need(suite.digest(suite.FIXTURE) == suite.FIXTURE_ID, "Fixture changed")
    stats = {}
    samples = {}
    baseline = None
    for tag in suite.MODELS:
        result = read(directory / f"{tag}-answers.json")
        check_run(result, probe, tag, "answers")
        samples[tag] = result
        if tag == "small":
            continue
        for mode in ROUTES:
            rows = []
            for order in ("a", "b"):
                rec = read(directory / f"{tag}-{mode}-{order}.json")
                check_run(rec, probe, tag, mode)
                if mode == "llama":
                    libraries = rec["runner"], rec["libraries"]
                    if baseline is None:
                        baseline = libraries
                    need(libraries == baseline, "Changed llama.cpp build")
                rows.extend(rec["rows"][suite.WARMUP :])
            predictions = rows[0]["top1"]
            need(all(row["top1"] == predictions for row in rows), "Unstable output across launches")
            times = [row["decode_ms"] for row in rows]
            stats[tag, mode] = {
                "first": median(row["first_ms"] for row in rows),
                "rate": 64000 / median(times),
                "total": median(r["first_ms"] + r["decode_ms"] for r in rows),
                "top1": predictions,
                "min_rate": 64000 / max(times),
                "max_rate": 64000 / min(times),
                "count": len(rows),
            }
        margin = directory / f"{tag}-margin.json"
        if margin.exists() or (directory == ARCHIVE and tag == "q4"):
            rocm_margin.validate(
                read(margin), stats[tag, "graph"]["top1"], stats[tag, "llama"]["top1"]
            )
    return probe, samples, stats


def show(probe, samples, stats):
    print(probe["name"], probe["arch"], probe["torch"], "HIP", probe["hip"])
    print(
        len(probe["max_abs"]),
        "operator comparisons | largest absolute difference",
        max(probe["max_abs"].values()),
    )
    for tag, result in samples.items():
        n = len(result["rows"])
        print(
            tag,
            f"{n}/{n} matched sequences | measured torch peak",
            round(result["peak_allocated"] / 2**20, 1),
            "MiB",
        )
        if tag == "small":
            continue
        answers = read(HERE / "results/fa3" / f"answers-{tag}.json")["results"]
        print(
            "  matched TITAN V sequences meeting the task rubric",
            sum(row["previous"]["correct"] for row in answers),
            "/",
            len(answers),
        )
        print(
            "  mode         first ms   decode tok/s    total ms      range         vs llama top-1"
        )
        for name in ROUTES:
            s = stats[tag, name]
            common = sum(a == b for a, b in zip(s["top1"], stats[tag, "llama"]["top1"]))
            print(
                f"  {name:10} {s['first']:10.2f} {s['rate']:14.2f} {s['total']:11.2f}"
                f"   {s['min_rate']:.2f}..{s['max_rate']:.2f}      {common}/65"
            )
        for a, b in (("block4", "wmma"), ("llama", "graph")):
            old, new = stats[tag, a], stats[tag, b]
            print(
                f"  {b} vs {a} | first {(new['first'] / old['first'] - 1) * 100:+.2f}%"
                f" | decode {(new['rate'] / old['rate'] - 1) * 100:+.2f}%"
                f" | total {(new['total'] / old['total'] - 1) * 100:+.2f}%"
            )


if __name__ == "__main__":
    sys.path.insert(0, str(HERE.parent / "src"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=ARCHIVE)
    directory = parser.parse_args().directory
    measurement = collect(directory)
    show(*measurement)
    if (directory / "trace.json").exists():
        unique, total = rocm_trace.validate(read(directory / "trace.json"), measurement[0])
        print(f"rocprofv3 | {unique} KUDA kernel names | {total} dispatches")
