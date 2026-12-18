"""Verify saved FA3 replay, kernel timing and workload records on a CPU.

Checks consistency, pinned identities, coverage and numerical gates. Running
the experiments again requires the GPUs, models and optional upstream build.
"""

import argparse
import ast
import json
import math
import re
import struct
from pathlib import Path
from statistics import median

if __package__:
    from . import ada_serving, fa3_quality, fa3_service
    from . import fa3_replay as replay
    from .verify_targets import ARCHS, CURRENT, ROOT, read, require, sha, verify_images
else:
    import ada_serving
    import fa3_quality
    import fa3_replay as replay
    import fa3_service
    from verify_targets import ARCHS, CURRENT, ROOT, read, require, sha, verify_images

DATA = ROOT / "results/fa3"
DEVICES = {70: "NVIDIA TITAN V", 75: "NVIDIA GeForce RTX 2080", 89: "NVIDIA GeForce RTX 4090"}
COMPILERS = ("kvcc", "nvcc")
CONTEXTS = ((8192, "fp16"), (8192, "fp8"), (40960, "fp8"))
SIGNATURES = sorted(
    (
        "flash_attn_func",
        "flash_attn_qkvpacked_func",
        "flash_attn_varlen_func",
        "flash_attn_combine",
        "flash_attn_with_kvcache",
        "get_scheduler_metadata",
    )
)


def expected_records():
    yield from ("reference", "vllm")
    for name in ("q4", "q6"):
        yield "llama-" + name
        yield "sampler-" + name
        yield "quality-" + name
        yield "answers-" + name
        yield "crossover-" + name
        for capacity in (8192, 40960):
            yield f"cache-{name}-{capacity}"
        for comp in COMPILERS:
            for mode in ("fp16", "fp8"):
                yield f"paired-{comp}-{name}-{mode}"
        for n in (2048, 8128):
            yield f"kv-{name}-{n}"
        for capacity, mode in CONTEXTS:
            yield f"context-{name}-{capacity}-{mode}"
    for comp in COMPILERS:
        for name in ("q4", "q6", "whisper"):
            yield f"model-{comp}-{name}"
        for kind in ada_serving.KINDS:
            yield f"ada-{kind}-{comp}"
        for sm in DEVICES:
            for kind in ("replay", "bench", "inside", "probe", "splits"):
                yield f"{kind}-{comp}-{sm}"


def shape_list():
    # Only read the literal fixture list. The benchmark itself imports torch.
    tree = ast.parse((ROOT / "bench_fa3.py").read_bytes())
    return next(
        ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "SHAPES" for target in node.targets)
    )


def identity(record, suite, sm, compiler=None):
    require((record["sm"], record["device"]) == (sm, DEVICES[sm]), "Unexpected GPU")
    require(
        record["suite_sha256"] == replay.sha((ROOT / (suite + ".py")).read_bytes()),
        f"Changed {suite}",
    )
    runtime = ("2.16.0+cu132", "13.2") if sm == 89 else ("2.16.0+ku129.multi.kv135", "12.9")
    require((record["torch"], record["cuda"]) == runtime, "Runtime mismatch")
    if compiler:
        data = read(CURRENT / f"{compiler}.json")["targets"][f"sm_{sm}"]["modules"]
        images = {name: data[name]["sha256"] for name in ("attention", "fa3")}
        require(
            record["images"] == {**images, "compiler": compiler}, f"Kernel mismatch {sm}/{compiler}"
        )


def upstream(record):
    require(
        record["upstream"] == replay.UPSTREAM and record["interface_sha256"] == replay.INTERFACE,
        "Wrong upstream",
    )
    sha(record["extension_sha256"])
    require(record["signatures"] == SIGNATURES, "Python entry points")


def number(x):
    return type(x) in (float, int) and math.isfinite(x)


def tokens(values, count):
    return (
        isinstance(values, list)
        and len(values) == count
        and all(type(v) is int and v >= 0 for v in values)
    )


def check_accuracy(record, reference, *, fp64_only=False):
    action = "capture" if record is reference else "check" if fp64_only else "replay"
    require(record["action"] == action, "Wrong comparison type")
    for key in ("inputs_sha256", "outputs_sha256"):
        sha(record[key])
    require(record["inputs_sha256"] == reference["inputs_sha256"], "Different replay inputs")
    require(record["bytes"] == reference["bytes"] > 0, "Payload size")
    if action == "replay":
        require(record["reference_sha256"] == reference["outputs_sha256"], "Different reference")
    cases = list(replay.cases())
    require(set(record["results"]) == {c[0] for c in cases} and len(cases) == 40, "Coverage")
    for label, dtype, op, _ in cases:
        row = record["results"][label]
        expected = {"fp64", "upstream"} if action == "replay" else {"fp64"}
        require(isinstance(row, dict) and set(row) == expected, f"Comparison {label}")
        for stats in row.values():
            fields = {"out", "lse", "dq", "dk", "dv"} if op == "grad" else {"out", "lse"}
            require(isinstance(stats, dict) and set(stats) == fields, f"Outputs {label}")
            for name, values in stats.items():
                require(isinstance(values, list) and len(values) == 2, f"Statistics {label}")
                error, fraction = values
                require(
                    number(error) and error >= 0 and number(fraction) and 0 <= fraction <= 1,
                    f"Tolerance {label}",
                )
                require((error == 0) == (fraction == 0), f"Zero error {label}")
                tol = replay.TOL["float32" if name == "lse" else dtype]
                # The element with the largest relative tolerance use cannot
                # have a larger absolute error than the reported maximum.
                require(error >= fraction * tol - 1e-14, f"Error scale {label}")


def independent_run(path):
    """Summarize an external check without accepting it as an archived measurement."""

    def unique(pairs):
        data = dict(pairs)
        require(len(data) == len(pairs), "Duplicate JSON key")
        return data

    require(path.is_file(), "Expected a regular file")
    with path.open("rb") as source:
        payload = source.read(256 * 1024 + 1)
    require(len(payload) <= 256 * 1024, "Unexpected file size")
    run = json.loads(payload, object_pairs_hook=unique)
    ref_path = DATA / "reference.json"
    require(
        f"{replay.sha(ref_path.read_bytes())}  reference.json"
        in (DATA / "SHA256SUMS").read_text("ascii").splitlines(),
        "Reference checksum",
    )
    ref = read(ref_path)
    identity(ref, "fa3_replay", 89)
    upstream(ref)
    check_accuracy(ref, ref)
    fields = {
        "torch",
        "cuda",
        "device",
        "sm",
        "action",
        "suite_sha256",
        "results",
        "images",
        "inputs_sha256",
        "outputs_sha256",
        "bytes",
    }
    if run["action"] == "replay":
        fields.add("reference_sha256")
    require(set(run) == fields and run["suite_sha256"] == ref["suite_sha256"], "Run format")
    sm, images = run["sm"], run["images"]
    require(type(sm) is int and sm in ARCHS, "Unsupported architecture")
    require(isinstance(run["device"], str) and run["device"].strip(), "Missing GPU name")
    require(type(run["bytes"]) is int, "Byte count")
    torch = re.match(r"^([0-9]{1,3}\.[0-9]{1,3}(?:\.[0-9]{1,3})?)", run["torch"])
    require(torch and re.fullmatch(r"[0-9]{1,3}\.[0-9]{1,3}", run["cuda"]), "Runtime versions")
    require(set(images) == {"attention", "fa3", "compiler"}, "Kernel manifest")
    compiler = images["compiler"]
    require(compiler in (*COMPILERS, "nvcc-volta"), "Unexpected compiler")
    manifest = "nvcc" if compiler == "nvcc-volta" else compiler
    known = read(CURRENT / f"{manifest}.json")["targets"][f"sm_{sm}"]["modules"]
    for name in ("attention", "fa3"):
        sha(images[name])
    check_accuracy(run, ref, fp64_only=run["action"] == "check")
    # Only emit bounded numeric metadata, known enums, a digest and derived statistics.
    # Never copy a device string, build suffix, local path, prompt or log into the summary.
    comparisons = {}
    rows = list(run["results"].values())
    for key in sorted(rows[0]):
        comparisons[key] = {
            "max_tolerance_fraction": max(v[1] for r in rows for v in r[key].values()),
            "max_abs_output": max(r[key]["out"][0] for r in rows),
        }
    return {
        "scope": "independent_run",
        "run_sha256": replay.sha(payload),
        "sm": sm,
        "torch": torch[1],
        "cuda": run["cuda"],
        "compiler": compiler,
        "matches_published_images": all(
            images[k] == known[k]["sha256"] for k in ("attention", "fa3")
        ),
        "cases": len(rows),
        "comparisons": comparisons,
    }


def check_probe(record, reference, probes):
    upstream(record)
    require(record["extension_sha256"] == reference["extension_sha256"], "Probe extension")
    items = record["results"]
    require(set(items) == {"float16", "bfloat16", "qv", "e4m3"}, "Capability probe coverage")
    for case, item in items.items():
        stamp = item["input_sha256"]
        sha(stamp)
        require(probes.setdefault(case, stamp) == stamp, "Different probe input")
        guard = None
        if record["sm"] < 80:
            guard = "FlashAttention only supports Ampere GPUs or newer."
        elif case == "qv":
            guard = "Only Hopper supports different V headdim"
        elif case == "e4m3":
            guard = "FlashAttention on Ampere/Ada cards only supports fp16 and bf16 data type"
        require(item.get("guard") == guard, "Unexpected upstream response")
        require(item["auto"] == ("kuda" if guard else "upstream"), "Unexpected probe routing")
        require(("upstream_fp64" in item) == (guard is None), "Probe reference availability")
        for key in ["kuda_fp64"] + ([] if guard else ["upstream_fp64"]):
            require(set(item[key]) == {"out", "lse"}, "Probe output coverage")
            for delta, fraction in item[key].values():
                require(
                    number(delta)
                    and delta >= 0
                    and number(fraction)
                    and 0 <= fraction <= 1
                    and (delta == 0) == (fraction == 0),
                    "Probe tolerance",
                )


def check_bench(record, reference, inputs):
    ada = record["sm"] == 89
    if ada:
        upstream(record)
        require(
            record["extension_sha256"] == reference["extension_sha256"], "Reference extension drift"
        )
    else:
        require("upstream" not in record, "Unexpected upstream timing")
    require((record["rounds"], record["steps"]) == (11, 5), "Timing protocol")
    shapes = shape_list()
    require([tuple(x["shape"]) for x in record["results"]] == list(shapes), "Benchmark coverage")
    for row in record["results"]:
        op, tag, n, h, g, d, dv = row["shape"]
        key = tuple(row["shape"])
        cache = op.startswith("cache")
        fp8 = tag == "float8_e4m3fn"
        qv = op == "qv"
        m = (4 if op == "cache-verify" else 1) if cache else n
        size = m * h * d + n * g * (d + dv) + (m * h * dv if qv else 0)
        require(row["input_bytes"] == size * (1 if fp8 else 2), f"Storage {key}")
        sha(row["input_sha256"])
        stamp = (row["input_sha256"], row["kernel"])
        require(
            inputs.setdefault(key, stamp) == stamp and stamp[1], f"Different input or kernel {key}"
        )
        ordinary = not (fp8 or qv)
        require(
            row["auto"] == ("upstream" if ada and ordinary and not cache else "kuda"),
            f"Routing {key}",
        )
        paths = {"kuda", "previous" if ordinary else "rows"}
        if fp8:
            paths.add("fp16")
        if ada and ordinary:
            paths.add("upstream")
        if not qv and tag != "bfloat16" and (n, h) == (1024, 8):
            paths.update(("plain", "prefetch", "double"))
        errors = row["max_abs_vs_kuda"]
        # The live test uses elementwise atol + rtol * |reference|. This
        # fixed fixture also met the stricter absolute bound below.
        limit = replay.TOL["float16" if tag == "float16" else "bfloat16"]
        require(
            set(errors) == paths
            and errors["kuda"] == 0
            and all(number(e) and 0 <= e <= limit for e in errors.values()),
            f"Numerical check {key}",
        )
        modes = {"eager_us"} if op == "cache" else {"graph_us", "eager_us"}
        require({k for k in row if k.endswith("_us")} == modes, f"Timing modes {key}")
        for mode in modes:
            require(set(row[mode]) == paths, f"Timing paths {key}")
            for values in row[mode].values():
                require(
                    len(values) == 11 and all(number(x) and x > 0 for x in values),
                    f"Bad timer {key}",
                )


def check_chain(record, benchmark):
    require((record["rounds"], record["length"]) == (11, 16), "Graph chain protocol")
    require(record["fixtures_sha256"] == benchmark["suite_sha256"], "Different chain fixtures")
    for key in (
        "torch",
        "cuda",
        "sm",
        "device",
        "images",
        "upstream",
        "interface_sha256",
        "extension_sha256",
        "signatures",
    ):
        require(record.get(key) == benchmark.get(key), f"Graph chain mismatch in {key}")
    sources = [r for r in benchmark["results"] if "graph_us" in r]
    require(len(record["results"]) == len(sources) == 19, "Graph chain coverage")
    for row, source in zip(record["results"], sources, strict=True):
        for key in ("shape", "kernel", "auto", "input_bytes", "input_sha256", "max_abs_vs_kuda"):
            require(row[key] == source[key], f"Different graph chain {key}")
        samples = row["inside_us"]
        errors = row["max_abs_vs_kuda"]
        require(set(samples) == set(source["graph_us"]) == set(errors), "Graph chain paths")
        require(
            errors["kuda"] == 0 and all(number(e) and e >= 0 for e in errors.values()),
            "Graph chain errors",
        )
        for values in samples.values():
            require(
                len(values) == 11 and all(number(x) and x > 0 for x in values),
                "Graph chain timing",
            )


def check_model(record, workload, pairs):
    require(record["workload"] == workload and record["rounds"] == 12, "Workload protocol")
    sha(record["weights_sha256"])
    speech = workload == "whisper"
    if not speech:
        sha(record["tokenizer_sha256"])
    labels = ["en", "zh"] if speech else [128, 1024, 2048]
    require([r["case"] for r in record["results"]] == labels, "Workload coverage")
    for row in record["results"]:
        label = row["case"]
        sha(row["input_sha256"])
        stamp = (record["weights_sha256"], record.get("tokenizer_sha256"), row["input_sha256"])
        require(pairs.setdefault((workload, label), stamp) == stamp, "Different input or weights")
        require(sorted(row["first"]) == [0] * 6 + [1] * 6, "Unbalanced timing order")
        require(
            len(row["start_c"]) == 14
            and all(type(t) is int and 0 < t < 77 for t in row["start_c"]),
            "Start temperatures",
        )
        times = row["ms"]
        require(set(times) == {"previous", "fa3"}, "Missing paired run")
        for samples in times.values():
            require(len(samples) == 12, "Missing sample")
            for sample in samples:
                require(
                    len(sample) == 3 and all(number(t) and t > 0 for t in sample),
                    "Invalid model timing",
                )
                if not speech:
                    require(abs(sample[0] + sample[1] - sample[2]) < 0.00002, "Inconsistent total")
        if speech:
            require(
                row["metrics"] == ["encoder_and_cross_kv", "model", "waveform_to_text"],
                "Speech metrics",
            )
            require(
                row["encoder_calls"] == [12, 12] and row["encoder_graphs"] == [1, 1],
                "Whisper graph coverage",
            )
            require(row["sample_count"] == {"en": 176000, "zh": 67263}[label], "Waveform length")
            require(set(row["ids"]) == set(times) == set(row["quality"]), "Missing transcription")
            ids = row["ids"]["fa3"]
            require(
                ids == row["ids"]["previous"] and ids and tokens(ids, len(ids)),
                "Different transcript",
            )
            expected = (
                {"errors": 0, "words": 22, "wer": 0}
                if label == "en"
                else {"errors": 0, "characters": 13, "cer": 0}
            )
            require(all(x == expected for x in row["quality"].values()), "Transcript error")
        else:
            require(
                row["metrics"] == ["first", "decode", "total"] and row["decode_steps"] == 64,
                "Qwen metrics",
            )
            require(row["prefill_graphs"] == [1, 1], "Qwen graph coverage")
            predictions = row["top1"]
            require(
                set(predictions) == set(times) and all(tokens(x, 65) for x in predictions.values()),
                "Token coverage",
            )
            require(
                row["top1_equal"] == sum(x == y for x, y in zip(*predictions.values())) == 65,
                "Token comparison",
            )
            require(
                number(row["max_logit_abs_first"]) and row["max_logit_abs_first"] >= 0,
                "Logit difference",
            )


def check_control(record, workload, pairs):
    require(record["llama_cpp"] == "f48d38cc2985ac28cab5e6414623ddaedcee496d", "llama.cpp revision")
    require(
        record["source_sha256"] == replay.sha((ROOT / "llama_runner.cpp").read_bytes()),
        "llama.cpp runner",
    )
    sha(record["runner_sha256"])
    require("libggml-cuda.so.1" in record["libraries"], "llama.cpp CUDA library")
    for value in record["libraries"].values():
        sha(value)
    require(record["workload"] == workload, "Baseline model")
    require([x["case"] for x in record["results"]] == [128, 1024, 2048], "Baseline coverage")
    for row in record["results"]:
        stamp = (record["weights_sha256"], record["tokenizer_sha256"], row["input_sha256"])
        require(stamp == pairs[workload, row["case"]], "Model or token mismatch")
        require(tokens(row["top1"], 65) and len(row["ms"]) == 12, "Baseline trials")
        require(
            len(row["start_c"]) == 3 and all(0 < v < 68 for v in row["start_c"]), "Baseline starts"
        )
        for a, b, t in row["ms"]:
            require(
                all(number(v) and v > 0 for v in (a, b, t)) and abs(a + b - t) < 1e-6,
                "Baseline latency",
            )


def check_llama(record, workload, pairs, routing):
    check_control(record, workload, pairs)
    require([x["set"] for x in record["routing"]] == ["mixed", "challenge"], "Routing sets")
    for row in record["routing"]:
        name = row["set"]
        fixture = ROOT / "fixtures" / f"route-{name}.jsonl"
        require(replay.sha(fixture.read_bytes()) == row["fixture_sha256"], "Routing fixture")
        labels = ["BILLING", "TECH", "SALES"]
        targets = [
            labels.index(json.loads(line)["label"])
            for line in fixture.read_text(encoding="utf-8").splitlines()
        ]
        require(
            targets == row["targets"]
            and tokens(row["tokens"], len(targets))
            and all(0 < v <= 512 for v in row["tokens"]),
            "Routing labels",
        )
        require(tokens(row["keys"], 3) and len(set(row["keys"])) == 3, "Routing candidate IDs")
        starts = row["llama_start_c"]
        require(
            len(starts) * 18 == len(targets) and all(type(t) is int and 0 < t < 68 for t in starts),
            "Routing temperatures",
        )
        sha(row["prompt_sha256"])
        prompt = (row["prompt_sha256"], row["keys"], row["tokens"])
        require(routing.setdefault(name, prompt) == prompt, "Different routing prompts")
        require(
            set(row["ms"])
            == set(row["selected"])
            == set(row["correct"])
            == {"llama", "fa3", "previous"},
            "Routing methods",
        )
        for method, selected in row["selected"].items():
            count = sum(x == y for x, y in zip(targets, selected, strict=True))
            require(
                tokens(selected, len(targets))
                and count == row["correct"][method]
                and set(selected) <= {0, 1, 2},
                "Route choices",
            )
            samples = row["ms"][method]
            require(
                len(samples) == 2
                and all(
                    len(s) == len(targets) and all(number(x) and x > 0 for x in s) for s in samples
                ),
                "Route timings",
            )


def check_sampler(record, control, pairs):
    check_control(record, control["workload"], pairs)
    for key in ("runner_sha256", "source_sha256", "libraries", "images", "torch", "cuda"):
        require(record[key] == control[key], f"Sampler changed {key}")
    require(record["sampler"] == "llama_sampler_init_greedy", "Sampling method")
    row = record["generation"]
    require(
        row["question"]
        == (
            "Return one JSON array containing the integers 1 through 24 in ascending order. "
            "Do not include Markdown or any other text."
        ),
        "Free prompt",
    )
    require(
        row["limit"] == 96 and tokens(row["stop"], 2) and len(set(row["stop"])) == 2,
        "Generation settings",
    )
    ids = row["prompt_ids"]
    require(
        ids
        and tokens(ids, len(ids))
        and replay.sha(struct.pack(f"<{len(ids)}q", *ids)) == row["input_sha256"],
        "Prompt token hash",
    )
    require(
        row["prefill_graphs"] == [1, 1] and sorted(row["first"]) == [0] * 6 + [1] * 6,
        "Generation order",
    )
    for key, count, ceiling in (("start_c", 14, 77), ("llama_start_c", 3, 68)):
        require(
            len(row[key]) == count and all(type(x) is int and 0 < x < ceiling for x in row[key]),
            "Generation temperatures",
        )
    for key in ("ms", "ids", "valid", "text"):
        require(set(row[key]) == {"previous", "fa3", "llama"}, "Incomplete free generation")
    for path, output in row["ids"].items():
        require(2 <= len(output) <= 96 and tokens(output, len(output)), "Generation tokens")
        require(
            not set(output[:-1]).intersection(row["stop"])
            and (output[-1] in row["stop"] or len(output) == 96),
            "Stop rule",
        )
        require(len(row["ms"][path]) == 12, "Generation samples")
        for a, b, total in row["ms"][path]:
            require(
                all(number(x) and x > 0 for x in (a, b, total)) and abs(a + b - total) < 2e-5,
                "Generation latency",
            )
        try:
            answer = json.loads(row["text"][path])
        except ValueError:
            answer = None
        valid = answer == list(range(1, 25)) and all(type(x) is int for x in answer)
        require(row["valid"][path] is valid, "Generation scoring")
    for path, ids in row["ids"].items():
        for other, tokens_out in row["ids"].items():
            if ids == tokens_out:
                require(row["text"][path] == row["text"][other], "Same IDs, different text")
    return row["input_sha256"]


def check_kv(run, label, prompt, pairs, stamps):
    require(run["workload"] == label and run["prompt"] == prompt, "Cached prompt")
    require(
        (run["capacity"], run["steps"], run["geometry"]) == (8192, 64, [36, 8, 128]), "KV shape"
    )
    weights, tokenizer, fixture = pairs[label, 2048]
    require((run["weights_sha256"], run["tokenizer_sha256"]) == (weights, tokenizer), "KV weights")
    sha(run["input_sha256"])
    require(
        stamps.setdefault(prompt, run["input_sha256"]) == run["input_sha256"], "KV fixture drift"
    )
    if prompt == 2048:
        require(fixture == run["input_sha256"], "KV prompt mismatch")
    rows = run["results"]
    require(
        [row["mode"] for row in rows] == ["legacy", "fp16", "fp8", "fp8", "fp16", "legacy"],
        "KV order",
    )
    top1 = {}
    for row in rows:
        mode = row["mode"]
        b = 36 * 2 * 8 * 8192 * 128 * (1 if mode == "fp8" else 2)
        resident = row["model_and_inputs_bytes"]
        session = row["session_bytes"]
        require(row["cache_bytes"] == b and session >= b and type(session) is int, "KV allocation")
        require(
            type(resident) is int
            and resident > 0
            and all(
                type(row[k]) is int and resident + session <= row[k] <= 12 * 2**30
                for k in ("prefill_peak_bytes", "decode_peak_bytes")
            ),
            "PyTorch peak allocation",
        )
        require(
            len(row["start_c"]) == 9 and all(type(v) is int and 0 < v < 77 for v in row["start_c"]),
            "KV temperatures",
        )
        require(
            len(row["ms"]) == 6 and all(number(t) and t > 0 for t in row["ms"]), "KV decode times"
        )
        require(
            row["first"] == rows[0]["first"] and row["identical_prompt_logits"] is True,
            "Cache changed prompt logits",
        )
        ids = row["top1"]
        require(tokens(ids, 64) and top1.setdefault(mode, ids) == ids, "KV output stability")
        require(
            row["top1_equal"] == sum(x == y for x, y in zip(ids, top1["legacy"], strict=True)),
            "KV agreement",
        )
        metrics = [row[k] for k in ("max_logit_abs", "mean_logit_abs", "mean_kl_nats")]
        require(
            all(number(v) for v in metrics)
            and metrics[0] >= metrics[1] >= 0
            and metrics[2] >= -1e-12,
            "Logit quality",
        )
        if mode == "legacy":
            require(not any(metrics), "Control logits changed")


def check_context(run, label, capacity, mode, pairs):
    n = capacity - 64
    weights, tokenizer, _ = pairs[label, 2048]
    require(
        (run["workload"], run["mode"], run["capacity"], run["document_tokens"])
        == (label, mode, capacity, n),
        "Context case",
    )
    require(
        (run["weights_sha256"], run["tokenizer_sha256"]) == (weights, tokenizer), "Context inputs"
    )
    require((run["chunk_size"], run["max_length"]) == (1024, 40960), "Chunked prefill settings")
    q = run["question_ids"]
    require(
        tokens(q, 33)
        and replay.sha(struct.pack("<33q", *q))
        == "effdcdb906caf763b41b9873f797a6d3d059cc35baa2763f43c954396ef62f3d"
        and run["stop"] == [151645, 151643],
        "Question must follow the document",
    )
    entries = 2 * 36 * 8 * capacity * 128
    resident, session = run["weights_resident_bytes"], run["session_bytes"]
    require(
        type(resident) is type(session) is int
        and resident > 0
        and run["cache_bytes"] == entries * (1 if mode == "fp8" else 2) <= session
        and run["hidden_bytes"] == n * 4096 * 2
        and run["fp16_floor_bytes"] == resident + 2 * entries + n * 4096 * 2,
        "Context memory accounting",
    )
    rows = run["results"]
    require(len(rows) == 2, "Context controls")
    require(
        rows[0]["without_city_sha256"] == rows[1]["without_city_sha256"]
        and rows[0]["document_sha256"] != rows[1]["document_sha256"],
        "Document pair",
    )
    for row, city, city_id in zip(rows, ("Oslo", "Rome"), (57858, 21718), strict=True):
        sha(row["document_sha256"])
        sha(row["without_city_sha256"])
        require(
            (row["expected"], row["city_index"], row["city_id"])
            == (city, 2739 if capacity == 8192 else 13644, city_id),
            "Changed city",
        )
        ids = row["answer_ids"]
        require(
            1 <= len(ids) <= 12
            and tokens(ids, len(ids))
            and (len(ids) == 12 or ids[-1] in run["stop"])
            and not set(ids[:-1]).intersection(run["stop"])
            and row["tokens_in_cache"] == n + len(q) + len(ids) - 1 <= capacity,
            "Context answer positions",
        )
        require(row["correct"] is (row["text"].strip() == city), "Context score")
        require(
            len(row["start_c"]) == 18
            and all(type(c) is int and 0 < c < 77 for c in row["start_c"]),
            "Layer temperature samples",
        )
        require(
            all(
                type(row[k + "_peak_bytes"]) is type(row[k + "_reserved_bytes"]) is int
                and resident + session
                <= row[k + "_peak_bytes"]
                <= row[k + "_reserved_bytes"]
                <= run["gpu_bytes"]
                for k in ("prefill", "decode")
            )
            and 11 * 2**30 < run["gpu_bytes"] <= 12 * 2**30,
            "Context peak",
        )
    return tuple((item["document_sha256"], item["without_city_sha256"]) for item in rows)


def check_quality(run, name, pairs, prompts, show):
    weights, tokenizer, _ = pairs[name, 2048]
    require(
        run["workload"] == name
        and run["weights_sha256"] == weights
        and run["tokenizer_sha256"] == tokenizer,
        "Quality model",
    )
    require(
        (run["capacity"], run["limit"], run["stop"]) == (8192, 48, [151645, 151643]),
        "Quality limits",
    )
    modes = fa3_quality.MODES
    results = run["results"]
    require(len(results) == len(fa3_quality.CASES) == 16, "Quality cases")
    for row, (key, _, expected) in zip(results, fa3_quality.CASES, strict=True):
        ids, methods = row["input"], row["modes"]
        require(
            (row["case"], row["target"]) == (key, expected)
            and tuple(methods) == modes
            and 0 < len(ids) < 256
            and tokens(ids, len(ids))
            and all(i < 151936 for i in ids)
            and prompts.setdefault(key, ids) == ids,
            "Quality prompt",
        )
        base = methods["legacy"]["ids"]
        texts = {}
        for mode, result in methods.items():
            generated, teacher = result["ids"], result["top1"]
            kl, err = result["kl_nats"], result["max_abs"]
            require(
                1 <= len(generated) <= 48
                and tokens(generated, len(generated))
                and (len(generated) == 48 or generated[-1] in run["stop"])
                and not set(generated[:-1]).intersection(run["stop"])
                and tokens(teacher, len(base))
                and all(i < 151936 for i in generated + teacher)
                and generated[0] == teacher[0] == base[0],
                "Quality decisions",
            )
            require(
                0 < result["start_c"] < 77
                and number(err)
                and err >= 0
                and len(kl) == len(base)
                and kl[0] == 0
                and all(number(x) and x >= -1e-12 for x in kl),
                "Quality scores",
            )
            if mode == "legacy":
                require(teacher == base and err == 0 and not any(kl), "Quality control")
            for token, actual, fixed in zip(base, generated, teacher):
                require(actual == fixed, "Generation and replay disagree on shared prefix")
                if token != actual:
                    break
            text = result["text"]
            require(
                result["correct"] is fa3_quality.score(text, expected)
                and texts.setdefault(tuple(generated), text) == text,
                "Quality answer",
            )
    if show:
        for key in modes:
            rows = [r["modes"][key] for r in results]
            scores = [v for row in rows for v in row["kl_nats"][1:]]
            print(
                name,
                key,
                sum(r["correct"] for r in rows),
                "of 16 scored,",
                sum(
                    r["ids"] == s["modes"]["legacy"]["ids"]
                    for r, s in zip(rows, results, strict=True)
                ),
                "identical, mean KL excluding prompt",
                sum(scores) / len(scores) if scores else None,
            )


def check_answers(run, base, sample, show):
    common = (
        "llama_cpp",
        "libraries",
        "runner_sha256",
        "source_sha256",
        "weights_sha256",
        "tokenizer_sha256",
        "images",
        "workload",
    )
    require(all(run[key] == base[key] for key in common), "Answer control changed")
    require(
        run["fixture_sha256"] == sample["suite_sha256"]
        and run["limit"] == sample["limit"]
        and run["stop"] == sample["stop"]
        and len(run["results"]) == len(sample["results"]),
        "Answer fixture",
    )
    for row, case in zip(run["results"], sample["results"], strict=True):
        require(
            all(row[k] == case[k] for k in ("case", "input", "target")),
            "Answer prompt",
        )
        texts = {tuple(x["ids"]): x["text"] for x in case["modes"].values()}
        for name in ("llama", "previous"):
            part = row[name]
            ids, text = part["ids"], part["text"]
            require(
                tokens(ids, len(ids))
                and 0 < len(ids) <= run["limit"]
                and all(i < 151936 for i in ids)
                and (len(ids) == run["limit"] or ids[-1] in run["stop"])
                and not set(ids[:-1]).intersection(run["stop"])
                and number(part["start_c"])
                and 0 < part["start_c"] < 77,
                "Answer generation",
            )
            require(
                isinstance(text, str)
                and part["correct"] is fa3_quality.score(text, row["target"])
                and texts.setdefault(tuple(ids), text) == text,
                "Answer scoring",
            )
    if show:
        for name in ("llama", "previous"):
            scores = [r[name] for r in run["results"]]
            print(
                run["workload"],
                name,
                sum(row["correct"] for row in scores),
                "of 16 scored,",
                sum(
                    r["ids"] == s["modes"]["legacy"]["ids"]
                    for r, s in zip(scores, sample["results"], strict=True)
                ),
                "identical",
            )


def check_splits(run, hashes, show):
    require(
        run["adapter_sha256"] == replay.sha((ROOT.parent / "src/kuda/_fa3_decode.py").read_bytes())
        and (run["layers"], run["passes"], run["repeats"]) == (4, 11, 3),
        "Partition workload",
    )
    counts = [16, 8, 10, 12, 20, 24, 30, 32, 40, 48, 60, 64, 80, 96]
    cases = [(kind, n) for kind in ("fp16", "fp8") for n in (256, 2048, 8128, 40928)]
    require(len(run["results"]) == len(cases), "Partition coverage")
    for result, (mode, n) in zip(run["results"], cases, strict=True):
        digest = result["inputs_sha256"]
        sha(digest)
        capacity = 8192 if n <= 8192 else 40960
        require(
            (result["mode"], result["length"], result["capacity"]) == (mode, n, capacity)
            and hashes.setdefault(capacity, digest) == digest
            and len(set(hashes.values())) == len(hashes),
            "Partition inputs",
        )
        measurements = result["measurements"]
        require([v["splits"] for v in measurements] == counts, "Partition sweep")
        for option in measurements:
            require(
                len(option["us"]) == 11 and all(number(t) and t > 0 for t in option["us"]),
                "Partition timing",
            )
            require(
                number(option["max_abs"])
                and number(option["scaled"])
                and 0 <= option["scaled"] <= option["max_abs"]
                and option["scaled"] <= (0.003 if mode == "fp16" else 0.02),
                "Partition accuracy",
            )
        if show:
            best = min(measurements, key=lambda x: median(x["us"]))
            print(
                run["sm"],
                run["images"]["compiler"],
                mode,
                n,
                "splits 16",
                round(median(measurements[0]["us"]), 2),
                "us, lowest median",
                best["splits"],
                round(median(best["us"]), 2),
                "us",
            )


def check_partitions(run, mode, cached, sweep, show):
    control = cached[8128]
    selection = read(sweep)
    sweep_row = next(r for r in selection["results"] if r["length"] == 8128 and r["mode"] == mode)
    candidate = min(sweep_row["measurements"][1:], key=lambda x: median(x["us"]))["splits"]
    require(
        run["sweep_sha256"] == replay.sha(sweep.read_bytes())
        and run["partitions"] == [16, candidate]
        and run["images"] == selection["images"],
        "Paired split selection",
    )
    require(
        all(
            run[k] == control[k]
            for k in ("workload", "weights_sha256", "tokenizer_sha256", "capacity")
        )
        and run["mode"] == mode
        and run["cache_bytes"] == control["results"][1 if mode == "fp16" else 2]["cache_bytes"]
        and run["prefill_chunk"] == 1024
        and run["identical_prompt"] is True,
        "Paired cache inputs",
    )

    def temps(values, count):
        return len(values) == count and all(type(x) is int and 0 < x < 77 for x in values)

    require(
        len(run["prefill_c"]) == 2 and all(temps(c, 18) for c in run["prefill_c"]),
        "Paired prefill",
    )
    require([r["prompt"] for r in run["results"]] == [8128, 2048], "Paired lengths")
    for row in run["results"]:
        n = row["prompt"]
        require(
            row["input_sha256"] == cached[n]["input_sha256"]
            and temps(row["start_c"], 14)
            and tokens(row["first"], 12)
            and sorted(row["first"]) == [0] * 6 + [1] * 6,
            "Paired crossover",
        )
        require(
            len(row["ms"]) == 2
            and all(len(ms) == 12 and all(number(t) and t > 0 for t in ms) for ms in row["ms"]),
            "Paired latency",
        )
        require(
            len(row["top1"]) == 2
            and all(tokens(ids, 64) and max(ids) < 151936 for ids in row["top1"])
            and row["top1_equal"] == sum(a == b for a, b in zip(*row["top1"], strict=True)),
            "Paired token comparison",
        )
        require(
            all(number(row[k]) for k in ("max_logit_abs", "mean_logit_abs", "mean_kl_nats"))
            and 0 <= row["mean_logit_abs"] <= row["max_logit_abs"]
            and row["mean_kl_nats"] >= -1e-12,
            "Paired logits",
        )
        if show:
            a, b = map(median, row["ms"])
            faster = sum(x > y for x, y in zip(*row["ms"], strict=True))
            print(
                run["images"]["compiler"],
                run["workload"],
                mode,
                n,
                "splits",
                run["partitions"],
                [round(64000 / t, 2) for t in (a, b)],
                "tok/s",
                faster,
                "of 12 faster,",
                row["top1_equal"],
                "of 64 equal",
            )


def check_crossover(run, paired, control, show):
    modules = read(CURRENT / "nvcc.json")["targets"]["sm_70"]["modules"]
    require(
        run["cache"]["modules"] == {k: v["sha256"] for k, v in modules.items()},
        "Crossover modules",
    )
    sha(run["cache"]["bridge"])
    require(
        all(
            run[k] == control[k]
            for k in (
                "llama_cpp",
                "libraries",
                "runner_sha256",
                "source_sha256",
                "workload",
                "weights_sha256",
                "tokenizer_sha256",
                "capacity",
            )
        )
        and run["helpers"]
        == {
            name: replay.sha((ROOT / name).read_bytes())
            for name in ("fa3_llama_cache.py", "fa3_partitions.py", "fa3_models.py", "fixture.py")
        },
        "Crossover source or inputs",
    )
    fixed = control["results"][0]["replay"][1]
    split = paired["results"][0]
    require(
        run["mode"] == paired["mode"] == "fp16"
        and run["sweep_sha256"] == paired["sweep_sha256"]
        and run["splits"] == paired["partitions"][1]
        and run["images"] == paired["images"]
        and run["prompt"] == split["prompt"] == fixed["prompt"] == 8128
        and run["input_sha256"] == split["input_sha256"] == fixed["input_sha256"]
        and run["chunks"] == {"kuda": 1024, "llama": 512}
        and (run["warmups"], run["trials"]) == (2, 6),
        "Crossover configuration",
    )
    first = ["kuda", "llama"] if run["workload"] == "q4" else ["llama", "kuda"]
    plan = first + first[::-1] + first[::-1] + first
    rows = run["results"]
    require([row["engine"] for row in rows] == plan, "Crossover order")
    times = {"llama": [], "kuda": []}
    outputs = {"llama": fixed["top1"], "kuda": split["top1"][1]}
    for row in rows:
        engine = row["engine"]
        require(
            row["cache_bytes"] == paired["cache_bytes"]
            and type(row["start_c"]) is int
            and 0 < row["start_c"] < 68
            and len(row["prefill_c"]) == (18 if engine == "kuda" else 16)
            and len(row["trial_c"]) == 8
            and all(type(c) is int and 0 < c < 77 for c in row["prefill_c"] + row["trial_c"]),
            "Crossover cache or temperatures",
        )
        require(
            type(row["first"]) is int
            and row["first"] == fixed["first"]
            and tokens(row["top1"], 64)
            and row["top1"] == outputs[engine],
            "Crossover first token or continuation",
        )
        ms = row["ms"]
        require(
            len(ms) == 6 and all(number(v) and v > 0 for v in ms),
            "Crossover latency",
        )
        times[engine].append(ms)
    if show:
        rate = {k: round(64000 / median(t for row in v for t in row), 2) for k, v in times.items()}
        wins = sum(
            median(k) < median(l) for k, l in zip(times["kuda"], times["llama"], strict=True)
        )
        print("crossover", run["workload"], rate, f"{wins}/4 lower KUDA medians")


def check_llama_cache(run, base, capacity, kv, retrieval, runners, show):
    for key in ("workload", "weights_sha256", "tokenizer_sha256", "llama_cpp", "libraries"):
        require(run[key] == base[key], "llama.cpp cache control")
    sha(run["runner_sha256"])
    require(
        run["source_sha256"] == replay.sha((ROOT / "llama_cache.cpp").read_bytes())
        and run["context_sha256"] == retrieval["suite_sha256"]
        and run["runner_sha256"] != base["runner_sha256"],
        "llama.cpp cache sources",
    )
    runners.add(run["runner_sha256"])
    require(
        (run["capacity"], run["chunk_size"]) == (capacity, 512)
        and run["stop"] == retrieval["stop"]
        and run["question_ids"] == retrieval["question_ids"],
        "llama.cpp cache settings",
    )
    rows = run["results"]
    modes = ["fp16", "q8_0", "q8_0", "fp16"] if capacity == 8192 else ["q8_0"]
    require([r["mode"] for r in rows] == modes, "llama.cpp cache order")

    def temps(values, count):
        return len(values) == count and all(type(x) is int and 0 < x < 77 for x in values)

    decisions, times = {}, {}
    for i, row in enumerate(rows):
        mode = row["mode"]
        b = row["buffers_mib"]
        require(
            0 < row["start_c"] < 68
            and number(b["model"])
            and number(b["compute"])
            and 0 < b["model"] < 12288
            and 0 < b["compute"] < 12288
            and b["KV"] == (612 if mode == "q8_0" else 1152) * (capacity // 8192),
            "llama.cpp device buffers",
        )
        prompts = [2048, 8128] if capacity == 8192 else []
        if i >= 2:
            prompts.reverse()
        require([r["prompt"] for r in row["replay"]] == prompts, "llama.cpp replay order")
        for result in row["replay"]:
            n = result["prompt"]
            ms, top = result["ms"], result["top1"]
            require(
                result["input_sha256"] == kv[n]["input_sha256"]
                and temps(result["start_c"], (n + 511) // 512 + 8)
                and len(ms) == 6
                and all(number(x) and x > 0 for x in ms),
                "llama.cpp replay conditions",
            )
            choice = [result["first"], *top]
            require(
                tokens(choice, 65)
                and all(x < 151936 for x in choice)
                and decisions.setdefault((mode, n), choice) == choice,
                "llama.cpp replay decisions",
            )
            times.setdefault((mode, n), []).extend(ms)
        docs = row["retrieval"]
        require(len(docs) == (2 if i < 2 else 0), "llama.cpp retrieval coverage")
        if not docs:
            continue
        for doc, ref in zip(docs, retrieval["results"], strict=True):
            require(
                all(
                    doc[k] == ref[k]
                    for k in (
                        "document_sha256",
                        "without_city_sha256",
                        "city_index",
                        "city_id",
                        "expected",
                    )
                )
                and temps(doc["start_c"], capacity // 512 + 1),
                "llama.cpp retrieval input",
            )
            ids = doc["answer_ids"]
            require(
                0 < len(ids) <= 12
                and tokens(ids, len(ids))
                and all(x < 151936 for x in ids)
                and (len(ids) == 12 or ids[-1] in run["stop"])
                and not set(ids[:-1]).intersection(run["stop"])
                and doc["tokens_in_cache"]
                == capacity - 64 + len(run["question_ids"]) + len(ids) - 1
                and doc["correct"] is (doc["text"].strip() == doc["expected"])
                and (ids != ref["answer_ids"] or doc["text"] == ref["text"]),
                "llama.cpp retrieval answer",
            )
        if show:
            print(
                "llama.cpp",
                run["workload"],
                capacity,
                mode,
                [r["text"] for r in docs],
                b["KV"],
                "MiB KV",
            )
    if show:
        for (mode, n), ms in times.items():
            top = decisions[mode, n][1:]
            prior = kv[n]["results"][0]["top1"]
            print(
                "llama.cpp",
                run["workload"],
                mode,
                n,
                round(64000 / median(ms), 2),
                "tok/s",
                sum(a == b for a, b in zip(top, prior, strict=True)),
                "of 64",
            )


def verify_ada(directory, show):
    for kind in ada_serving.KINDS:
        controls = []
        for compiler in COMPILERS:
            row = read(directory / f"ada-{kind}-{compiler}.json")
            require(row["case"] == kind and row["compiler"] == compiler, "Ada case")
            ada_serving.verify(row, read(CURRENT / f"{compiler}.json"), fa3=True)
            controls.append((row["prefix"], row["http"]))
        require(controls[0] == controls[1], "Ada prefix or HTTP mismatch between compilers")
        if show:
            print("RTX 4090 vLLM", kind, "matched cached tokens and concurrent HTTP")


def verify(directory, raw=None, show=False):
    verify_images(CURRENT)
    ref = read(directory / "reference.json")
    identity(ref, "fa3_replay", 89)
    upstream(ref)
    check_accuracy(ref, ref)
    if raw:
        require(
            raw.stat().st_size == ref["bytes"]
            and replay.sha(raw.read_bytes()) == ref["outputs_sha256"],
            "Reference bytes",
        )
    inputs, pairs, probes = {}, {}, {}
    split_inputs = {}
    for compiler in COMPILERS:
        for sm in DEVICES:
            suffix = f"{compiler}-{sm}.json"
            splits = read(directory / ("splits-" + suffix))
            identity(splits, "fa3_splits", sm, compiler)
            check_splits(splits, split_inputs, show)
            row = read(directory / ("replay-" + suffix))
            identity(row, "fa3_replay", sm, compiler)
            check_accuracy(row, ref)
            probe = read(directory / ("probe-" + suffix))
            identity(probe, "fa3_probe", sm, compiler)
            require((row["torch"], row["cuda"]) == (probe["torch"], probe["cuda"]), "Probe runtime")
            check_probe(probe, ref, probes)
            run = read(directory / ("bench-" + suffix))
            identity(run, "bench_fa3", sm, compiler)
            require((row["torch"], row["cuda"]) == (run["torch"], run["cuda"]), "Runtime mismatch")
            check_bench(run, ref, inputs)
            chain = read(directory / ("inside-" + suffix))
            identity(chain, "bench_fa3_device", sm, compiler)
            check_chain(chain, run)
            if show:
                print(f"sm_{sm} {compiler}, graph microseconds")
                for case in run["results"]:
                    if "graph_us" in case:
                        print(
                            *case["shape"],
                            {k: round(median(v), 2) for k, v in case["graph_us"].items()},
                        )
                print(f"sm_{sm} {compiler}, microseconds inside one 16-call graph")
                for case in chain["results"]:
                    print(
                        *case["shape"],
                        {k: round(median(v), 2) for k, v in case["inside_us"].items()},
                    )
        for name in ("q4", "q6", "whisper"):
            run = read(directory / f"model-{compiler}-{name}.json")
            identity(run, "fa3_models", 70, compiler)
            check_model(run, name, pairs)
            if show:
                for case in run["results"]:
                    print(
                        name,
                        case["case"],
                        "ms",
                        {
                            k: [round(median(v), 3) for v in zip(*samples)]
                            for k, samples in case["ms"].items()
                        },
                    )
    routing = {}
    prompts = set()
    kv_inputs = {}
    contexts = {}
    questions = {}
    runners = set()
    crossover_bridges = set()
    for name in ("q4", "q6"):
        base = read(directory / f"llama-{name}.json")
        identity(base, "fa3_baseline", 70, "kvcc")
        check_llama(base, name, pairs, routing)
        sampler = read(directory / f"sampler-{name}.json")
        identity(sampler, "fa3_sampler", 70, "kvcc")
        prompts.add(check_sampler(sampler, base, pairs))
        sample = read(directory / f"quality-{name}.json")
        identity(sample, "fa3_quality", 70, "kvcc")
        check_quality(sample, name, pairs, questions, show)
        answers = read(directory / f"answers-{name}.json")
        identity(answers, "fa3_answers", 70, "kvcc")
        check_answers(answers, base, sample, show)
        cached = {}
        for n in (2048, 8128):
            kv = read(directory / f"kv-{name}-{n}.json")
            identity(kv, "fa3_kv", 70, "kvcc")
            check_kv(kv, name, n, pairs, kv_inputs)
            cached[n] = kv
            if show:
                for mode in ("legacy", "fp16", "fp8"):
                    selected = [x for x in kv["results"] if x["mode"] == mode]
                    rate = 64000 / median(x for row in selected for x in row["ms"])
                    peak = max(row["decode_peak_bytes"] for row in selected)
                    print(
                        name,
                        n,
                        mode,
                        round(rate, 2),
                        "tok/s",
                        round(peak / 2**20, 1),
                        "MiB",
                        selected[0]["top1_equal"],
                        "of 64",
                    )
        for compiler in COMPILERS:
            for mode in ("fp16", "fp8"):
                paired = read(directory / f"paired-{compiler}-{name}-{mode}.json")
                identity(paired, "fa3_partitions", 70, compiler)
                check_partitions(
                    paired, mode, cached, directory / f"splits-{compiler}-70.json", show
                )
        for capacity, mode in CONTEXTS:
            context = read(directory / f"context-{name}-{capacity}-{mode}.json")
            identity(context, "fa3_context", 70, "kvcc")
            docs = check_context(context, name, capacity, mode, pairs)
            require(contexts.setdefault(capacity, docs) == docs, "Different context documents")
            if mode == "fp8":
                control = read(directory / f"cache-{name}-{capacity}.json")
                identity(control, "fa3_llama_cache", 70)
                check_llama_cache(control, base, capacity, cached, context, runners, show)
                require(len(runners) == 1, "llama.cpp cache executable changed")
                if capacity == 8192:
                    cross = read(directory / f"crossover-{name}.json")
                    identity(cross, "fa3_crossover", 70, "nvcc")
                    tuned = read(directory / f"paired-nvcc-{name}-fp16.json")
                    check_crossover(cross, tuned, control, show)
                    crossover_bridges.add(cross["cache"]["bridge"])
                    require(len(crossover_bridges) == 1, "Crossover bridge changed")
            if show:
                results = context["results"]
                print(
                    name,
                    capacity,
                    mode,
                    [r["text"] for r in results],
                    "max prefill MiB",
                    round(max(r["prefill_peak_bytes"] for r in results) / 2**20, 2),
                )
        if show:
            for row in sampler["results"]:
                print(
                    "llama.cpp backend greedy",
                    name,
                    row["case"],
                    [round(median(c), 3) for c in zip(*row["ms"])],
                )
            row = sampler["generation"]
            for path, values in row["ms"].items():
                print(
                    "free JSON",
                    name,
                    path,
                    row["valid"][path],
                    len(row["ids"][path]),
                    [round(median(c), 3) for c in zip(*values)],
                )
            for row in base["results"]:
                print(
                    "llama.cpp",
                    name,
                    row["case"],
                    [round(median(col), 3) for col in zip(*row["ms"])],
                )
            for row in base["routing"]:
                print(name, row["set"], row["correct"], "of", len(row["targets"]))
    require(len(prompts) == 1, "Mismatched free prompt")
    fa3_service.verify(read(directory / "vllm.json"), show, require_ada=True)
    verify_ada(directory, show)
    expected = {name + ".json" for name in expected_records()}
    require({p.name for p in directory.glob("*.json")} == expected, "Record inventory")
    manifest = directory / "SHA256SUMS"
    checks = [f"{replay.sha((directory / name).read_bytes())}  {name}" for name in sorted(expected)]
    require(
        manifest.is_file() and manifest.read_text(encoding="ascii").splitlines() == checks,
        "Record checksums",
    )
    print(
        f"Verified {len(expected)} records with 6 signatures, 40 reference cases, "
        f"{len(inputs)} timing profiles and {len(pairs)} model inputs"
    )
    print(
        "Both compilers on TITAN V, RTX 2080 and RTX 4090. Qwen3 and Whisper on TITAN V. "
        "Qwen2.5 AWQ serving on TITAN V and RTX 4090."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?")
    parser.add_argument("--raw", type=Path, help="Optional path to reference.bin")
    parser.add_argument("--show", action="store_true", help="Print timing medians")
    parser.add_argument("--run", type=Path, help="Summarize one independent check or replay JSON")
    args = parser.parse_args()
    if args.run is None:
        verify(args.directory or DATA, args.raw, args.show)
    else:
        if args.directory or args.raw or args.show:
            parser.error("--run takes only a standalone check or replay JSON")
        try:
            print(json.dumps(independent_run(args.run), allow_nan=False, indent=2))
        except (KeyError, OSError, OverflowError, RecursionError, TypeError, ValueError) as exc:
            parser.error(str(exc) if type(exc) is ValueError else "Invalid independent run")
