"""Offline verification of RX 7600 XT arithmetic, dispatches and serving records."""

import argparse
import math
import sys
from pathlib import Path
from statistics import median

from . import rocm_answers, rocm_context, rocm_replay, rocm_schema, rocm_vllm_log
from . import rocm_attention as attention
from . import rocm_qwen as suite
from . import rocm_serving_trace as trace
from . import rocm_vllm as engine
from . import verify_rocm as core
from .rocm_qwen import need
from .verify_rocm import read

ARCHIVE = Path(__file__).resolve().parent / "results/rocm-serving"
SOURCE = "6f294ca4e123fd169a3824a55670d9819ec6856f364e7c5a4cc212dfc337579b"


def relative(value, limit):
    need(type(value) in (float, int) and 0 <= value < limit, "Invalid relative L2 error")


def hardware(check):
    need(
        check["name"] == "AMD Radeon RX 7600 XT"
        and check["arch"] == "gfx1102"
        and check["warp_size"] == 32
        and check["source"] == SOURCE,
        "Expected the tested gfx1102 images",
    )
    need(
        set(check["images"]) == {"bf16", "fa3"}
        and all(core.digest(x) for x in check["images"].values()),
        "Invalid image digests",
    )
    return {**{k: check[k] for k in ("name", "arch", "torch", "hip")}, "wave": 32}


def verify_probe(check):
    hardware(check)
    need(check["bf16"]["wmma_and_fallback"] == [765, 0], "Expected native BF16 tiles")
    relative(check["bf16"]["relative_l2"], 1e-5)
    cases = check["relative_l2"]
    need(set(cases) == {f"{t}_{d}" for t in attention.TYPES for d in (64, 128)}, "Missing case")
    for name, values in cases.items():
        need(set(values) == {"dense", "lse", "dq", "dk", "dv", "paged", "decode"}, "Missing output")
        for k, value in values.items():
            limit = 0.005 if name.startswith("bfloat") else 0.001
            relative(value, 1e-5 if k == "lse" else limit * (2 if k in ("dq", "dk", "dv") else 1))


def verify_trace(record, check, worker, *, short=None, packed=None):
    need(
        record["worker"] is worker
        and record["source"] == SOURCE
        and record["fa3_image"] == check["images"]["fa3"],
        "Wrong profiled image",
    )
    verify_images(record, short=short, packed=packed)
    return trace.validate(record["kernels"], worker=worker, short=bool(short), packed=bool(packed))


def verify_images(data, *, short, packed):
    for key, module in (("packed", packed), ("short", short)):
        fields = {key + "_source", key + "_image"}
        if module:
            need(
                data.get(key + "_source") == module["source"]
                and data.get(key + "_image") == module["image"],
                "Changed extra worker image",
            )
        else:
            need(fields.isdisjoint(data), "Unexpected extra worker image")


def require_device(record, check):
    device = {**hardware(check), "images": check["images"], "source": SOURCE}
    need(record["device"] == device, "Different device or kernel images")


def verify_attention(data, check, experimental):
    require_device(data, check)
    need(data["bf16"] == check["bf16"], "Inconsistent BF16 reference")
    need(data["experimental_aotriton"] == ("1" if experimental else None), "Wrong SDPA mode")
    for name, fmt in (("fa3", "f16"), ("fa3", "bf16"), ("bf16", "bf16")):
        count = data["isa"][name][fmt]
        need(type(count) is int and count > 0, "Missing native WMMA")
    need(data["replays"] == attention.REPEATS and data["ops"] == attention.OPS, "Timing count")
    cases = {}
    for row in data["cases"]:
        key = tuple(row[k] for k in ("dtype", "heads", "kv_heads", "dim", "tokens"))
        need(key not in cases, "Repeated attention case")
        times = row["ns"]
        need(set(times) == set(row["relative_l2"]) == set(attention.METHODS), "Missing path")
        for method, samples in times.items():
            need(
                isinstance(samples, list)
                and len(samples) == attention.REPEATS
                and all(type(x) is int and 0 < x < 10**9 for x in samples),
                "Timing samples",
            )
            relative(row["relative_l2"][method], 0.005 if key[0] == "bfloat16" else 0.001)
        cases[key] = {name: median(values) / 1e6 for name, values in times.items()}
    need(
        set(cases)
        == {
            (kind, *shape, n)
            for kind in attention.TYPES
            for shape in attention.SHAPES
            for n in attention.LENGTHS
        },
        "Incomplete attention matrix",
    )
    return cases


def token_list(tokens, limit):
    need(
        isinstance(tokens, list)
        and 1 <= len(tokens) <= limit
        and all(type(t) is int and 0 <= t < 151936 for t in tokens),
        "Invalid token IDs",
    )


def verify_gguf(data, check, tag, fmt):
    require_device(data, check)
    need(
        data["model"] == tag
        and data["kv"] == fmt
        and data["weights"] == suite.MODELS[tag]
        and data["fixture"] == suite.FIXTURE_ID
        and data["layers"] == 36
        and data["gguf_source"] == read(core.ARCHIVE / "check.json")["source"],
        "Wrong GGUF setup",
    )
    need(0 < data["peak_allocated"] < 16 * 2**30, "Invalid memory use")
    ref, limit, _ = suite.reference(tag)
    passed = 0
    for row, (name, _, ids) in zip(data["answers"], ref, strict=True):
        token_list(row["ids"], limit)
        match = row["ids"] == ids
        need(row["case"] == name and row["exact"] is match, "Invalid answer flags")
        passed += match
    if fmt == "fp16":
        need(passed == len(ref), "FP16 cache changed greedy output")
    rates = suite.rates(data["runs"])
    before = read(core.ARCHIVE / f"{tag}-graph-a.json")["rows"][0]["top1"]
    equal = sum(a == b for a, b in zip(before, data["runs"][0]["top1"], strict=True))
    return {
        "exact": passed,
        "fixed_top1": equal,
        "first_ms": rates[0],
        "tps": rates[1],
        "total_ms": rates[2],
    }


def verify_reference(ref, check):
    need(
        ref["hardware"] == hardware(check)
        and ref["engine"] == "transformers-eager"
        and ref["weights"] == engine.SMALL,
        "Wrong independent BF16 reference",
    )
    rows = ref["rows"]
    for row, (case, _) in zip(rows, engine.QUESTIONS, strict=True):
        need(case == row["case"], "Expected the pinned chat set")
        token_list(row["ids"], 12)
        token_list(row["prompt"], 1024 - 12)
    need(len(rows[-1]["prompt"]) > 256, "Missing chunked prefill")
    return [(row["case"], row["prompt"], row["ids"]) for row in rows]


def verify_engine(
    data,
    check,
    ref,
    tag,
    backend,
    graph,
    *,
    diagnostic=False,
    packed=None,
    short=None,
    projections=None,
    auto_bf16=False,
    sync_warmup=False,
):
    if sync_warmup:
        need(
            graph and data.get("warmup_worker") == "kuda._rocm_worker.WarmupWorker",
            "Missing HIP warmup guard",
        )
    else:
        need("warmup_worker" not in data, "Unexpected warmup guard")
    small = tag == "bf16"
    need(data.get("projection_override") == projections, "Different GGUF projection control")
    need(
        not auto_bf16 or (not small and backend == "AUTO" and not projections),
        "Wrong GGUF precision control",
    )
    need(
        data["hardware"] == hardware(check)
        and data["engine"] == "vllm"
        and data["version"] == "0.35.0"
        and data["model"] == tag
        and data["backend"] == backend
        and data["graph"] is graph
        and data["dtype"] == ("bfloat16" if small or packed or auto_bf16 else "half")
        and data["kv_mib"] == engine.KV_MIB[tag]
        and data["fixture"] == suite.FIXTURE_ID,
        "Engine or model settings changed",
    )
    need(data["weights"] == (engine.SMALL if small else suite.MODELS[tag]), "Weights changed")
    if backend == "CUSTOM":
        need(
            data["serving_source"] == SOURCE and data["fa3_image"] == check["images"]["fa3"],
            "Different worker image",
        )
    else:
        need(not {"serving_source", "fa3_image"}.intersection(data), "Mixed baselines")
    need(backend == "CUSTOM" or not (short or packed), "Engine cannot use KUDA images")
    verify_images(data, short=short, packed=packed)
    cases, limit = (ref, 12) if small else suite.reference(tag)[:2]
    first, repeated = data["replies"]
    matches = []
    hits = 0
    for (name, prompt, ids), a, b in zip(cases, first, repeated, strict=True):
        for resp in (a, b):
            need(resp["case"] == name, "Reply order")
            token_list(resp["ids"], limit)
            cached = resp["cached"]
            need(
                type(cached) is int and 0 <= cached < len(prompt) and cached % 16 == 0,
                "Invalid prefix length",
            )
        matches.append(a["ids"] == ids)
        hits += b["cached"]
    need(hits > 0, "Expected repeated prefix hits")
    # Later requests may share complete pages from a previous chat template,
    # even on the first pass. Only shared prompt pages are valid initial hits.
    for i, ((_, prompt, _), a, b) in enumerate(zip(cases, first, repeated, strict=True)):
        n = a["cached"]
        need(
            not n or any(prev[:n] == prompt[:n] for _, prev, _ in cases[:i]),
            "Unexpected initial cache hits",
        )
        need(b["cached"] == (len(prompt) - 1) // 16 * 16, "Incomplete repeat prefix")
    need(type(data["start_ns"]) is int and data["start_ns"] > 0, "Missing engine initialization")
    counts = {
        "exact": sum(matches),
        "total": len(cases),
        "cached": hits,
        "start_s": data["start_ns"] / 1e9,
        "warm_exact": sum(
            row["ids"] == expected for row, (_, _, expected) in zip(repeated, cases, strict=True)
        ),
        "repeat": sum(a["ids"] == b["ids"] for a, b in zip(first, repeated, strict=True)),
    }
    if diagnostic:
        need(data["timings"] == [], "Profiling must be separate from timing")
        return counts
    trials = data["timings"]
    need([x["iteration"] for x in trials] == list(range(-2, engine.TRIALS)), "Expected two warmups")
    for row in trials:
        need(type(row["ns"]) is int and 0 < row["ns"] < 60_000_000_000, "Engine timing")
        token_list(row["ids"], 64)
        need(len(row["ids"]) == 64, "Missing generated tokens")
    need(all(x["ids"] == trials[0]["ids"] for x in trials), "Unstable repeated generation")
    duration = median(x["ns"] for x in trials[2:]) / 1e6
    return {
        **counts,
        "ms": duration,
        "inclusive_tps": 64_000 / duration,
    }


def check_candidate(record, prefix, cached):
    """Check the replay context and log-probability ordering before computing gaps."""
    top = record["top"]
    need(record["prefix"] == prefix and record["cached"] == cached, "Diagnostic context differs")
    ids = [i for i, _ in top]
    token_list(ids, 5)
    need(len(set(ids)) == 5 and record["winner"] == ids[0], "Invalid diagnostic winner")
    probs = [p for _, p in top]
    need(
        all(type(p) is float and math.isfinite(p) and p <= 0 for p in probs)
        and probs == sorted(probs, reverse=True)
        and sum(math.exp(p) for p in probs) <= 1.0001,
        "Invalid diagnostic log probabilities",
    )
    return {"winner": ids[0], "runner_up": ids[1], "margin": probs[0] - probs[1]}


def verify_diagnostic(data, check, ref, timed, *, short=None):
    need(data["diagnostics"] and not data["timings"], "Profile included in measurement")
    need(data["model"] == "bf16" and data["graph"] is True, "Unexpected diagnostic mode")
    verify_engine(data, check, ref, "bf16", timed["backend"], True, diagnostic=True, short=short)
    result = {}
    for i, (group, responses) in enumerate(
        zip(data["diagnostics"]["chat"], data["replies"], strict=True)
    ):
        by_name = {row["case"]: row for row in responses}
        need(set(group) == {"prime", "long"}, "Incomplete diagnostic")
        for case, step in (("prime", 2), ("long", 0)):
            row = by_name[case]
            result[f"{case}-{i}"] = check_candidate(group[case], row["ids"][:step], row["cached"])
    result["code"] = check_candidate(
        data["diagnostics"]["code"], timed["timings"][0]["ids"][:62], 0
    )
    return result


PACKED_SOURCE = "c37f6d2a2d5a2d2291b2239dd392aa10f8492e5f11aa743216b873c60ea944dc"
SHORT_SOURCE = "3c71d1a4005fdaac2977f01223652f57d1ba673652d875927d6080270e110ac3"


def verify_extra(record, check, mode):
    need(
        {k: record[k] for k in hardware(check)} == hardware(check) and core.digest(record["image"]),
        "Device or additional image metadata",
    )
    errors = record["relative_l2"]
    if mode == "packed":
        need(
            record["source"] == PACKED_SOURCE
            and record["gguf_source"] == read(core.ARCHIVE / "check.json")["source"],
            "Unexpected compact image",
        )
        expected = {
            f"{fmt}_{m}"
            for fmt in ("Q4_K", "Q6_K")
            for m in (1, 2, 3, 4, 5, 63, 64, 65, 129, "wide")
        }
        expected.update(f"mixed_{i}" for i in range(1, 5))
        need(set(errors) == expected, "Incomplete compact checks")
        for value in errors.values():
            relative(value, 0.005)
        return max(errors.values())
    need(mode == "short" and record["source"] == SHORT_SOURCE, "Unexpected short image")
    need(set(errors) == set(check["relative_l2"]), "Incomplete short checks")
    for case, values in errors.items():
        need(isinstance(values, list) and len(values) == 3, "Missing graph replay")
        for value in values:
            relative(value, 0.005 if case.startswith("bfloat") else 0.001)
    return max(max(vals) for vals in errors.values())


def verify_http_route(data, tag, *, packed=False, short=False, sync_warmup=False):
    traces = ["paged_hip_fa3_prefill executed", "paged_hip_fa3_decode executed"]
    if short:
        traces.append("paged_hip_fa3_short executed")
    if sync_warmup:
        traces.append("HIP warmup complete, synchronized steps=4")
    if tag != "bf16":
        traces.append("GGUF projection executed")
    projected = {"bf16": [], "q4": [[42], [42, 42, 62], [62]], "q6": [[62]]}
    need(
        data["dtype"] == ("bfloat16" if tag == "bf16" or packed else "half")
        and data["prefix_cache"] is True
        and data["eager"] is False,
        "HTTP mode",
    )
    need(data["projections"] == projected[tag] and data["traces"] == traces, "HTTP dispatch")


def verify_http(data, tag, *, packed=False, short=False, sync_warmup=False):
    verify_http_route(data, tag, packed=packed, short=short, sync_warmup=sync_warmup)
    need(
        len(data["stream"]) == 4
        and all(x is y for x, y in zip(data["stream"], [False, True, True, False]))
        and len(data["answers"]) == 4
        and all(x.strip().rstrip(".").casefold() == "paris" for x in data["answers"]),
        "Incomplete HTTP or SSE answers",
    )
    return len(data["answers"])


def verify_long_http(data, fault):
    """Check the guarded stream separately from the earlier startup error."""
    expected = {
        "launch": "kuda.serve",
        "version": "0.35.0",
        "model": "Qwen3-8B-Q4_K_M.gguf",
        "backend": "CUSTOM",
        "dtype": "half",
        "context": 8192,
        "chunk": 512,
        "kv_mib": 2048,
        "graph": True,
        "short_decode": False,
        "sync_warmup": False,
        "stage": "Engine core initialization failed",
        "error": "an illegal memory access was encountered",
        "exit_code": 1,
        "served_requests": 0,
        "kernel_identified": False,
        "queue_status": None,
        "timed": False,
    }
    need(fault == expected, "Unexpected startup failure record")
    verify_http_route(data, "q4", sync_warmup=True)
    return rocm_context.verify_chat(data)


def verified_extras(directory, check):
    result = {}
    for name in ("short", "packed"):
        key = name + "-check"
        record = read(directory / (key + ".json"))
        result[name] = {
            "source": record["source"],
            "image": record["image"],
            "max_relative_l2": verify_extra(record, check, name),
        }
    return result


def verify_vllm_gguf(data, check, tag, *, packed=None, short=None):
    result = verify_engine(data, check, None, tag, "CUSTOM", True, packed=packed, short=short)
    need(result["exact"] == result["repeat"] == result["total"] == 16, "GGUF replies changed")
    return result


def load_operators(directory):
    check = read(directory / "check.json")
    verify_probe(check)
    launches = verify_trace(read(directory / "trace.json"), check, False)
    summary = {"dispatches": launches, "bf16-tiles": check["bf16"]["wmma_and_fallback"]}
    for flag in (False, True):
        key = "attention-experimental" if flag else "attention"
        cases = verify_attention(read(directory / (key + ".json")), check, flag)
        ratios = [r["sdpa"] / r["wmma"] for r in cases.values()]
        summary[key] = {
            "wins": sum(v > 1 for v in ratios),
            "total": len(ratios),
            "geomean": math.exp(sum(map(math.log, ratios)) / len(ratios)),
            "bf16_1024_ms": cases["bfloat16", 32, 8, 128, 1024],
        }
    reference = verify_reference(read(directory / "bf16-reference.json"), check)
    return check, reference, summary


def comparison(kuda, base):
    """Compare full responses. The measured code request continues autoregressively."""
    need(
        kuda["backend"] == "CUSTOM"
        and base["backend"] == "AUTO"
        and kuda["graph"] == base["graph"]
        and kuda.get("warmup_worker") == base.get("warmup_worker"),
        "Unmatched engine modes",
    )
    actual = [r for batch in kuda["replies"] for r in batch]
    expected = [r for batch in base["replies"] for r in batch]
    pairs = list(zip(actual, expected, strict=True))
    need(all(a["cached"] == b["cached"] for a, b in pairs), "Different prefix counts")
    chats = sum(a["ids"] == b["ids"] for a, b in pairs)
    prefix = []
    for a, b in zip(kuda["timings"], base["timings"], strict=True):
        prefix.append(
            next((i for i, (x, y) in enumerate(zip(a["ids"], b["ids"], strict=True)) if x != y), 64)
        )
    return {"matching_chats": chats, "code_common_prefix": min(prefix)}


def bf16_runs(directory, check, ref):
    output = {}
    for graph in (False, True):
        mode = "graph" if graph else "eager"
        a = "bf16-" + mode
        b = "bf16-default" + ("-graph" if graph else "")
        kuda = read(directory / (a + ".json"))
        default = read(directory / (b + ".json"))
        output[a] = verify_engine(kuda, check, ref, "bf16", "CUSTOM", graph)
        output[b] = verify_engine(default, check, ref, "bf16", "AUTO", graph)
        output[mode + "-comparison"] = comparison(kuda, default)
    return output


def short_runs(directory, check, ref, extra):
    variant = extra["short"]
    small = read(directory / "bf16-short.json")
    control = read(directory / "bf16-graph-repeat.json")
    base = read(directory / "bf16-default-repeat.json")
    return {
        "bf16-short": verify_engine(small, check, ref, "bf16", "CUSTOM", True, short=variant),
        "bf16-default-repeat": verify_engine(base, check, ref, "bf16", "AUTO", True),
        "bf16-graph-repeat": verify_engine(control, check, ref, "bf16", "CUSTOM", True),
        "repeat-comparison": comparison(control, base),
        "short-comparison": comparison(small, base),
        "short-first-comparison": comparison(small, read(directory / "bf16-default-graph.json")),
        "short-dispatches": verify_trace(
            read(directory / "worker-trace-short.json"), check, True, short=variant
        ),
        "diag-short": verify_diagnostic(
            read(directory / "diag-short.json"), check, ref, small, short=variant
        ),
        "http-bf16-short": verify_http(
            read(directory / "http-bf16-short.json"), "bf16", short=True
        ),
    }


def verify_packed_profile(directory, check, extra):
    mode = {"short": extra["short"], "packed": extra["packed"]}
    prof = read(directory / "q4-worker-profile.json")
    verify_engine(prof, check, None, "q4", "CUSTOM", True, diagnostic=True, **mode)
    clean = read(directory / "q4-vllm-bf16-short.json")
    split = read(directory / "q4-vllm-bf16.json")
    need(prof["replies"] == clean["replies"] == split["replies"], "Different Q4 BF16 replies")
    need(clean["timings"][0]["ids"] == split["timings"][0]["ids"], "Different Q4 BF16 continuation")
    kernels = read(directory / "q4-worker-trace.json")
    return verify_trace(kernels, check, True, **mode)


def q6_packed_runs(directory, check, extra):
    """Report the BF16 differences separately from the exact FP16 regression."""
    diagnostic = read(directory / "q6-bf16-diagnostic.json")
    counts = verify_engine(
        diagnostic, check, None, "q6", "CUSTOM", False, diagnostic=True, packed=extra["packed"]
    )
    fault = read(directory / "q6-bf16-warmup-error.json")
    need(
        fault["stage"] == "vllm.v1.worker.gpu.warmup._warmup_kernels"
        and fault["version"] == diagnostic["version"]
        and fault["model"] == "Qwen3-8B-Q6_K.gguf"
        and fault["backend"] == "CUSTOM"
        and fault["dtype"] == "bfloat16"
        and fault["configured_graph"] == "FULL_DECODE_ONLY"
        and fault["short_decode"] is False
        and fault["observed_decode"] == {"heads": 32, "width": 128, "requests": 4, "tokens": 8}
        and fault["queue_status"] == "HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION"
        and fault["code"] == "0x29"
        and fault["kernel_identified"] is False
        and fault["timed"] is False,
        "Changed Q6 BF16 warmup failure",
    )
    result = {"q6-bf16-diagnostic": counts, "q6-bf16-warmup-error": fault["queue_status"]}
    control = read(directory / "q6-auto-bf16-warmup-error.json")
    expected = {k: v for k, v in fault.items() if k != "observed_decode"}
    expected.update(backend="AUTO", attention="ROCM_ATTN")
    need(
        fault["error"] == "an illegal memory access was encountered" and control == expected,
        "Different Q6 BF16 control failure",
    )
    result["q6-auto-bf16-warmup-error"] = control["queue_status"]
    first = None
    for key in ("q6-vllm-bf16", "q6-vllm-bf16-repeat"):
        run = read(directory / f"{key}.json")
        result[key] = verify_engine(
            run, check, None, "q6", "CUSTOM", True, packed=extra["packed"], short=extra["short"]
        )
        need(run["replies"] == diagnostic["replies"], "Different Q6 BF16 chat replay")
        if first is not None:
            need(
                run["timings"][0]["ids"] == first["timings"][0]["ids"],
                "Different Q6 BF16 continuation",
            )
            need(run["timings"] != first["timings"], "Duplicate Q6 BF16 run")
        first = run
    result["http-q6-bf16"] = verify_http(
        read(directory / "http-q6-bf16.json"), "q6", packed=True, short=True
    )
    return result


def verify_pair(full, baseline, check, tag, *, packed=None, short=None, sync_warmup=False):
    """Compare matched vLLM graph workloads with the engine defaults."""
    need(tag in ("q4", "q6"), "Expected a GGUF comparison")
    standard = verify_engine(
        baseline, check, None, tag, "AUTO", True, auto_bf16=bool(packed), sync_warmup=sync_warmup
    )
    candidate = verify_engine(
        full, check, None, tag, "CUSTOM", True, packed=packed, short=short, sync_warmup=sync_warmup
    )
    match = comparison(full, baseline)
    return standard, {
        **match,
        "ratio": standard["ms"] / candidate["ms"],
        "latency_reduction": 1 - candidate["ms"] / standard["ms"],
    }


def projection_control(directory, check, *, only):
    """Hold one half of the vLLM implementation fixed in each Q4 graph run."""
    need(only in ("attention", "projection"), "Unknown component")
    kernel = only == "attention"
    raw = read(directory / f"q4-{only}.json")
    summary = verify_engine(
        raw,
        check,
        None,
        "q4",
        "CUSTOM" if kernel else "AUTO",
        True,
        projections="engine" if kernel else "kuda",
    )
    if kernel:
        match = comparison(raw, read(directory / "q4-vllm-auto.json"))
    else:
        match = comparison(read(directory / "q4-vllm.json"), raw)
    return {**summary, **match}


def pair_runs(directory, check, extra):
    table = {}
    for tag in ("q4", "q6"):
        base = read(directory / f"{tag}-vllm-auto.json")
        full = read(directory / f"{tag}-vllm.json")
        table[tag + "-vllm-auto"], table[tag + "-stock-comparison"] = verify_pair(
            full, base, check, tag
        )
    for component in ("attention", "projection"):
        table["q4-" + component] = projection_control(directory, check, only=component)
    table["q4-vllm-auto-bf16"], table["q4-stock-comparison-bf16"] = verify_pair(
        read(directory / "q4-vllm-bf16-short.json"),
        read(directory / "q4-vllm-auto-bf16.json"),
        check,
        "q4",
        **extra,
    )
    table["load-gib"] = {}
    for key in (
        "q4-attention",
        "q4-projection",
        "q4-vllm",
        "q6-vllm",
        "q4-vllm-auto",
        "q6-vllm-auto",
        "q4-vllm-bf16-short",
        "q4-vllm-auto-bf16",
        "q6-vllm-bf16",
    ):
        raw = (directory / f"{key}.json").read_bytes()
        table["load-gib"][key] = rocm_vllm_log.verify(read(directory / f"{key}-route.json"), raw)
    return table


def guarded_runs(directory, check, extra):
    """Keep guarded launches distinct from normal asynchronous controls."""
    output = {}
    first = read(directory / "q6-vllm-bf16.json")
    loads = {}
    for key in ("q6-short-sync", "q6-split-sync"):
        path = directory / f"{key}.json"
        run = read(path)
        output[key] = verify_engine(
            run,
            check,
            None,
            "q6",
            "CUSTOM",
            True,
            sync_warmup=True,
            packed=extra["packed"],
            short=extra["short"] if key == "q6-short-sync" else None,
        )
        need(
            run["timings"][0]["ids"] == first["timings"][0]["ids"]
            and run["timings"] != first["timings"],
            "Invalid guarded code continuation or timings",
        )
        differences = [
            [q["case"] for q, ref in zip(batch, prior, strict=True) if q != ref]
            for batch, prior in zip(run["replies"], first["replies"], strict=True)
        ]
        need(
            differences == ([[], []] if key == "q6-short-sync" else [["en-math"], ["en-math"]]),
            "Different guarded chat results",
        )
        route = read(directory / f"{key}-route.json")
        loads[key] = rocm_vllm_log.verify(route, path.read_bytes())
    path = directory / "q6-stock-sync.json"
    control = read(path)
    output["q6-stock-sync"], output["q6-guarded-comparison"] = verify_pair(
        read(directory / "q6-short-sync.json"),
        control,
        check,
        "q6",
        sync_warmup=True,
        **extra,
    )
    loads["q6-stock-sync"] = rocm_vllm_log.verify(
        read(directory / "q6-stock-sync-route.json"), path.read_bytes()
    )
    output["q6-guarded-split-comparison"] = comparison(
        read(directory / "q6-split-sync.json"), control
    )
    output["http-q6-guarded"] = verify_http(
        read(directory / "http-q6-guarded.json"), "q6", packed=True, short=True, sync_warmup=True
    )
    output["guarded-load-gib"] = loads
    return output


def check_kernel_sources():
    from kuda import _hip

    for make, expected in (
        (_hip.serving_sources, SOURCE),
        (_hip.packed_bf16_sources, PACKED_SOURCE),
        (_hip.short_sources, SHORT_SOURCE),
        (_hip.sources, read(core.ARCHIVE / "check.json")["source"]),
    ):
        need(_hip.fingerprint(make()) == expected, "Changed HIP sources for " + make.__name__)


def collect(directory):
    check_kernel_sources()
    need(suite.digest(suite.FIXTURE) == suite.FIXTURE_ID, "Wrong model fixture")
    check, ref, summary = load_operators(directory)
    replay = read(directory / "fa3-replay.json")
    require_device(replay, check)
    need(replay["action"] == "replay", "Missing upstream FA3 comparison")
    summary["fa3-replay"] = rocm_replay.verify(replay)
    summary.update(bf16_runs(directory, check, ref))
    extra = verified_extras(directory, check)
    for key, module in extra.items():
        summary[key + "-check"] = module["max_relative_l2"]
    summary.update(short_runs(directory, check, ref, extra))
    summary["q4-vllm-bf16-short"] = verify_vllm_gguf(
        read(directory / "q4-vllm-bf16-short.json"), check, "q4", **extra
    )
    summary["q4-dispatches"] = verify_packed_profile(directory, check, extra)
    summary["http-q4-bf16"] = verify_http(
        read(directory / "http-q4-bf16.json"), "q4", packed=True, short=True
    )
    summary["q4-vllm-bf16"] = verify_vllm_gguf(
        read(directory / "q4-vllm-bf16.json"), check, "q4", packed=extra["packed"]
    )
    summary["worker-dispatches"] = verify_trace(read(directory / "worker-trace.json"), check, True)
    for name, mode in (("default", "default-graph"), ("kuda", "graph")):
        summary["diag-" + name] = verify_diagnostic(
            read(directory / f"diag-{name}.json"), check, ref, read(directory / f"bf16-{mode}.json")
        )
    summary.update(q6_packed_runs(directory, check, extra))
    summary.update(pair_runs(directory, check, extra))
    summary.update(guarded_runs(directory, check, extra))
    summary["task-scores"] = rocm_answers.verify(directory)
    long = read(directory / "q4-8k-context.json")
    structured = read(directory / "q4-structured.json")
    need(long["hardware"] == structured["hardware"] == hardware(check), "Different Q4 hardware")
    summary["q4-8k-context"] = rocm_context.verify(long, check)
    summary["q4-8k-streaming"] = verify_long_http(
        read(directory / "http-q4-8k.json"), read(directory / "q4-8k-start-error.json")
    )
    summary["q4-structured"] = rocm_schema.verify(structured, check, **extra)
    for tag in ("bf16", "q4", "q6"):
        summary["http-" + tag] = verify_http(read(directory / f"http-{tag}.json"), tag)
    summary["http-total"] = sum(v for k, v in summary.items() if k.startswith("http-"))
    for tag in ("q4", "q6"):
        summary[tag + "-vllm"] = verify_vllm_gguf(read(directory / f"{tag}-vllm.json"), check, tag)
        for fmt in ("fp16", "fp8"):
            key = f"{tag}-{fmt}"
            summary[key] = verify_gguf(read(directory / (key + ".json")), check, tag, fmt)
    return summary


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=ARCHIVE)
    for key, value in collect(parser.parse_args().directory).items():
        print(key, value)
