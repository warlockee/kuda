"""Measure one of three KUDA paths on a TITAN V in a fresh vLLM 0.19.1 process.

The repeated pretokenized prompt tests prefix hits. A four-request round
submits four identical independent requests to the scheduler at once.
See benchmarks/VOLTA-GQA7.md for the protocol and the non-GPU verifier.
"""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from statistics import median

if __package__:
    from . import awq_demo as awq
    from ._records import write_record
else:
    import awq_demo as awq
    from _records import write_record

ROOT = Path(__file__).resolve().parents[1]
ROUTES = ("prior", "fa3", "gqa7")
CASES = ((52, 1), (52, 4), (8128, 1), (8128, 4))
STEPS = 32
TIMED = 5
CONFIG = {
    "dtype": "half",
    "attention_backend": "CUSTOM",
    "quantization": "kuda_awq",
    "block_size": 16,
    "max_model_len": 8192,
    "max_num_seqs": 4,
    "max_num_batched_tokens": 512,
    "enable_prefix_caching": True,
    "enable_chunked_prefill": True,
    "disable_log_stats": True,
    "seed": 42,
    "gpu_memory_utilization": 0.80,
    "compilation_config": {
        "mode": 0,
        "cudagraph_mode": "FULL_DECODE_ONLY",
        "cudagraph_capture_sizes": [1, 2, 3, 4],
    },
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sources():
    files = [
        "benchmarks/volta_gqa7.py",
        "benchmarks/awq_demo.py",
        "benchmarks/vllm_decode.py",
        "benchmarks/fa3_context.py",
        "src/kuda/_driver.py",
        "src/kuda/_paths.py",
        "src/kuda/build.py",
        "src/kuda/_fa3.py",
        "src/kuda/csrc/fa3.cu",
        "src/kuda/csrc/volta/fa3_gqa7.cu",
        "src/kuda/csrc/paged_launch.c",
        "src/kuda/paged.py",
        "src/kuda/vllm_backend.py",
        "src/kuda/vllm_int4.py",
    ]
    return {key: digest(ROOT / key) for key in files}


def check(condition, label):
    if not condition:
        raise ValueError(label)


def prompts(model):
    from tokenizers import Tokenizer

    if __package__:
        from .fa3_context import make_documents
        from .vllm_decode import fixture
    else:
        from fa3_context import make_documents
        from vllm_decode import fixture
    tok = Tokenizer.from_file(str(model / "tokenizer.json"))
    short = fixture("list")
    suffix = (
        tok.encode(
            "\nUse the following output format for this task.\n", add_special_tokens=False
        ).ids
        + short[14:]
    )
    doc, _, _ = make_documents(tok, 8128 - len(suffix))
    long = doc[0] + suffix
    check((len(short), len(long)) == (52, 8128), "Input lengths")
    return {52: short, 8128: long}


def cool(limit):
    """Keep cooling outside both timed requests and the two warmups."""
    if __package__:
        from .vllm_decode import telemetry
    else:
        from vllm_decode import telemetry

    start = time.monotonic()
    while True:
        gpu = telemetry()
        check(gpu and not gpu["hw_slowdown"] and not gpu["sw_slowdown"], "Stop for cooling")
        if gpu["temp_c"] <= limit:
            return
        check(time.monotonic() - start < 180, "Unable to reach the starting temperature")
        time.sleep(2)


def measure(engine, params, prompt, batch, seq, hit):
    import torch

    if __package__:
        from .vllm_decode import telemetry
    else:
        from vllm_decode import telemetry

    requests = [f"case-{seq}-{j}" for j in range(batch)]
    answers = {}
    first = {}
    done = {}
    gpu = telemetry()
    check(
        gpu and gpu["temp_c"] < 77 and not gpu["hw_slowdown"] and not gpu["sw_slowdown"],
        "Cooling required",
    )
    torch.cuda.synchronize()
    start = time.perf_counter_ns()
    for rid in requests:
        engine.add_request(rid, {"prompt_token_ids": prompt}, params)
    for _ in range(128):
        emitted = engine.step()
        now = time.perf_counter_ns() - start
        for event in emitted:
            rid = event.request_id
            check(rid in requests and rid not in answers, "Unexpected request ID")
            if not event.outputs or not event.outputs[0].token_ids:
                continue
            first.setdefault(rid, now)
            if event.finished:
                done[rid] = now
                answers[rid] = event
        if len(answers) == batch:
            break
    check(len(answers) == batch and not engine.has_unfinished_requests(), "Incomplete batch")
    check(len(set(first.values())) == len(set(done.values())) == 1, "Expected synchronized decode")
    first_ns = max(first.values())
    wall_ns = max(done.values())
    ids = [list(answers[rid].outputs[0].token_ids) for rid in requests]
    counts = [int(answers[rid].num_cached_tokens) for rid in requests]
    check(all(list(r.prompt_token_ids) == prompt for r in answers.values()), "Input changed")
    check(counts == [hit] * batch, f"Expected {hit} cached tokens per request, got {counts}")
    check(ids == [awq.EXPECTED] * batch, "Greedy decisions changed")
    return {
        "first_ns": first_ns,
        "decode_ns": wall_ns - first_ns,
        "wall_ns": wall_ns,
        "cached": counts,
        "ids": ids,
        "gpu_before": gpu,
    }


def run(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    awq.check_files(args.model)
    os.environ.update(
        KUDA_VLLM="1",
        KUDA_VLLM_INT4="1",
        KUDA_VLLM_GGUF="0",
        KUDA_VLLM_TRACE="1",
        KUDA_VLLM_FA3=str(int(args.mode != "prior")),
        KUDA_VLLM_FA3_GQA7=str(int(args.mode == "gqa7")),
        VLLM_PLUGINS="kuda",
        HF_HUB_OFFLINE="1",
        VLLM_ENABLE_V1_MULTIPROCESSING="0",
        VLLM_NO_USAGE_STATS="1",
        VLLM_DO_NOT_TRACK="1",
        VLLM_HOST_IP="127.0.0.1",
    )
    import torch
    import vllm
    from vllm import LLM, SamplingParams
    from vllm.distributed.parallel_state import cleanup_dist_env_and_memory

    from kuda import _driver
    from kuda._paths import bridge_path, target

    check(
        vllm.__version__ == "0.19.1"
        and torch.cuda.device_count() == 1
        and torch.cuda.get_device_name() == "NVIDIA TITAN V",
        "Expected vLLM 0.19.1 and one visible TITAN V",
    )
    check(
        Path(_driver.__file__).resolve() == ROOT / "src/kuda/_driver.py",
        "Use this checkout on PYTHONPATH",
    )
    check(_driver.GQA7_ENABLED == (args.mode == "gqa7"), "Start a fresh process")
    inputs = prompts(args.model)
    modules = ["quant", "attention", "fa3"]
    if args.mode == "gqa7":
        modules.append("fa3_gqa7")
    images = {}
    for module in modules:
        path = target(module, 70)
        meta = json.loads(path.with_suffix(".json").read_bytes())
        check(meta["compiler"] == "nvcc" and meta["sha256"] == digest(path), "Expected NVCC images")
        images[module] = meta["sha256"]
    doc = {
        "mode": args.mode,
        "reverse": args.reverse,
        "gpu": torch.cuda.get_device_name(),
        "sms": torch.cuda.get_device_properties(0).multi_processor_count,
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "vllm": vllm.__version__,
        "model": awq.MODEL,
        "revision": awq.REVISION,
        "sources": sources(),
        "prompt_sha256": {str(n): awq.ids_digest(x) for n, x in inputs.items()},
        "config": CONFIG,
        "images": images,
        "bridge": digest(bridge_path()),
        "cases": [],
    }
    llm = LLM(model=str(args.model.resolve()), **json.loads(json.dumps(CONFIG)))
    try:
        from kuda.vllm_backend import _traced
        from kuda.vllm_int4 import _seen

        engine = llm.llm_engine
        actual = engine.vllm_config
        check(
            str(actual.compilation_config.cudagraph_mode).split(".")[-1] == "FULL_DECODE_ONLY"
            and actual.model_config.quantization == "kuda_awq",
            "Unexpected engine path",
        )
        params = SamplingParams(
            temperature=0.0, max_tokens=STEPS, ignore_eos=True, detokenize=False
        )
        for n, batch in reversed(CASES) if args.reverse else CASES:
            cool(65)
            check(llm.reset_prefix_cache(), "Cache reset failed")
            prompt = inputs[n]
            key = f"{n}-{batch}"
            cold = measure(engine, params, prompt, 1, f"{key}-cold", 0)
            cool(68)
            hits = (n - 1) // 16 * 16
            rows = []
            for seq in range(-2, TIMED):
                row = measure(engine, params, prompt, batch, f"{key}-{seq}", hits)
                rows.append({"iteration": seq, **row})
            doc["cases"].append({"tokens": n, "batch": batch, "prime": cold, "rows": rows})
            print(
                key,
                round((STEPS - 1) * batch * 1e9 / median(r["decode_ns"] for r in rows[2:]), 3),
                "decode tok/s",
                flush=True,
            )
        doc["paths"] = sorted(_traced)
        doc["projections"] = sorted(_seen)
        doc["gqa7_symbols"] = sorted(
            {
                fn
                for key, (_, fns) in _driver._modules.items()
                if key[-1] == "fa3_gqa7"
                for fn in fns
            }
        )
        expected = ["fa3_cache_f16_128_7", "fa3_combine_f16"] if args.mode == "gqa7" else []
        check(doc["gqa7_symbols"] == expected, "Specialization dispatch mismatch")
        check(
            doc["paths"]
            == (["decode", "prefill"] if args.mode == "prior" else ["fa3_decode", "prefill"])
            and doc["projections"] == ["awq"],
            "Missing trace",
        )
        print(args.mode, doc["paths"], doc["gqa7_symbols"], flush=True)
    finally:
        llm.llm_engine.engine_core.shutdown(timeout=20)
        cleanup_dist_env_and_memory()
    write_record(args.output, doc)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mode", choices=ROUTES, required=True)
    parser.add_argument("--reverse", action="store_true")
    run(parser.parse_args())
