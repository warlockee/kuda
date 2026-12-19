"""Extract dispatch and loading facts from a single gfx1102 vLLM GGUF run.

Capture stdout and stderr at VLLM_LOGGING_LEVEL=INFO. Keep the source log
private. This emits only whitelisted fields linked to its timing JSON.
"""

import argparse
import hashlib
import json
import re
from pathlib import Path
from statistics import median

from ._records import write_record
from .rocm_qwen import need


def once(pattern, text):
    hits = re.findall(pattern, text)
    need(len(hits) == 1, "Expected one log entry for " + pattern)
    return hits[0]


def failed_warmup(text):
    """Allowlist facts from either of the two unsuccessful Q6 launches."""
    arch = once(r"Resolved architecture: (\w+)", text)
    need(arch in ("Qwen3ForCausalLM", "KudaQwen3ForCausalLM"), "Different GGUF worker")
    custom = arch.startswith("Kuda")
    expected = [
        "0.35.0) with config",
        "Qwen3-8B-Q6_K.gguf",
        "bfloat16",
        "FULL_DECODE_ONLY",
        "in _warmup_kernels",
        "HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION",
        "code: 0x29",
        "kernel: <not identified>",
        "an illegal memory access was encountered",
    ]
    need(all(item in text for item in expected), "Unknown error signature")
    need(
        "End-to-end" not in text
        and "Graph capturing finished" not in text
        and "KUDA paged_hip_fa3_short" not in text
        and "WarmupWorker" not in text
        and ("KUDA GGUF projection executed" in text) is custom,
        "Unexpected execution mode or timing",
    )
    row = {
        "stage": "vllm.v1.worker.gpu.warmup._warmup_kernels",
        "version": "0.35.0",
        "model": "Qwen3-8B-Q6_K.gguf",
        "backend": "CUSTOM" if custom else "AUTO",
        "dtype": "bfloat16",
        "configured_graph": "FULL_DECODE_ONLY",
        "short_decode": False,
    }
    if custom:
        fields = once(
            r"KUDA paged_hip_fa3_decode executed, heads=(\d+), width=(\d+), requests=(\d+), tokens=(\d+)",
            text,
        )
        row["observed_decode"] = dict(
            zip(("heads", "width", "requests", "tokens"), map(int, fields), strict=True)
        )
    else:
        need(
            "Overriding with ROCM_ATTN out of potential backends" in text
            and "KUDA paged_" not in text,
            "Unexpected control backend",
        )
        row["attention"] = "ROCM_ATTN"
    return {
        **row,
        "queue_status": "HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION",
        "code": "0x29",
        "kernel_identified": False,
        "timed": False,
        "error": "an illegal memory access was encountered",
    }


def inspect(text, data):
    architecture = once(r"Resolved architecture: (\w+)", text)
    need(architecture in {"Qwen3ForCausalLM", "KudaQwen3ForCausalLM"}, "Unexpected architecture")
    memory, seconds = once(r"Model loading took ([0-9.]+) GiB memory and ([0-9.]+) seconds", text)
    projections = sorted(
        [int(i) for i in codes.strip(", ").split(",")]
        for codes in re.findall(r"KUDA GGUF projection executed, formats=\(([0-9, ]+)\)", text)
    )
    calls = sorted(re.findall(r"KUDA paged_hip_fa3_(decode|prefill|short) executed", text))
    backend = "CUSTOM" if calls else once(r"Overriding with (\w+) out of potential backends", text)
    need(backend in ("CUSTOM", "ROCM_ATTN", "TRITON_ATTN"), "Unexpected backend")
    elapsed = once(r"End-to-end 128 \+ 64, median ms ([0-9.]+)", text)
    need(
        float(elapsed) == median(r["ns"] for r in data["timings"][2:]) / 1e6, "Different timing log"
    )
    need("FULL_DECODE_ONLY" in text and "0.35.0" in text, "Missing engine or decode graph info")
    steps = re.findall(r"KUDA HIP warmup complete, synchronized steps=(\d+)", text)
    need(len(steps) == int("warmup_worker" in data), "Missing or unexpected warmup worker")
    return {
        **({"warmup_steps": int(steps[0])} if steps else {}),
        "architecture": architecture,
        "attention": backend,
        "calls": calls,
        "projections": projections,
        "model_load_gib": float(memory),
        "model_load_s": float(seconds),
    }


def verify(record, raw):
    data = json.loads(raw)
    need(record["run_sha256"] == hashlib.sha256(raw).hexdigest(), "Different vLLM run")
    need(data["model"] in ("q4", "q6") and data["graph"] is True, "Expected GGUF graph")
    if "warmup_worker" in data:
        need(
            data["warmup_worker"] == "kuda._rocm_worker.WarmupWorker"
            and record.get("warmup_steps") == 4,
            "Expected a synchronized prefill and three decode warmups",
        )
    else:
        need("warmup_steps" not in record, "Unexpected warmup barriers")
    custom = data["backend"] == "CUSTOM"
    packed = data.get("projection_override", "kuda" if custom else "engine") == "kuda"
    arch = ("Kuda" if packed else "") + "Qwen3ForCausalLM"
    codes = [[42], [42, 42, 62], [62]] if data["model"] == "q4" else [[62]]
    calls = ["decode", "prefill"] if custom else []
    if "short_image" in data:
        calls.append("short")
    need(
        record["architecture"] == arch and record["projections"] == (codes if packed else []),
        "Wrong worker projection route",
    )
    need(
        record["attention"] == ("CUSTOM" if custom else "ROCM_ATTN") and record["calls"] == calls,
        "Wrong worker attention route",
    )
    memory = record["model_load_gib"]
    need(
        0 < memory < 16 and 0 < record["model_load_s"] < data["start_ns"] / 1e9,
        "Invalid load stats",
    )
    return memory


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--failed-warmup", action="store_true", help="Read only the Q6 error log")
    p.add_argument("run", type=Path, nargs="?")
    p.add_argument("log", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    if args.failed_warmup != (args.run is None):
        p.error("Use RUN LOG OUTPUT for measurements or --failed-warmup LOG OUTPUT for errors")
    if args.failed_warmup:
        write_record(args.output, failed_warmup(args.log.read_text(errors="replace")))
        raise SystemExit(0)
    raw = args.run.read_bytes()
    facts = inspect(args.log.read_text(errors="replace"), json.loads(raw))
    facts["run_sha256"] = hashlib.sha256(raw).hexdigest()
    verify(facts, raw)
    write_record(args.output, facts)
