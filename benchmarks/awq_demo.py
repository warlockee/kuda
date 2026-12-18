"""Replay the narrow vLLM 0.19.1 AWQ compatibility test on one TITAN V.

Run in a virtual environment containing the official vLLM wheel and the
KUDA plugin. Use one trusted local Qwen2.5-7B-Instruct-AWQ directory.
Print only structured events. Neither engine opens an HTTP service.
Use --fa3 to require KUDA paged FA3 decode in the second process.
Use --check FILE to validate an existing run without importing vLLM.
"""

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

if __package__:
    from ._records import write_record
    from .collect_serving import CAPABILITY, SCRIPT
else:
    from _records import write_record
    from collect_serving import CAPABILITY, SCRIPT

MODEL = "Qwen2.5-7B-Instruct-AWQ"
REVISION = "b25037543e9394b818fdfca67ab2a00ecc7dd641"
FILES = {
    "config.json": "ec0c1f5f875ad8bc1f78c5140c22dbdde1b55478442ad358e7a4d9ecf947a327",
    "tokenizer.json": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
    "model.safetensors.index.json": "559b6859f37625080bf49eea80806ecc2f859a13b316b7fae2ff4432b6308e36",
    "model-00001-of-00002.safetensors": "4ad6e70f93823a9228931615e04b5e9293854c236fb4bd5f85e27f3b600605ad",
    "model-00002-of-00002.safetensors": "920a8cc9d3c81668f18014a69bb041ab8bab22a31640a713f90f5e7580e2f126",
}
EXPECTED = [
    16,
    198,
    17,
    198,
    18,
    198,
    19,
    198,
    20,
    198,
    21,
    198,
    22,
    198,
    23,
    198,
    24,
    198,
    16,
    15,
    198,
    16,
    16,
    198,
    16,
    17,
    198,
    16,
    18,
    198,
    16,
    19,
]
REFUSAL = {"unsupported": "awq", "minimum_sm": 75, "sm": 70}
STAGGERED_DIGEST = "396ad0af38bf8af4ee22fd4399af2e8a19c9452131bed08ca0602dd884181bed"
PROMPTS = {
    "single": "24ef43a36781aae145dc90fd479d4c71bdec36800f76cce9cdcebd131721dce6",
    "staggered": "a1cf070478158ba1e0cc1208c0cf591709d7725468b5b55576a16569f1d5da5b",
}


def ids_digest(ids):
    payload = (json.dumps(ids, separators=(",", ":"), allow_nan=False) + "\n").encode()
    return hashlib.sha256(payload).hexdigest()


def check_files(root):
    if root.name != MODEL or {p.name for p in root.glob("*.safetensors")} != {
        k for k in FILES if k.endswith(".safetensors")
    }:
        raise ValueError("Use the unmodified pinned Qwen AWQ directory")
    for name, expected in FILES.items():
        h = hashlib.sha256()
        with (root / name).open("rb") as stream:
            while data := stream.read(4 * 1024**2):
                h.update(data)
        if h.hexdigest() != expected:
            raise ValueError(f"Unexpected file digest for {name}")


def classify(log):
    m = CAPABILITY.search(log)
    if not m or m.groups() != ("awq", "75", "70"):
        raise ValueError("The default engine did not report the expected AWQ rejection")
    return {"unsupported": m[1], "minimum_sm": int(m[2]), "sm": int(m[3])}


def validate(record, *, fa3=False):
    if (
        record.get("default") != REFUSAL
        or record.get("revision") != REVISION
        or record.get("files") != FILES
    ):
        raise ValueError("Incorrect reference or checkpoint")
    data = record["plugin"]
    required = {
        "model": MODEL,
        "vllm": "0.19.1",
        "torch": "2.10.0+cu128",
        "gpu": "NVIDIA TITAN V",
        "backend": "kuda",
        "int4": "awq",
        "graph_mode": "FULL_DECODE_ONLY",
        "quantization": "kuda_awq",
        "paths": ["fa3_decode" if fa3 else "decode", "prefill"],
        "projections": ["awq"],
        "attention": ["CUSTOM"],
    }
    if any(data.get(k) != v for k, v in required.items()):
        raise ValueError("Wrong device, runtime or trace")
    if data["config"] != {
        "dtype": "half",
        "max_model_len": 256,
        "max_num_seqs": 4,
        "max_num_batched_tokens": 128,
        "gpu_memory_utilization": 0.8,
        "enforce_eager": False,
        "enable_prefix_caching": False,
        "enable_chunked_prefill": True,
        "disable_log_stats": True,
        "seed": 42,
    } or data["compilation"] != {
        "mode": 0,
        "cudagraph_mode": "FULL_DECODE_ONLY",
        "cudagraph_capture_sizes": [1, 2, 3, 4],
    }:
        raise ValueError("Unexpected reporting configuration")
    warm, reps = data["warmup"], data["reps"]
    if (warm, reps) != (2, 5):
        raise ValueError("Missing warmup or repetitions")
    metrics = {}
    for case, lengths, steps in (
        ("single", [32], [0]),
        ("staggered", [32, 10, 20, 16], [0, 4, 8, 16]),
    ):
        run = data["runs"][case]
        rows = run["rows"]
        if ids_digest(run["prompts"]) != PROMPTS[case]:
            raise ValueError("AWQ prompt drift")
        if (
            run["lengths"] != lengths
            or run["steps"] != steps
            or [r["iteration"] for r in rows] != list(range(-warm, reps))
        ):
            raise ValueError("Incomplete run")
        for row in rows:
            if case == "staggered" and ids_digest(row["outputs"]) != STAGGERED_DIGEST:
                raise ValueError("Unexpected staggered outputs")
            gpu = row["gpu"]
            if (
                gpu["sw_slowdown"]
                or gpu["hw_slowdown"]
                or not 0 < gpu["temp_c"] < 85
                or not 0 < gpu["gpu_w"] < 500
            ):
                raise ValueError("Unusable GPU reading or thermal slowdown")
            if (
                not math.isfinite(row["wall_ms"])
                or row["wall_ms"] <= 0
                or list(map(len, row["outputs"])) != lengths
                or row["outputs"][0] != EXPECTED
                or row["outputs"] != rows[0]["outputs"]
                or len(row["arrival_ms"]) != len(lengths)
                or not all(x < y for x, y in zip(row["arrival_ms"], row["arrival_ms"][1:]))
                or row["arrival_ms"][-1] >= row["finish_ms"][0]
            ):
                raise ValueError("Unexpected AWQ outputs or request overlap")
            if case == "single":
                decoded = row["finish_ms"][0] - row["first_ms"][0] - row["arrival_ms"][0]
                if decoded <= 0 or not math.isclose(
                    31000 / decoded, row["decode_tps"], rel_tol=1e-8
                ):
                    raise ValueError("Incorrect decode rate")
            # first_ms is relative to each arrival, finish_ms to the batch start.
            if any(
                not 0 <= a < a + f <= e <= row["wall_ms"]
                for a, f, e in zip(
                    row["arrival_ms"], row["first_ms"], row["finish_ms"], strict=True
                )
            ):
                raise ValueError("Invalid request timing")
        med = statistics.median(r["wall_ms"] for r in rows[warm:])
        metrics[case] = {
            "wall_ms": med,
            "end_to_end_tps": 1000 * sum(lengths) / med,
            "first_ms": statistics.median(r["first_ms"][0] for r in rows[warm:]),
        }
    return metrics


def run(model, root, backend, emit, answer=False, *, fa3=False):
    if fa3 and backend != "kuda":
        raise ValueError("Only the KUDA process may enable FA3")
    path = root / (backend + ".json")
    env = {k: v for k, v in os.environ.items() if k not in {"LD_PRELOAD", "PYTHONSTARTUP"}}
    env.update(
        VLLM_HOST_IP="127.0.0.1",
        VLLM_PLUGINS="kuda" if backend == "kuda" else "",
        HF_HUB_OFFLINE="1",
        DO_NOT_TRACK="1",
        PYTHONNOUSERSITE="1",
    )
    cmd = [
        sys.executable,
        "-u",
        str(SCRIPT),
        str(model),
        str(path),
        "--backend",
        backend,
        "--int4",
        "awq",
        "--graph",
        "--warmup",
        "2",
        "--reps",
        "5",
        "--progress",
    ]
    if answer:
        cmd.append("--answer")
    if fa3:
        cmd.append("--fa3")
    emit("start", backend=backend)
    lines = []
    with subprocess.Popen(
        cmd, cwd=root, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
    ) as proc:
        for line in proc.stdout:
            lines.append(line)
            if line.startswith("KUDA_EVENT "):
                marker = json.loads(line.split(" ", 1)[1])
                if marker.get("event") == "tokens" and marker.get("ids") == EXPECTED:
                    emit("sample", backend=backend, ids=EXPECTED)
                if marker.get("event") == "loaded":
                    emit("loaded", backend=backend, gpu=marker["gpu"])
                if answer and marker.get("event") == "answer":
                    emit(
                        "answer",
                        backend=backend,
                        question=marker["question"],
                        text=marker["text"],
                        finished=marker["finished"],
                    )
            trial = re.match(r"^(single|staggered) (-?\d+) ([0-9.]+) ", line)
            if trial:
                emit("trial", case=trial[1], iteration=int(trial[2]), wall_ms=float(trial[3]))
        code = proc.wait()
    if backend == "default":
        if code == 0 or path.exists():
            raise RuntimeError("Default AWQ ran. This setup does not demonstrate the refusal.")
        refusal = classify("".join(lines))
        emit("refused", **refusal)
        return refusal
    if code or not path.is_file():
        raise RuntimeError("KUDA engine failed. Run vllm_decode.py directly for a local traceback.")
    return json.loads(path.read_text())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path, nargs="?")
    p.add_argument("output", type=Path, nargs="?")
    p.add_argument("--fa3", action="store_true", help="Require KUDA paged FA3 decode")
    p.add_argument("--check", type=Path, metavar="FILE", help="Check a saved run offline")
    p.add_argument("--answer", action="store_true", help="Stream one extra, untimed answer")
    args = p.parse_args()
    if args.check is not None:
        if args.model or args.output or args.answer:
            p.error("--check takes only a saved run and optionally --fa3")
        record = json.loads(args.check.read_bytes())
        metrics = validate(record, fa3=args.fa3)
        print(json.dumps({"paths": record["plugin"]["paths"], **metrics}, allow_nan=False))
        return
    if args.model is None or args.output is None:
        p.error("Provide a local model directory and a new output file")
    if args.output.exists():
        p.error("Use a new output path")
    if importlib.metadata.version("vllm") != "0.19.1":
        p.error("This comparison pins vLLM 0.19.1")
    start = time.monotonic()

    def emit(event, **fields):
        print(
            json.dumps(
                {"event": event, "seconds": round(time.monotonic() - start, 3), **fields},
                allow_nan=False,
            ),
            flush=True,
        )

    emit("verify", model=MODEL, revision=REVISION)
    model = args.model.resolve()
    check_files(model)
    emit("verified", files=len(FILES))
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        baseline = run(model, root, "default", emit, args.answer)
        plugin = run(model, root, "kuda", emit, args.answer, fa3=args.fa3)
    if args.answer:
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(model / "tokenizer.json"))
        sample = plugin["untimed_answer"]
        if tok.decode(sample["ids"], skip_special_tokens=True).strip() != sample["text"]:
            raise RuntimeError("Answer does not match the model token IDs")
    record = {"files": FILES, "revision": REVISION, "default": baseline, "plugin": plugin}
    metrics = validate(record, fa3=args.fa3)
    write_record(args.output, record)
    if args.fa3:
        emit("traces", attention=plugin["paths"], projections=plugin["projections"])
    emit("verified_run", **metrics)


if __name__ == "__main__":
    main()
