"""One fresh ROCm process for a local GGUF. No downloads, HTTP or CUDA driver shim."""

import argparse
import hashlib
import json
import math
import re
import subprocess
import time
from pathlib import Path
from statistics import median

if __package__:
    from ._records import write_record
else:
    from _records import write_record

HERE = Path(__file__).resolve().parent
FIXTURE = HERE / "results/titan-v/fixtures/qwen-128.ids"
FIXTURE_ID = "c11c9f3f2142e2d4ff0565f4e33d7d4cc6d65c9c50f4c5e80d77556008539894"
MODELS = {
    "small": "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db",
    "q4": "d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785",
    "q6": "cb042ccd76795a8830d6be6bd4165245847cc68e41797b13bd61aed4c2cfbce6",
}
SMALL_PROMPT = [785, 6722, 315, 9625, 374]
SMALL_OUTPUT = [
    12095,
    13,
    1084,
    374,
    279,
    7772,
    3283,
    304,
    4505,
    323,
    279,
    2086,
    7772,
    304,
    279,
    1879,
]
MODES = ("answers", "block4", "wmma", "graph", "llama")
WARMUP, REPS = 2, 5


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def need(condition, message):
    if not condition:
        raise ValueError(message)


def reference(tag):
    if tag == "small":
        return [("en-france", SMALL_PROMPT, SMALL_OUTPUT)], 16, []
    data = json.loads((HERE / "results/fa3" / f"answers-{tag}.json").read_bytes())
    need(data["weights_sha256"] == MODELS[tag], "Unexpected reference file")
    return (
        [(x["case"], x["input"], x["previous"]["ids"]) for x in data["results"]],
        data["limit"],
        data["stop"],
    )


def answers(model, tag):
    import torch

    prompts, limit, stop = reference(tag)
    session = model.session(256, graph=True)
    rows = []
    for name, ids, expected in prompts:
        tokens = torch.tensor([ids], device="cuda")
        actual = session.generate(tokens, limit, stop=stop)[0].tolist()
        rows.append({"case": name, "ids": actual, "exact": actual == expected})
    return rows


def replay(model, mode):
    import torch

    flat = torch.tensor([int(i) for i in FIXTURE.read_text().split()], device="cuda")
    need(flat.numel() == 192, "Expected a 128 + 64 fixture")
    prompt, steps = flat[None, :128], flat[128:].split(1)
    session = model.session(
        256,
        graph=True,
        prefill_graph=mode == "graph",
        prefill_chunk_size=4 if mode == "block4" else 128,
    )
    torch.cuda.synchronize()
    rows = []
    for iteration in range(-WARMUP, REPS):
        start = time.perf_counter_ns()
        logits = session.prefill(prompt)
        top = [logits.argmax(-1).item()]
        first = time.perf_counter_ns()
        for token in steps:
            last = session.step(token, copy=False)
            top.append(last.argmax(-1).item())
        end = time.perf_counter_ns()
        need(
            torch.isfinite(logits).all().item() and torch.isfinite(last).all().item(),
            "Nonfinite logits",
        )
        rows.append(
            {
                "iteration": iteration,
                "first_ms": (first - start) / 1e6,
                "decode_ms": (end - first) / 1e6,
                "top1": top,
            }
        )
    need(
        session.prefill_graph.captures == int(mode == "graph") and session.graph is not None,
        "Unexpected graph schedule",
    )
    return rows


def run_llama(model, runner, record):
    # This is the repository's C++ fixture reader linked to the local HIP build.
    # The process has no dependency on torch, the KUDA package or the Python HIP bridge.
    exe = runner.resolve(strict=True)
    linked = subprocess.check_output(["ldd", str(exe)], text=True, timeout=20)
    libs = re.findall(r"(lib(?:llama|ggml)\S+) => (.+?) \(0x[0-9a-f]+\)", linked)
    need(
        "libggml-hip" in linked
        and "libllama" in linked
        and not any(s in linked for s in ("not found", "libtorch", "libkuda", "libpython")),
        "Expected an independent HIP llama.cpp runner",
    )
    record["runner"] = digest(exe)
    record["libraries"] = {key: digest(Path(path)) for key, path in libs}
    call = subprocess.run(
        [exe, model, FIXTURE, "128", str(REPS), str(WARMUP), "--backend-greedy"],
        timeout=240,
        text=True,
        capture_output=True,
        check=False,
    )
    if call.returncode:
        raise RuntimeError(call.stderr[-1500:])
    need(
        "using device ROCm0 (AMD Radeon RX 7600 XT)" in call.stderr
        and "offloaded 37/37 layers to GPU" in call.stderr
        and re.search(r"flash_attn\s*=\s*disabled", call.stderr)
        and re.search(r"ROCm0 KV buffer size\s*=\s*36\.00 MiB", call.stderr),
        "Expected full RX 7600 XT offload with 256 FP16 cache slots and FA off",
    )
    record.update(offload=37, flash_attention=False)
    return [json.loads(line) for line in call.stdout.splitlines() if line.strip()]


def telemetry():
    result = json.loads(
        subprocess.check_output(["amd-smi", "metric", "-p", "-t", "--json"], text=True, timeout=30)
    )["gpu_data"]
    gpu = next(d for d in result if d["gpu"] == 0)
    temps = gpu["temperature"]
    power = gpu["power"]
    need(
        all(temps[name]["unit"] == "C" for name in ("edge", "hotspot", "mem")),
        "Expected edge, hotspot and VRAM temperatures",
    )
    row = {key: temps[key]["value"] for key in ("edge", "hotspot", "mem")}
    row["status"] = power["throttle_status"]
    need(
        row["status"] == "UNTHROTTLED"
        and 0 < row["edge"] < 75
        and 0 < row["hotspot"] < 90
        and 0 < row["mem"] < 90,
        "Stop the test and check cooling",
    )
    return row


def rates(rows):
    need([r["iteration"] for r in rows] == list(range(-WARMUP, REPS)), "Wrong trial count")
    for row in rows:
        need(
            len(row["top1"]) == 65
            and row["top1"] == rows[0]["top1"]
            and all(type(v) is int and 0 <= v < 151936 for v in row["top1"]),
            "Changed top-1",
        )
        need(
            all(math.isfinite(row[k]) and 0 < row[k] < 60_000 for k in ("first_ms", "decode_ms")),
            "Invalid timing",
        )
    timed = rows[WARMUP:]
    return (
        median(r["first_ms"] for r in timed),
        64_000 / median(r["decode_ms"] for r in timed),
        median(r["first_ms"] + r["decode_ms"] for r in timed),
    )


def run(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    need(
        (args.mode == "llama") == (args.runner is not None),
        "Pass --runner only for the independent llama.cpp path",
    )
    need(digest(FIXTURE) == FIXTURE_ID, "Fixture changed")
    checksum = digest(args.model)
    tag = next((k for k, v in MODELS.items() if v == checksum), None)
    need(
        tag and (tag != "small" or args.mode == "answers"), "Use a pinned GGUF and compatible mode"
    )
    record = {
        "gpu": "AMD Radeon RX 7600 XT",
        "mode": args.mode,
        "model": tag,
        "weights": checksum,
        "fixture": FIXTURE_ID,
        "suite": digest(Path(__file__)),
    }
    if args.smi:
        record["before"] = telemetry()
    if args.mode == "llama":
        rows = run_llama(args.model, args.runner, record)
    else:
        import torch

        from kuda import Decoder, _hip

        props = _hip.device_info(0)
        need(props.name == record["gpu"], "Expected an RX 7600 XT")
        record.update(
            arch=_hip.ARCH,
            torch=str(torch.__version__),
            hip=torch.version.hip,
            source=_hip.fingerprint(_hip.sources()),
            images={name: _hip._digest(_hip._image(name)) for name in _hip.MODULES},
        )
        with torch.inference_mode():
            start = time.perf_counter_ns()
            model = Decoder.load(args.model)
            torch.cuda.synchronize()
            record["load_ms"] = (time.perf_counter_ns() - start) / 1e6
            record["layers"] = model.cfg.layers
            rows = answers(model, tag) if args.mode == "answers" else replay(model, args.mode)
            record["peak_allocated"] = torch.cuda.max_memory_allocated()
    if args.smi:
        record["after"] = telemetry()
    record["rows"] = rows
    if args.mode == "answers":
        matched = sum(r["exact"] for r in rows)
        print(f"{tag}: {matched}/{len(rows)} exact reference sequences")
        if matched != len(rows):
            print("Inspect:", [r["case"] for r in rows if not r["exact"]])
    else:
        first, decode, total = rates(rows)
        print(
            f"{tag} {args.mode} | first {first:.2f} ms | decode {decode:.2f} tok/s | total {total:.2f} ms"
        )
    write_record(args.output, record)
    if args.mode == "answers" and not all(r["exact"] for r in rows):
        raise SystemExit("Reference diverged. Inspect the saved token IDs.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--runner", type=Path)
    parser.add_argument(
        "--smi", action="store_true", help="Sample amd-smi before and after the run"
    )
    run(parser.parse_args())
