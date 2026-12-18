"""Run balanced, temperature-gated TITAN V comparisons from local inputs.

Start from a new directory. The two engines never run concurrently. Requires the
standalone, dynamically linked runners from build_hybrid_baseline.sh. No network.
"""

import argparse
import csv
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

if __package__:
    from ._records import write_record
else:
    from _records import write_record

HERE = Path(__file__).resolve().parent
PIN = "f48d38cc2985ac28cab5e6414623ddaedcee496d"
FIXTURES = {
    "fixed": ("9B", ["--prompt", "128", "--steps", "64", "--warmup", "3", "--reps", "9"]),
    "long": ("9B", ["--prompt", "512", "--steps", "64", "--warmup", "2", "--reps", "5"]),
    "code": ("9B", ["--generate", "--steps", "32", "--warmup", "3", "--reps", "9"]),
    "tiny": ("0.8B", ["--prompt", "128", "--steps", "64", "--warmup", "2", "--reps", "5"]),
}


def parse_sensor(line):
    items = [v.strip() for v in next(csv.reader([line]))]
    if (
        len(items) != 5
        or items[3] not in ("Active", "Not Active")
        or items[4] not in ("Active", "Not Active")
    ):
        raise ValueError("Expected temperature, power, SM clock and both thermal flags")
    return {
        "celsius": int(items[0]),
        "watts": float(items[1]),
        "sm_mhz": int(items[2]),
        "thermal": any(v == "Active" for v in items[3:]),
    }


def gated(cmd, target, args):
    """Observe a physical device. Cleanly abort a trial if its declared limit is reached."""
    names = (
        "temperature.gpu,power.draw,clocks.current.sm,"
        "clocks_event_reasons.sw_thermal_slowdown,clocks_event_reasons.hw_thermal_slowdown"
    )
    sensor = [
        "nvidia-smi",
        "-i",
        str(args.gpu),
        "--query-gpu=" + names,
        "--format=csv,noheader,nounits",
        "-lms",
        "500",
    ]
    start = time.monotonic()
    proc = None
    samples = []
    with subprocess.Popen(sensor, stdout=subprocess.PIPE, text=True) as monitor:
        try:
            for line in monitor.stdout:
                sample = parse_sensor(line)
                if proc is None:
                    if time.monotonic() - start > args.timeout:
                        raise TimeoutError(
                            "Device did not reach the specified starting temperature"
                        )
                    if sample["celsius"] > args.start_c or sample["thermal"]:
                        continue
                    print(target.parent.name, target.stem, "begin", sample["celsius"], flush=True)
                    # The Python wrapper may itself spawn llama.cpp. Stop the
                    # whole trial on an over-temperature or failed sensor read.
                    proc = subprocess.Popen(cmd, start_new_session=True)
                    started = time.monotonic()
                sample["seconds"] = round(time.monotonic() - started, 3)
                samples.append(sample)
                if sample["thermal"] or sample["celsius"] >= args.stop_c:
                    raise RuntimeError("Thermal guard reached. Aborting this trial.")
                if time.monotonic() - started > args.timeout:
                    raise TimeoutError("Trial timeout")
                if proc.poll() is not None:
                    if proc.returncode or not target.is_file():
                        raise RuntimeError(f"Trial failed for {target.name}")
                    return samples
            raise RuntimeError("Telemetry stream stopped")
        finally:
            if proc is not None and proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                    proc.wait(timeout=5)
                except (ProcessLookupError, subprocess.TimeoutExpired):
                    pass
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
            if monitor.poll() is None:
                monitor.terminate()
                try:
                    monitor.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    monitor.kill()
                    monitor.wait()


def select_gpu(index):
    """Use the same physical GPU for nvidia-smi and both child processes."""
    import re

    uuid = subprocess.check_output(
        ["nvidia-smi", "-i", str(index), "--query-gpu=uuid", "--format=csv,noheader"], text=True
    ).strip()
    if not re.fullmatch(r"GPU-[0-9a-fA-F-]{36}", uuid):
        raise ValueError("Expected one physical NVIDIA GPU")
    os.environ.update(CUDA_VISIBLE_DEVICES=uuid, CUDA_DEVICE_ORDER="PCI_BUS_ID")


def jobs(suites):
    for suite in suites:
        if suite == "routes":
            order = ["lrs", "kgraph", "krs", "kfull", "lfull"]
            for r, variants in [(1, order), (2, order[::-1])]:
                sizes = (("tiny", "0.8B"), ("main", "9B"))
                for name, size in sizes if r == 1 else sizes[::-1]:
                    for mode in variants:
                        opts = ["--reuse"] if mode in ("lrs", "krs", "kgraph") else []
                        if mode == "kgraph":
                            opts.extend(["--graph-tokens", "32"])
                        yield suite, f"{name}-{mode}{r}", size, mode[0] == "l", opts
        elif suite in ("mixed", "challenge"):
            # Observe both shared prefixes on the independent reference.
            # Every pair uses L K K L with a fresh process for each run.
            for plan in ("standard", "tiled"):
                for mode in ("l1", "k1", "k2", "l2"):
                    llama = mode.startswith("l")
                    opts = ["--reuse", "--example", suite]
                    if plan == "tiled":
                        opts.append("--tiled")
                    elif not llama:
                        opts.extend(["--graph-tokens", "32"])
                    yield suite, f"{plan}-{mode}", "9B", llama, opts
        elif suite in ("packed", "adaptive"):
            for name, (size, params) in FIXTURES.items():
                for mode in ("l1", "k1", "k2", "l2"):
                    llama = mode[0] == "l"
                    opts = ["--adaptive"] if suite == "adaptive" and not llama else []
                    yield suite, f"{name}-{mode}", size, llama, params + opts
        else:
            raise ValueError(f"Unknown suite {suite}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", type=Path, help="Root populated by examples/qwen35_inputs.py")
    parser.add_argument(
        "baseline", type=Path, help="Directory containing runner, router and build/bin"
    )
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--suites",
        nargs="+",
        choices=("adaptive", "packed", "routes", "mixed", "challenge"),
        default=["adaptive", "routes", "packed"],
    )
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--start-c", type=int, default=62)
    parser.add_argument("--stop-c", type=int, default=85)
    parser.add_argument("--timeout", type=int, default=480)
    parser.add_argument("--library-dir", type=Path, action="append", default=[])
    args = parser.parse_args()
    if (
        args.output.exists()
        or args.gpu < 0
        or len(args.suites) != len(set(args.suites))
        or not 1 <= args.start_c < args.stop_c <= 90
        or args.timeout <= 0
    ):
        parser.error("Use a fresh directory, unique suites and valid limits")
    args.output.mkdir(parents=True)
    select_gpu(args.gpu)
    for suite, name, size, llama, options in jobs(args.suites):
        directory = args.output / suite
        directory.mkdir(exist_ok=True)
        target = directory / (name + ".json")
        source = args.models / f"Qwen3.5-{size}-GGUF"
        model = source / ("Qwen3.5-9B-Q4_K_M.gguf" if size == "9B" else "Qwen3.5-0.8B-Q4_0.gguf")
        routing = suite in ("routes", "mixed", "challenge")
        script = "hybrid_routes.py" if routing else "hybrid_bench.py"
        cmd = [
            sys.executable,
            str(HERE / script),
            str(model),
            str(source / "tokenizer.json"),
            str(target),
            *options,
        ]
        if llama:
            binary = "router" if routing else "runner"
            cmd.extend(
                [
                    "--llama-runner",
                    str(args.baseline / binary),
                    "--llama-commit",
                    PIN,
                    "--library-dir",
                    str(args.baseline / "build/bin"),
                ]
            )
            for lib in args.library_dir:
                cmd.extend(["--library-dir", str(lib)])
        samples = gated(cmd, target, args)
        data = json.loads(target.read_text())
        if data["engine"]["sm"] != 70 or data["engine"]["device"] != "NVIDIA TITAN V":
            raise ValueError("This comparison requires a TITAN V")
        digest = hashlib.sha256(target.read_bytes()).hexdigest()
        write_record(
            directory / (name + ".telemetry.json"),
            {
                "record_sha256": digest,
                "start_limit_c": args.start_c,
                "stop_limit_c": args.stop_c,
                "samples": samples,
            },
        )
        print(name, "peak", max(r["celsius"] for r in samples), "C", flush=True)


if __name__ == "__main__":
    main()
