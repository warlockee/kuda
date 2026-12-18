"""Observe one long-prompt run and sample hardware state without changing any settings."""

import argparse
import csv
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

if __package__:
    from .report import stats
else:
    from report import stats

FIELDS = (
    "temperature.gpu,power.draw,clocks.sm,"
    "clocks_throttle_reasons.sw_thermal_slowdown,"
    "clocks_throttle_reasons.hw_thermal_slowdown"
)


def query(index):
    return [
        "nvidia-smi",
        "-i",
        str(index),
        "--query-gpu=" + FIELDS,
        "--format=csv,noheader,nounits",
    ]


def parse(line):
    try:
        temp, power, clock, sw, hw = next(csv.reader([line], skipinitialspace=True))
        if {sw, hw} - {"Active", "Not Active"}:
            return None
        # Some newer drivers report fractional degrees, even with nounits.
        temperature, watts = float(temp), float(power)
        if not math.isfinite(temperature) or not math.isfinite(watts):
            return None
        return {
            "temp_c": int(temperature) if temperature.is_integer() else temperature,
            "gpu_w": watts,
            "sm_mhz": int(clock),
            "sw_slowdown": sw == "Active",
            "hw_slowdown": hw == "Active",
        }
    except (ValueError, StopIteration):
        return None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("engine", choices=["kuda", "llama"])
    p.add_argument("model", type=Path)
    p.add_argument("tokens", type=Path)
    p.add_argument("--runner", type=Path)
    p.add_argument("--gpu", type=int, default=0, help="Physical nvidia-smi index")
    p.add_argument("--start-max", type=int, default=65, help="Skip if the card is warmer than this")
    args = p.parse_args()
    if not shutil.which("nvidia-smi") or (args.engine == "llama" and not args.runner):
        p.error("Needs nvidia-smi and a runner for llama.cpp")
    if len(args.tokens.read_text().split()) != 1088:
        p.error("Use the 1024 + 64 fixture from run_sampler.sh")
    cmd = query(args.gpu)
    start = parse(subprocess.check_output(cmd, text=True).strip())
    if start is None:
        p.error("Telemetry unavailable on this driver")
    if start["temp_c"] > args.start_max:
        p.error(f"GPU starts at {start['temp_c']} C. Let it cool before collecting this control.")
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": str(args.gpu),
        "OMP_NUM_THREADS": "2",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "2",
        "TOKENIZERS_PARALLELISM": "false",
    }
    if args.engine == "kuda":
        run = [
            sys.executable,
            str(Path(__file__).with_name("language.py")),
            str(args.model),
            str(args.tokens),
            "--prompt",
            "1024",
            "--reps",
            "9",
            "--warmup",
            "3",
        ]
    else:
        run = [
            str(args.runner.resolve()),
            str(args.model),
            str(args.tokens),
            "1024",
            "9",
            "3",
            "--backend-greedy",
        ]
    with tempfile.TemporaryFile(mode="w+") as log:
        monitor = subprocess.Popen(["stdbuf", "-oL", *cmd, "--loop-ms=500"], stdout=log)
        try:
            output = subprocess.check_output(run, text=True, env=env)
        finally:
            monitor.terminate()
            monitor.wait()
        log.seek(0)
        samples = [s for line in log if (s := parse(line.strip())) is not None]
    if not samples:
        raise ValueError("No device samples collected")
    rows = [json.loads(x) for x in output.splitlines()]
    if [x["iteration"] for x in rows] != list(range(-3, 9)):
        raise ValueError("Incomplete control")
    runs = rows[3:]
    result = {
        "engine": args.engine,
        "model": args.model.name,
        "initial": start,
        "max_c": max(s["temp_c"] for s in samples),
        "sw_samples": sum(s["sw_slowdown"] for s in samples),
        "hw_samples": sum(s["hw_slowdown"] for s in samples),
        "sample_interval_ms": 500,
        "sample_scope": "entire process including model load",
        "observations": samples,
        "runs": rows,
        "first_ms": stats([x["first_ms"] for x in runs]),
        "decode_tps": stats([64000 / x["decode_ms"] for x in runs]),
    }
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
