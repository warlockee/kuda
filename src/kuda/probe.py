"""Print a small, offline hardware intake report. No CUDA initialization or uploads.

Run from an installed KUDA package or run this one file on a prospective host
with Python 3.10+. Review the reported hardware and versions before sharing.
This inventory cannot establish model correctness, usable VRAM or performance.
"""

import argparse
import csv
import json
import platform
import re
import subprocess
from importlib import metadata, util
from pathlib import Path

TARGETS = (70, 75, 80, 86, 87, 89)
PACKAGES = ("torch", "vllm", "gguf", "tokenizers")


def runtime(name):
    try:
        value = metadata.version(name)
        if re.fullmatch(r"[0-9][a-zA-Z0-9.+_-]{0,63}", value):
            return value
        return "custom-version"
    except metadata.PackageNotFoundError:
        spec = util.find_spec(name)
        # Direct script mode puts src/kuda on sys.path. Its own gguf.py
        # must never be confused with the optional upstream gguf package.
        if (
            spec
            and spec.origin
            and Path(spec.origin).resolve().parent != Path(__file__).resolve().parent
        ):
            return "source-available"
        return "not-detected"


def parse(text):
    devices = []
    for row in csv.reader(text.splitlines(), skipinitialspace=True):
        if len(row) != 4:
            raise ValueError("Expected four GPU fields")
        name, driver, cap, total = (x.strip() for x in row)
        if not (
            re.fullmatch(r"[a-zA-Z0-9 ._()+/-]{1,96}", name)
            and re.fullmatch(r"[0-9.]{3,20}", driver)
            and re.fullmatch(r"\d{1,2}\.\d", cap)
            and re.fullmatch(r"\d{1,7}", total)
            and int(total) > 0
        ):
            raise ValueError("Malformed device inventory")
        sm = int(cap.replace(".", ""))
        devices.append(
            {
                "model": name,
                "driver": driver,
                "sm": sm,
                "memory_mib": int(total),
                "listed_build_target": sm in TARGETS,
            }
        )
    return devices


def inventory():
    message = "inventory-only"
    devices = []
    try:
        data = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,compute_cap,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=12,
            stderr=subprocess.DEVNULL,
        )
        devices = parse(data)
        if not any(x["listed_build_target"] for x in devices):
            message = "no-listed-nvidia-target"
    except (OSError, subprocess.SubprocessError, ValueError):
        message = "nvidia-inventory-unavailable"
    return {
        "schema": "kuda.intake.v1",
        "status": message,
        "os": platform.system(),
        "cpu_arch": platform.machine(),
        "python": platform.python_version(),
        "packages": {name: runtime(name) for name in PACKAGES},
        "physical_devices": devices,
        "inference_verified": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="New local JSON file, defaults to stdout")
    args = parser.parse_args()
    report = inventory()
    body = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        with args.output.open("x", encoding="utf8") as file:
            file.write(body)
    else:
        print(body, end="")
    if report["status"] != "inventory-only":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
