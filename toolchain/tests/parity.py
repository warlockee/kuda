#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Rebuild with NVCC, compare all 86 production entry points on a real GPU."""

import argparse
import concurrent.futures
import hashlib
import json
import os
import subprocess as sp
import sys
import tempfile
from pathlib import Path

root = Path(__file__).resolve().parents[1]
SMS = ("70", "75", "80", "86", "87", "89")
NAMES = ("nvcc.cubin", "probes-a.cubin", "probes-b.cubin")


def digests(sm, folder):
    files = [folder / name for name in NAMES] + [root / f"share/ops.sm_{sm}.cubin"]
    result = {}
    for path in files:
        data = path.read_bytes()
        if (
            len(data) < 64
            or data[:6] != b"\x7fELF\x02\x01"
            or data[18:20] != b"\xbe\x00"
            or data[48] != int(sm)
        ):
            raise ValueError(f"Expected a native CUDA sm_{sm} image in {path}")
        result[path.name] = hashlib.sha256(data).hexdigest()
    for path in (root / "src/ops.txt", root / "share/ops.json"):
        result[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return {"sm": int(sm), "sha256": result}


def prepare(sm, tmp):
    tmp.mkdir(mode=0o700)
    ref, test_a, test_b = (tmp / x for x in NAMES)
    args = ["-arch=sm_" + sm, "-std=c++20", "-O3", "--cubin"]
    sp.run(["bin/nvcc-volta", *args, "src/ops.cu", "-o", ref], check=True)
    sp.run(["bin/nvcc-volta", *args, "tests/probes.cu", "-o", test_a], check=True)
    sp.run(["bin/kvcc", *args, "tests/probes.cu", "-o", test_b], check=True)

    with (tmp / "parity.json").open("x") as f:
        json.dump(digests(sm, tmp), f, sort_keys=True, indent=2)
        f.write("\n")


def verify(dev, sm, tmp, record=None):
    if json.loads((tmp / "parity.json").read_text()) != digests(sm, tmp):
        raise ValueError("Parity bundle or installed operators changed")
    from cross import cases
    from kuda_volta import Session

    with Session(int(dev)) as session:
        if session.sm != int(sm):
            raise RuntimeError(f"Selected device is sm_{session.sm}. Expected sm_{sm}")
    ref, test_a, test_b = (tmp / x for x in NAMES)
    log = sp.run(
        ["bin/kuda-opseq", ref, f"share/ops.sm_{sm}.cubin", dev, test_a, test_b],
        check=False,
        text=True,
        stdout=sp.PIPE,
        stderr=sp.STDOUT,
    )
    if log.returncode:
        raise RuntimeError(f"opseq on {dev} failed\n{log.stdout}")
    lines = log.stdout.splitlines()
    checks = [s.split()[-1] for s in lines if " OK (bit-exact)" in s]
    extra = {"sh2test", "scaletest", "bptest", "htest", "red_test", "mma_test"}
    primary = set(checks) - extra
    other = set(cases())
    expected = set((root / "src/ops.txt").read_text().splitlines())
    if (
        len(checks) != 92
        or not extra <= set(checks)
        or primary & other
        or len(expected) != 86
        or len(primary) != 36
        or primary | other != expected
    ):
        raise RuntimeError("unexpected test coverage\n" + log.stdout)
    repeat = sp.run(
        [sys.executable, "-B", "tests/cross.py", dev, ref],
        check=False,
        text=True,
        stdout=sp.PIPE,
        stderr=sp.STDOUT,
    )
    if repeat.returncode:
        raise RuntimeError(f"additional comparison on {dev} failed\n{repeat.stdout}")
    checked = {s[5:] for s in repeat.stdout.splitlines() if s.startswith("PASS ")}
    if not other <= checked:
        raise RuntimeError("incomplete comparison")
    if record:
        result = {
            "gpu": session.name,
            **digests(sm, tmp),
            "opseq": sorted(primary),
            "canaries": sorted(other),
            "probes": sorted(extra),
            "comparison": "byte-identical on the tested inputs",
            "summary": lines[-1],
        }
        with record.open("x") as file:
            json.dump(result, file, indent=2)
            file.write("\n")
    return (
        f"GPU {dev} sm_{sm} | {lines[-1]}\n"
        f"PASS {len(primary)} KUDA operators in opseq + {len(other)} more with canaries. "
        "All 86 byte-identical to NVCC on these inputs. Six test-only kernels counted separately."
    )


def one_pair(pair):
    dev, sm = pair
    with tempfile.TemporaryDirectory(prefix="ku-parity-") as tmp:
        folder = Path(tmp) / "images"
        prepare(sm, folder)
        return verify(dev, sm, folder)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--prepare", type=Path, help="Compile test images into a new folder")
    mode.add_argument("--check", type=Path, help="Run prebuilt test images from a trusted folder")
    p.add_argument("--record", type=Path, help="New file for a successful --check")
    p.add_argument("--sm", choices=SMS)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("pairs", nargs="*", help="Visible GPU and SM pairs, for example 0:70 1:75")
    a = p.parse_args()
    if a.record:
        if not a.check or a.record.exists() or a.record.is_symlink():
            p.error("Use --record with --check and an unused output path")
        a.record = a.record.absolute()
    folder = a.prepare or a.check
    if folder:
        if not a.sm or a.pairs or a.device < 0:
            p.error("Use --sm and a nonnegative device ordinal, without positional pairs")
        folder = folder.resolve()
    elif not a.pairs or a.sm:
        p.error("Specify --prepare/--check and --sm, or a list of device:SM pairs")
    os.chdir(root)
    sys.path.insert(0, str(root / "python"))
    os.environ["PYTHONPATH"] = str(root / "python")
    if a.prepare:
        prepare(a.sm, folder)
        print("Prepared sm_" + a.sm, folder)
    elif a.check:
        print(verify(str(a.device), a.sm, folder, a.record))
    else:
        pairs = [pair.split(":") for pair in a.pairs]
        if any(len(pair) != 2 or not pair[0].isdigit() or pair[1] not in SMS for pair in pairs):
            p.error("Expected device:SM pairs")
        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            for result in pool.map(one_pair, pairs):
                print(result, flush=True)


if __name__ == "__main__":
    main()
