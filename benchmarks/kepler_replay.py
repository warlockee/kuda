"""Execute unchanged Kepler PTX on a different GPU. This is not a Kepler hardware test."""

from __future__ import annotations

import argparse
import ctypes as C
import json
import os
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from kuda.kepler import build
from kuda.kepler.device import Device

if __package__:
    from ._records import write_record
    from .verify_kepler import DEFAULT, require, verify
else:
    from _records import write_record
    from verify_kepler import DEFAULT, require, verify

REPLAY_TARGETS = (70, 75)
LABEL = "Kepler PTX reassembled for a different GPU"
TEST = ROOT / "tests/test_kepler.py"


class ReplayDevice(Device):
    """Only the benchmark may load a non-Kepler image. The decoder is unchanged."""

    def _image(self, ordinal, folder):
        image = (folder / "replay.cubin").read_bytes()
        meta = json.loads((folder / "replay.json").read_text())
        require(
            self.sm in REPLAY_TARGETS and self.sm == meta["executed_sm"],
            f"Device {ordinal} is sm_{self.sm}. Select the requested replay GPU",
        )
        require(
            len(image) >= 64
            and image[:6] == b"\x7fELF\x02\x01"
            and image[18:20] == b"\xbe\x00"
            and image[48] == self.sm,
            "Replay ELF",
        )
        require(
            meta["source_sha256"] == sha256(build.source_bytes()).hexdigest()
            and meta["executed_sha256"] == sha256(image).hexdigest(),
            "Stale replay image",
        )
        return image

    def identify(self):
        dev = C.c_int()
        self._call("cuCtxGetDevice", C.byref(dev))
        buf = C.create_string_buffer(256)
        self._call("cuDeviceGetName", buf, len(buf), dev)
        driver = C.c_int()
        self._call("cuDriverGetVersion", C.byref(driver))
        return {"gpu": buf.value.decode(), "cuda_driver_api": driver.value}


def prepare(toolkit, compute, sm, folder):
    require(sm in REPLAY_TARGETS and compute in (30, 35, 37), "Unsupported replay target")
    evidence = json.loads(DEFAULT.read_text())
    verify(evidence)
    (native,) = build.build(toolkit, targets=[compute], folder=folder, keep_ptx=True)
    same = [
        r
        for r in evidence["images"]
        if r["compute"] == compute and r["toolkit"] == native["toolkit"]
    ]
    require(
        any(r["sm"] == compute and r["sha256"] == native["sha256"] for r in same),
        "Rebuild offline records with this compiler before replay",
    )
    ptx = folder / f"sm_{compute}.ptx"
    build.check_ptx(ptx.read_bytes(), compute)
    digest = sha256(ptx.read_bytes()).hexdigest()
    require(all(r["ptx_sha256"] == digest for r in same), "PTX differs from recorded input")
    binary = folder / "replay.cubin"
    subprocess.run(
        [toolkit.resolve() / "bin/ptxas", f"-arch=sm_{sm}", "-O2", ptx, "-o", binary], check=True
    )
    meta = {
        "evidence": LABEL,
        "compute": compute,
        "toolkit": native["toolkit"],
        "ptx_sha256": digest,
        "source_sha256": native["source_sha256"],
        "native_targets_sharing_ptx": sorted(r["sm"] for r in same),
        "executed_sha256": sha256(binary.read_bytes()).hexdigest(),
        "executed_sm": sm,
    }
    write_record(folder / "replay.json", meta)
    with ReplayDevice(0, folder) as device:
        meta.update(device.identify())
    return meta


def run_tests(folder):
    env = os.environ.copy()
    env.pop("KUDA_TEST_KEPLER", None)
    env.update(
        KUDA_TEST_PTX_REPLAY=str(folder),
        PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
        PYTHONPATH=os.pathsep.join([str(ROOT / "src"), env.get("PYTHONPATH", "")]),
    )
    report = folder / "report.xml"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            "--tb=short",
            "--junitxml",
            str(report),
            str(TEST),
            "-k",
            "replay",
        ],
        cwd=ROOT,
        env=env,
        check=True,
    )
    cases = ET.parse(report).findall(".//testcase")
    require(
        cases and all("[replay" in c.get("name") and not list(c) for c in cases),
        "Skipped cases or non-replay tests in GPU suite",
    )
    return sorted(c.get("name") for c in cases)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--toolkit", type=Path, required=True)
    p.add_argument("--compute", type=int, choices=(30, 35, 37), required=True)
    p.add_argument("--sm", type=int, choices=REPLAY_TARGETS, required=True)
    p.add_argument("--record", type=Path, required=True)
    args = p.parse_args()
    if args.record.exists():
        p.error("Choose a new output path")
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        meta = prepare(args.toolkit, args.compute, args.sm, folder)
        print(meta["gpu"], meta["toolkit"], meta["compute"], meta["executed_sm"], flush=True)
        meta["cases"] = run_tests(folder)
        meta["test_sha256"] = sha256(TEST.read_bytes()).hexdigest()
        write_record(args.record, meta)


if __name__ == "__main__":
    main()
