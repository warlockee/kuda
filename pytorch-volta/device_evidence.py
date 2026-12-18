"""Run both activation suites on one GPU with the installed PyTorch wheels.

First install the reference wheel, run this command, then install the hybrid
wheel and repeat in the same directory. Only device.json is needed for review.
"""

import argparse
import hashlib
import json
import os
import tempfile
import zipfile
from pathlib import Path
from types import SimpleNamespace

from wheel_evidence import require, sha256


def identity(wheel):
    import torch

    require(torch.cuda.device_count() == 1, "Select one device with CUDA_VISIBLE_DEVICES")
    major, minor = torch.cuda.get_device_capability(0)
    sm = 10 * major + minor
    version = str(torch.__version__)
    require(version in {"2.16.0+ku129.multi", "2.16.0+ku129.multi.kv135"}, "Wrong torch build")
    require(wheel.name == f"torch-{version}-cp312-cp312-linux_x86_64.whl", "Wrong wheel")
    require(f"sm_{sm}" in torch.cuda.get_arch_list(), "No native image for this device")
    lib = Path(torch.__file__).resolve().parent / "lib/libtorch_cuda.so"
    loaded = {
        Path(line.split(maxsplit=5)[5]).resolve()
        for line in Path("/proc/self/maps").read_text().splitlines()
        if line.endswith("/libtorch_cuda.so")
    }
    require(loaded == {lib.resolve()}, "Unexpected loaded libtorch_cuda.so")
    digest = sha256(lib)
    with zipfile.ZipFile(wheel) as archive, archive.open("torch/lib/libtorch_cuda.so") as stream:
        require(hashlib.file_digest(stream, "sha256").hexdigest() == digest, "Library mismatch")
    system = {
        "name": torch.cuda.get_device_name(0),
        "sm": sm,
        "cuda": torch.version.cuda,
        "pytorch_git": torch.version.git_version,
        "suite_sha256": sha256(Path(__file__).with_name("activations.py")),
    }
    image = {"wheel": wheel.name, "sha256": sha256(wheel), "libtorch_cuda_sha256": digest}
    return system, image, version.endswith(".kv135")


def write_new(dest, row):
    with dest.open("x", encoding="utf-8") as out:
        json.dump(row, out, allow_nan=False, indent=2)
        out.write("\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("wheel", type=Path)
    p.add_argument("--directory", required=True, type=Path)
    args = p.parse_args()
    system, image, hybrid = identity(args.wheel)
    from activations import run

    path = args.directory
    path.mkdir(parents=True, exist_ok=True)
    baseline, snapshot, report = (
        path / s for s in ("reference.json", "reference.pt", "device.json")
    )
    require(not report.exists(), "Choose a fresh directory for a new pair")
    if not hybrid:
        require(not (snapshot.exists() or baseline.exists()), "Existing reference")
        with tempfile.TemporaryDirectory(dir=path) as td:
            temp = Path(td) / snapshot.name
            counts = run(SimpleNamespace(save=temp, compare=None))
            row = {
                "device": system,
                "reference": image,
                "snapshot_sha256": sha256(temp),
                "reference_checks": counts,
            }
            os.link(temp, snapshot)
            write_new(baseline, row)
        return
    row = json.loads(baseline.read_text(encoding="utf-8"))
    require(row["device"] == system, "Device, commit or suite changed")
    require(row["snapshot_sha256"] == sha256(snapshot), "Reference tensor mismatch")
    counts = run(SimpleNamespace(save=None, compare=snapshot))
    for field in ("forward_gradient_pairs", "variants"):
        require(counts[field] == row["reference_checks"][field], "Activation coverage changed")
    row.update(hybrid=image, hybrid_checks=counts)
    write_new(report, row)
    print("Verified installed pair on", system["name"], report)


if __name__ == "__main__":
    main()
