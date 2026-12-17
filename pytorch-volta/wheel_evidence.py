"""Check the two built wheels against the installed-image audits and CUDA targets.

Run after both run-checks.sh invocations. The resulting report contains hashes,
device-code counts and a separate list of GPUs that ran the activation suite.
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import zipfile
from collections import Counter
from pathlib import Path


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def library_record(directory, wheels, data, variant, cuobjdump):
    (wheel,) = wheels.glob(f"torch-{data['torch']}-*.whl")
    checksum = sha256(wheel)
    require(
        f"{checksum}  {wheel.name}" in (wheels / "SHA256SUMS").read_text().splitlines(),
        f"Missing or inconsistent SHA-256 for {wheel.name}",
    )
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        path = Path(tmp) / "libtorch_cuda.so"
        with (
            zipfile.ZipFile(wheel) as archive,
            archive.open("torch/lib/libtorch_cuda.so") as src,
            path.open("xb") as dest,
        ):
            shutil.copyfileobj(src, dest, length=8 << 20)
        libhash = sha256(path)
        require(libhash == data["libtorch_cuda_sha256"], f"Wrong installed image for {wheel.name}")
        images = subprocess.check_output([cuobjdump, "--list-elf", path], text=True)
        counts = Counter(map(int, re.findall(r"\.sm_(\d+)\.cubin", images)))
        require(
            sorted(counts) == data["sm"] and len(set(counts.values())) == 1,
            f"Target mismatch {counts}",
        )
        found = 0
        with path.open("rb") as lib:
            for row in data["kernels"]:
                offset = row["offset"]
                if variant == "reference":
                    require(offset == -1, "Unexpected kvcc object in reference")
                    continue
                require(offset >= 0 and row["bytes"] > 0, "Missing kvcc object")
                lib.seek(offset)
                binary = lib.read(row["bytes"])
                require(hashlib.sha256(binary).hexdigest() == row["fatbin_sha256"], row["source"])
                found += 1
    return {
        "wheel": wheel.name,
        "sha256": checksum,
        "libtorch_cuda_sha256": libhash,
        "libtorch_cuda_cubins": {f"sm_{sm}": counts[sm] for sm in sorted(counts)},
        "matched_kvcc_fatbins": found,
    }


def activation_record(directory, targets):
    run = (directory / "activations-hybrid.log").read_text()
    devices = [
        {"name": name, "sm": int(major) * 10 + int(minor)}
        for name, major, minor in re.findall(r"^(.+?) sm \((\d+), (\d+)\)$", run, re.MULTILINE)
    ]
    require(devices and all(d["sm"] in targets for d in devices), "Missing or unexpected GPU")
    pairs = re.search(r"PASS (\d+) forward \+ gradient pairs, (\d+) activation variants", run)
    identity = re.search(r"Bit-identical tensors vs NVCC: (\d+) / (\d+)", run)
    require(pairs and identity and "local NVCC baseline" in run, "Missing numerical checks")
    return {
        "devices": devices,
        "forward_gradient_pairs": int(pairs[1]),
        "variants": int(pairs[2]),
        "bit_identical": int(identity[1]),
        "compared_tensors": int(identity[2]),
    }


def report(directory, wheels, cuobjdump):
    data = {}
    for variant in ("reference", "hybrid"):
        row = json.loads((directory / f"attestation-{variant}.json").read_text())
        require(len(row["kernels"]) == 15, "Expected fifteen activation objects")
        common = {
            "pytorch_git": row["pytorch_git"],
            "sm": row["sm"],
            "kernels": [
                {k: v for k, v in unit.items() if k != "offset"} for unit in row["kernels"]
            ],
            "threshold_headers": row["threshold_headers"],
        }
        if not data:
            data = dict(common)
        else:
            require(
                all(data[k] == v for k, v in common.items()), "Attestations use different inputs"
            )
        data[variant] = library_record(directory, wheels, row, variant, cuobjdump)
    data["activation_suite"] = activation_record(directory, data["sm"])
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--directory", type=Path, default=Path(__file__).resolve().parent)
    p.add_argument("--wheels", type=Path)
    p.add_argument("--cuobjdump", default="cuobjdump")
    a = p.parse_args()
    if a.output.exists():
        p.error("Choose a new output file")
    wheels = a.wheels or Path(os.environ["P"]) / "wheels"
    data = report(a.directory, wheels, a.cuobjdump)
    with a.output.open("x") as out:
        json.dump(data, out, indent=2)
        out.write("\n")
    print("Verified both wheels", data["hybrid"]["libtorch_cuda_cubins"])
    print("GPU execution", data["activation_suite"])


if __name__ == "__main__":
    main()
