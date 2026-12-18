"""Check stored compiler and PyTorch evidence on a CPU with the standard library.

The checks here detect drift in the recorded evidence and KUDA CUDA sources.
Use verify_arch.py or pytorch-volta/wheel_evidence.py to inspect real binaries.
"""

import argparse
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "results/targets"
SRC = ROOT.parent / "src/kuda/csrc"
ARCHS = (70, 75, 80, 86, 87, 89)
COUNTS = {"bf16": 11, "fusion": 19, "gguf": 6, "prefill": 33, "quant": 71, "speech": 2}
PIN = "27e20e8715c941909a0fabc8d9efb408936a04b1"


def require(condition, label):
    if not condition:
        raise ValueError(label)


def sha(value):
    require(re.fullmatch("[a-f0-9]{64}", value), "Invalid SHA-256")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def fingerprints():
    headers = sorted(SRC.glob("*.cuh"))
    result = {}
    for module in SRC.glob("*.cu"):
        digest = hashlib.sha256()
        for path in [module, *headers]:
            digest.update(path.name.encode())
            digest.update(path.read_bytes())
        result[module.stem] = digest.hexdigest()[:16]
    return result


def verify_images(directory):
    sources = fingerprints()
    require(sources.keys() == COUNTS.keys() | {"attention"}, "CUDA source set changed")
    for compiler in ("kvcc", "nvcc"):
        raw = read(directory / f"{compiler}.json")
        require(raw["compiler"] == compiler and raw["version"], "Wrong compiler")
        require(raw["sources"] == sources, f"Rebuild {compiler} images for these sources")
        require(raw["evidence"] == "offline cubin inspection", "Incorrect evidence type")
        require(set(raw["targets"]) == {f"sm_{sm}" for sm in ARCHS}, "Missing target")
        for sm in ARCHS:
            record = raw["targets"][f"sm_{sm}"]
            counts = {"attention": 81 if sm >= 80 else 49, **COUNTS}
            modules = record["modules"]
            require({k: v["entries"] for k, v in modules.items()} == counts, f"Entry counts {sm}")
            for cell in modules.values():
                sha(cell["sha256"])
            require(record["checked_forward_kernels"] == (20 if sm >= 80 else 10), f"WMMA {sm}")
            if sm >= 80:
                expected = {"f16": ["HMMA.16816.F32"], "bf16": ["HMMA.16816.F32.BF16"]}
            elif sm == 75:
                expected = {"f16": ["HMMA.1688.F32"]}
            else:
                expected = {"f16": [f"HMMA.884.F32.F32.STEP{i}" for i in range(4)]}
            require(record["opcodes"] == expected, f"Tensor instructions {sm}")
    print("Both compilers match the current CUDA sources, 7 modules on each of 6 targets")


def verify_torch(path):
    data = read(path)
    require(
        data["pytorch_git"] == PIN and data["sm"] == list(ARCHS), "PyTorch version or targets"
    )
    objects = data["kernels"]
    require(len(objects) == len({o["source"] for o in objects}) == 15, "ATen inputs")
    for row in objects:
        require(
            re.fullmatch(r"aten/src/ATen/native/cuda/Activation\w+Kernel\.cu", row["source"]),
            "ATen source",
        )
        require(row["bytes"] > 0 and row["entries_per_sm"] > 0, "Empty ATen image")
        for key in ("source_sha256", "fatbin_sha256", "object_sha256"):
            sha(row[key])
    headers = data["threshold_headers"]
    require(len(headers) == 2, "Unexpected compatibility header count")
    for overlay in headers:
        require(overlay["applies_to"] == "ActivationThresholdKernel.cu", "Unexpected header scope")
        sha(overlay["original_sha256"])
        sha(overlay["overlay_sha256"])
    for name in ("reference", "hybrid"):
        wheel = data[name]
        base = "torch-2.16.0+ku129.multi" + (".kv135" if name == "hybrid" else "")
        require(wheel["wheel"] == base + "-cp312-cp312-linux_x86_64.whl", name)
        sha(wheel["sha256"])
        sha(wheel["libtorch_cuda_sha256"])
        counts = wheel["libtorch_cuda_cubins"]
        require(set(counts) == {f"sm_{sm}" for sm in ARCHS}, name)
        require(len(set(counts.values())) == 1 and min(counts.values()) >= len(objects), name)
        require(wheel["matched_kvcc_fatbins"] == (15 if name == "hybrid" else 0), name)
    run = data["activation_suite"]
    require(
        run["devices"] and all(d["sm"] in ARCHS for d in run["devices"]), "Runtime devices"
    )
    require(
        run["variants"] == 16 and run["forward_gradient_pairs"] == len(run["devices"]) * 192,
        "Activation coverage",
    )
    require(
        0 <= run["bit_identical"] <= run["compared_tensors"]
        and run["compared_tensors"] >= run["forward_gradient_pairs"] * 2,
        "Activation agreement",
    )
    print("PyTorch wheel evidence, 15 hybrid activation objects. Runtime devices", run["devices"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=DATA)
    parser.add_argument("--images-only", action="store_true")
    args = parser.parse_args()
    verify_images(args.directory)
    if not args.images_only:
        verify_torch(args.directory / "torch.json")
