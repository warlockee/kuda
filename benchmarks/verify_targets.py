"""Check stored compiler and PyTorch evidence on a CPU with the standard library.

The checks here detect drift in the recorded evidence and KUDA CUDA sources.
Use verify_arch.py or pytorch-volta/wheel_evidence.py to inspect real binaries.
"""

import argparse
import hashlib
import json
import re
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "results/targets"
CURRENT = DATA / "qwen35"
# Complete canonical manifests from 6db76f9. An older vLLM or Qwen3-8B
# capture only certifies that release. Never relabel it with new cubin hashes.
ARCHIVED = {
    "kvcc": "70d14fae2528bc557ded2b12220c01dcc1e00a3b1b65098150fb195eff291133",
    "nvcc": "d18e229cdbaea71eb890002a7c0f0d2a15aabc4277e19b992945350d8716e756",
}
SRC = ROOT.parent / "src/kuda/csrc"
ARCHS = (70, 75, 80, 86, 87, 89)
COUNTS = {
    "bf16": 11,
    "fa3": 55,
    "fusion": 21,
    "gguf": 8,
    "hybrid": 5,
    "hybrid_split": 2,
    "hybrid_mm": 4,
    "router_mm": 9,
    "prefill": 41,
    "quant": 89,
    "speech": 2,
}
PIN = "27e20e8715c941909a0fabc8d9efb408936a04b1"


def require(condition, label):
    if not condition:
        raise ValueError(label)


def sha(value):
    require(re.fullmatch("[a-f0-9]{64}", value), "Invalid SHA-256")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def archived(images):
    data = json.dumps(images, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(data).hexdigest() == ARCHIVED.get(images.get("compiler"))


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
            counts = {"attention": 141 if sm >= 80 else 106, **COUNTS}
            modules = record["modules"]
            require({k: v["entries"] for k, v in modules.items()} == counts, f"Entry counts {sm}")
            for cell in modules.values():
                sha(cell["sha256"])
            require(record["checked_forward_kernels"] == (40 if sm >= 80 else 20), f"WMMA {sm}")
            if sm >= 80:
                expected = {"f16": ["HMMA.16816.F32"], "bf16": ["HMMA.16816.F32.BF16"]}
            elif sm == 75:
                expected = {"f16": ["HMMA.1688.F32"]}
            else:
                expected = {"f16": [f"HMMA.884.F32.F32.STEP{i}" for i in range(4)]}
            require(record["opcodes"] == expected, f"Tensor instructions {sm}")
            require(
                record["fa3"]
                == {"checked_forward_kernels": 24, "opcodes": {"f16": expected["f16"]}},
                f"FA3 tensor instructions {sm}",
            )
    print(
        f"Both compilers match the current CUDA sources, {len(sources)} modules on each of {len(ARCHS)} targets"
    )


def verify_flash_run(row, ref, directory):
    """Check replay coverage, the reference identity and the selected CUDA image."""
    if __package__:
        from . import flash_replay as fr
    else:
        import flash_replay as fr

    for key in ("inputs_sha256", "outputs_sha256"):
        sha(row[key])
    if ref is None:
        require(row["backward"] == fr.FLASH, "Missing PyTorch Flash backend")
    else:
        require(
            row["inputs_sha256"] == ref["inputs_sha256"]
            and row["reference_sha256"] == ref["outputs_sha256"],
            "Changed Flash replay inputs or reference",
        )
        sm, compiler = row["sm"], row["compiler"]
        require(sm in ARCHS and compiler in ("kvcc", "nvcc"), "Replay target")
        target = read(directory / (compiler + ".json"))["targets"][f"sm_{sm}"]
        digest = target["modules"]["attention"]["sha256"]
        require(row["attention_sha256"] == digest, "Unexpected attention cubin")
        require(row["symbols"] == fr.symbols(sm), "Unexpected attention symbols")
    for group in ("vs_fp64",) if ref is None else ("vs_fp64", "vs_flash"):
        metrics = row[group]
        require(metrics.keys() == fr.TOL.keys(), "Missing precision")
        for stats in metrics.values():
            require(set(stats) == set(fr.NAMES), "Incomplete gradient coverage")
            for result in stats.values():
                require(
                    result["count"] == fr.CASES
                    and 0 <= result["max_fraction"] <= 1
                    and 0 <= result["max_abs"] < float("inf"),
                    "Invalid Flash comparison",
                )


def verify_flash(directory, *, current=False):
    """Check the recorded three-device matrix without importing torch."""
    folder = directory / "flash-replay"
    ref = read(folder / "reference.json")
    names = {70: "NVIDIA TITAN V", 75: "NVIDIA GeForce RTX 2080", 89: "NVIDIA GeForce RTX 4090"}
    official = ("2.16.0+cu132", "13.2")
    hybrid = ("2.16.0+ku129.multi.kv135", "12.9")
    verify_flash_run(ref, None, directory)
    require(
        ref["sm"] == 89 and ref["device"] == names[89] and (ref["torch"], ref["cuda"]) == official,
        "Flash reference environment",
    )
    checked = {"reference.json"}
    # The 4090 used both PyTorch builds in the historical comparison. The
    # new release sweep uses the official wheel as the independent reference.
    variants = [("official", 89), ("hybrid", 70), ("hybrid", 75)]
    if not current:
        variants.append(("hybrid", 89))
    for mode, sm in variants:
        for compiler in ("kvcc", "nvcc"):
            file = f"{compiler}-{sm}-{mode}.json"
            row = read(folder / file)
            require(
                row["compiler"] == compiler
                and row["sm"] == sm
                and row["device"] == names[sm]
                and (row["torch"], row["cuda"]) == (official if mode == "official" else hybrid),
                f"Replay environment mismatch for {file}",
            )
            verify_flash_run(row, ref, directory)
            checked.add(file)
    require({p.name for p in folder.glob("*.json")} == checked, "Unexpected replay records")
    print("Native Flash SDPA replay verified on TITAN V, RTX 2080 and RTX 4090")


def verify_device_pair(row, wheels):
    """Validate a paired runtime check against both previously audited wheel images."""
    dev = row["device"]
    require(
        dev["name"]
        and dev["sm"] in wheels["sm"]
        and dev["cuda"] == "12.9"
        and dev["pytorch_git"] == wheels["pytorch_git"] == PIN,
        "Runtime identity",
    )
    suite = ROOT.parent / "pytorch-volta" / "activations.py"
    require(dev["suite_sha256"] == hashlib.sha256(suite.read_bytes()).hexdigest(), "Suite mismatch")
    sha(row["snapshot_sha256"])
    for name in ("reference", "hybrid"):
        expected = {k: wheels[name][k] for k in ("wheel", "sha256", "libtorch_cuda_sha256")}
        require(row[name] == expected, f"Unmatched {name} wheel")
        counts = row[name + "_checks"]
        # Four dtypes, three layouts and 16 variants. PReLU also returns a weight gradient.
        expected_tensors = (16 * 2 + 1) * 4 * 3 if name == "hybrid" else 0
        require(
            counts["forward_gradient_pairs"] == 192
            and counts["variants"] == 16
            and counts["compared_tensors"] == expected_tensors
            and type(counts["bit_identical"]) is int
            and 0 <= counts["bit_identical"] <= expected_tensors,
            "Invalid per-device activation counts",
        )
        require(
            type(counts["outside_unadjusted_fp64"]) is int
            and 0 <= counts["outside_unadjusted_fp64"] <= 192
            and 0 <= counts["peak_unadjusted_abs_in_failed_cases"] < float("inf"),
            "Invalid unadjusted comparison",
        )
        different = 0
        for dtype, details in counts["different_tensors"].items():
            require(
                dtype in {"torch.float64", "torch.float32", "torch.float16", "torch.bfloat16"},
                "Unexpected precision",
            )
            for field, stats in details.items():
                require(
                    re.fullmatch(r"[a-z_]+\.(output|input_gradient|weight_gradient)", field)
                    and type(stats["count"]) is int
                    and 1 <= stats["count"] <= 3
                    and 0 <= stats["max_abs"] < float("inf"),
                    "Incorrect per-activation difference",
                )
                different += stats["count"]
        require(different + counts["bit_identical"] == expected_tensors, "Incomplete differences")


def stream_digest(stream):
    digest = hashlib.sha256()
    while block := stream.read(2 << 20):
        digest.update(block)
    return digest.hexdigest()


def verify_wheels(directory, build):
    """Check backed-up wheels without installing a package or importing PyTorch."""
    library = "torch/lib/libtorch_cuda.so"
    for name in ("reference", "hybrid"):
        record = build[name]
        filename = record["wheel"]
        require(Path(filename).name == filename and filename.endswith(".whl"), "Wheel filename")
        wheel = directory / filename
        require(wheel.is_file(), f"Missing {filename}")
        with wheel.open("rb") as stream:
            require(stream_digest(stream) == record["sha256"], f"Wheel mismatch for {name}")
            with zipfile.ZipFile(stream) as archive:
                require(archive.namelist().count(library) == 1, f"Expected one {library}")
                with archive.open(library) as image:
                    require(
                        stream_digest(image) == record["libtorch_cuda_sha256"],
                        f"Library mismatch for {name}",
                    )
        print("Verified", filename, "and", library)


def verify_torch(path):
    data = read(path)
    require(data["pytorch_git"] == PIN and data["sm"] == list(ARCHS), "PyTorch version or targets")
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
    require(run["devices"] and all(d["sm"] in ARCHS for d in run["devices"]), "Runtime devices")
    require(
        run["variants"] == 16 and run["forward_gradient_pairs"] == len(run["devices"]) * 192,
        "Activation coverage",
    )
    require(
        0 <= run["bit_identical"] <= run["compared_tensors"]
        and run["compared_tensors"] == 396 * len(run["devices"]),
        "Activation agreement",
    )
    print("PyTorch wheel evidence, 15 hybrid activation objects. Runtime devices", run["devices"])
    by_sm = {}
    for extra in sorted((path.parent / "torch-devices").glob("*.json")):
        row = read(extra)
        verify_device_pair(row, data)
        require(extra.stem == "sm_" + str(row["device"]["sm"]), "Wrong device filename")
        by_sm[row["device"]["sm"]] = row
        checks = row["hybrid_checks"]
        print(
            "Installed pair on",
            row["device"]["name"],
            "identical tensors",
            checks["bit_identical"],
            "of",
            checks["compared_tensors"],
        )
    if by_sm and all(device["sm"] in by_sm for device in run["devices"]):
        members = [by_sm[device["sm"]] for device in run["devices"]]
        require(
            [row["device"]["name"] for row in members] == [d["name"] for d in run["devices"]],
            "Inconsistent device names",
        )
        for field in ("forward_gradient_pairs", "bit_identical", "compared_tensors"):
            require(
                sum(row["hybrid_checks"][field] for row in members) == run[field],
                "Inconsistent joint activation totals",
            )
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=DATA)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--images-only", action="store_true")
    mode.add_argument("--wheels", type=Path, help="Check the exact archived pair on disk")
    args = parser.parse_args()
    is_release = (args.directory / "qwen35").is_dir()
    if is_release:
        for name in ARCHIVED:
            require(archived(read(args.directory / f"{name}.json")), "Altered 6db76f9 manifest")
    images = args.directory / "qwen35" if is_release else args.directory
    verify_images(images)
    if not args.images_only:
        build = verify_torch(args.directory / "torch.json")
        if (args.directory / "flash-replay").is_dir():
            verify_flash(args.directory)
        if is_release:
            verify_flash(images, current=True)
        if args.wheels:
            verify_wheels(args.wheels, build)
