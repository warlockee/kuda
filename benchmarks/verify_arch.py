"""Inspect native KUDA cubins without a CUDA device or importing torch.

Build first with python -m kuda.build. Point KUDA_CACHE at the same cache.
This checks the compiler output, never numerical results on the target GPU.
"""

import argparse
import hashlib
import json
import re
import struct
import subprocess
from pathlib import Path

from kuda._arch import NATIVE_BF16, parse_archs
from kuda._paths import SRC, fingerprint, target

DIMS = (32, 64, 80, 96, 128)
FA3_TILES = {
    *(f"fa3_prefetch_{t}_{d}" for t in ("f16", "e4m3") for d in DIMS),
    *(
        f"fa3_{path}_{t}_{d}"
        for path in ("plain", "double", "fast")
        for t in ("f16", "e4m3")
        for d in (64, 128)
    ),
    "fa3_qv_256",
    "fa3_qv_512",
}
REQUIRED = {
    "attention": {"cache_write", "attn_delta"},
    "bf16": {"bf_linear", "bf_linear_fp32"},
    "fa3": {
        *(
            f"fa3_cache_{t}_{d}_{r}"
            for t in ("f16", "b16", "e4m3")
            for d in (64, 128)
            for r in (1, 2, 4)
        ),
        *FA3_TILES,
        *(f"fa3_rows_{t}{w}" for t in ("f16", "b16", "e4m3") for w in ("", "_wide")),
        *(f"fa3_grad_{op}_{t}" for op in ("query", "kv") for t in ("f16", "b16")),
        *(f"fa3_combine_{t}" for t in ("f16", "b16", "f32")),
    },
    "fusion": {"norm_registers", "qkv_44_44", "qkv_5_5", "qkv_5_8"},
    "gguf": {"gguf_42", "gguf_62", "gguf_5", "gguf_52"},
    "hybrid": {"hybrid_conv", "hybrid_delta", "hybrid_norm", "hybrid_rope", "hybrid_attend"},
    "hybrid_split": {"hybrid_parts", "hybrid_combine"},
    "hybrid_mm": {"hybrid_mm_42_32", "hybrid_mm_42_64", "hybrid_mm_52_64", "hybrid_mm_62_64"},
    "router_mm": {f"route_gate_{m}" for m in (32, 48, 64)}
    | {f"route_{fmt}_{m}" for fmt in (42, 52, 62) for m in (48, 64)},
    "prefill": {
        "mm_44_64_64",
        "mm_5_32_64",
        "mm_5_64_64",
        "mm_5_64_128",
        "mm_5_128_128",
        "mm_52_32_64",
        "mm_52_64_64",
        "mm_52_64_128",
        "mm_52_128_128",
    },
    "quant": {
        "affine_repack",
        "mv_add_44",
        "pack_5",
        "gather_5",
        "unpack_5",
        "gather_52",
        "unpack_52",
        *(f"mv_52_{i}" for i in range(1, 5)),
        "mv_add_5",
        *(f"mv_5_{i}" for i in range(1, 5)),
        *(f"q5q8_5_{i}" for i in range(1, 5)),
    },
    "speech": {"duration_inverse", "wave_gate"},
}


def inspect_image(module, sm):
    cubin = target(module, sm)
    data = cubin.read_bytes()
    meta = json.loads(cubin.with_suffix(".json").read_text())
    if (
        data[:6] != b"\x7fELF\x02\x01"
        or len(data) < 64
        or struct.unpack_from("<H", data, 18)[0] != 190  # EM_CUDA
        or data[48] != sm  # low byte of ELF e_flags
        or meta["arch"] != sm
        or meta["sha256"] != hashlib.sha256(data).hexdigest()
    ):
        raise ValueError(f"Inconsistent ELF header, target or SHA-256 in {cubin}")
    symbols = subprocess.check_output(["cuobjdump", "--dump-elf-symbols", cubin], text=True)
    entries = {line.split()[-1] for line in symbols.splitlines() if "STO_ENTRY" in line}
    missing = REQUIRED[module] - entries
    if missing:
        raise ValueError(f"Missing {sorted(missing)} in {cubin}")
    return meta, entries


def attention_check(sm, entries):
    cubin = target("attention", sm)
    if sm not in NATIVE_BF16 and any("bf16" in name for name in entries):
        raise ValueError(f"Unexpected native BF16 attention on sm_{sm}")
    expected = set()
    forward = {}
    for tag in ["f16", "bf16"] if sm in NATIVE_BF16 else ["f16"]:
        prefix = "attn_bf16" if tag == "bf16" else "attn"
        expected.update((prefix + "_delta", "paged_merge_" + tag))
        for width in DIMS:
            expected.add(f"paged_split_{tag}_{width}")
            expected.update(
                (f"{prefix}_dq_{width}", f"{prefix}_dkv_{width}", f"paged_decode_{tag}_{width}")
            )
            expected.update(
                (
                    f"{prefix}_local_dq_{width}",
                    f"{prefix}_local_dkv_{width}",
                    f"paged_local_decode_{tag}_{width}",
                    f"paged_local_split_{tag}_{width}",
                )
            )
            for local in ("", "local_"):
                forward[f"{prefix}_{local}{width}"] = tag
                forward[f"paged_{local}prefill_{tag}_{width}"] = tag
    if sm not in NATIVE_BF16:
        expected.update(("attn_wide_delta", "paged_merge_wide"))
        for width in DIMS:
            for part in ("", "dq_", "dkv_"):
                expected.add(f"attn_wide_local_{part}{width}")
            expected.update((f"paged_local_decode_wide_{width}", f"paged_local_split_wide_{width}"))
    missing = (expected | forward.keys()) - entries
    if missing:
        raise ValueError(f"Missing {sorted(missing)} in {cubin}")
    return tensor_check(cubin, forward)


def tensor_check(cubin, forward):
    sass = subprocess.check_output(
        ["cuobjdump", "--dump-sass", "--function", ",".join(forward), cubin], text=True
    )
    sections = re.split(r"Function\s*:\s*(\w+)", sass)[1:]
    kernels = dict(zip(sections[::2], sections[1::2]))
    opcodes = {}
    for name, tag in forward.items():
        ops = set(re.findall(r"\bHMMA\.[\w.]+", kernels.get(name, "")))
        if not ops or any(".F32" not in op or ("BF16" in op) != (tag == "bf16") for op in ops):
            raise ValueError(f"Unexpected tensor instructions {ops} in {cubin.name} {name}")
        opcodes.setdefault(tag, set()).update(ops)
    return {
        "checked_forward_kernels": len(forward),
        "opcodes": {key: sorted(value) for key, value in opcodes.items()},
    }


def inspect_archs(sms):
    modules = sorted(f.stem for f in SRC.glob("*.cu"))
    if set(modules) != REQUIRED.keys():
        raise ValueError("Module list changed, update the acceptance checks")
    compilers = set()
    targets = {}
    for sm in sms:
        record = targets[f"sm_{sm}"] = {"modules": {}}
        for name in modules:
            meta, entries = inspect_image(name, sm)
            compilers.add((meta["compiler"], meta["version"]))
            record["modules"][name] = {"entries": len(entries), "sha256": meta["sha256"]}
            if name == "attention":
                record.update(attention_check(sm, entries))
            if name == "fa3":
                record["fa3"] = tensor_check(
                    target(name, sm), dict.fromkeys(sorted(FA3_TILES), "f16")
                )
    if len(compilers) != 1:
        raise ValueError("Rebuild all targets with one compiler version per cache")
    compiler, version = compilers.pop()
    return {
        "evidence": "offline cubin inspection",
        "compiler": compiler,
        "version": version,
        "sources": {name: fingerprint(name) for name in modules},
        "targets": targets,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arch", default="all")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    report = inspect_archs(parse_archs(args.arch))
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    for sm, row in report["targets"].items():
        print(
            sm,
            len(row["modules"]),
            "cubins,",
            row["checked_forward_kernels"],
            "WMMA kernels",
            row["fa3"]["checked_forward_kernels"],
            "FA3 WMMA kernels",
            row["opcodes"],
        )
