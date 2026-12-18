"""Prepare a reproducible, separate upstream FA3 build for comparisons.

Linux with CUDA 12.9, matching development headers, a recent PyTorch, g++
and Ninja. No downloads or changes to the active environment. Inputs are
two pinned GitHub archives. Build artifacts stay outside the checkout.
"""

import argparse
import hashlib
import itertools
import os
import shlex
import shutil
import subprocess
import sysconfig
import tarfile
from pathlib import Path

if __package__:
    from .fa3_replay import CUTLASS, INTERFACE, UPSTREAM
else:
    from fa3_replay import CUTLASS, INTERFACE, UPSTREAM

ARCHIVES = {
    "flash": "6bc9147ea1d5547d9aeaaff9db5c773cfba657b52dd0da5cc0b678d9377d68fe",
    "cutlass": "12baa9c2bf22eaca065b5e55387c21bb4ac742992a6ecd2dd1d3b016dfd25a0a",
}
DISABLED = ("FP8", "CLUSTER", "HDIM192", "HDIM256", "HDIMDIFF64", "HDIMDIFF192", "PACKGQA")
ENABLED = (
    "BACKWARD",
    "SPLIT",
    "PAGEDKV",
    "APPENDKV",
    "LOCAL",
    "SOFTCAP",
    "FP16",
    "VARLEN",
    "HDIM64",
    "HDIM96",
    "HDIM128",
    "SM8x",
)


def extract(path, key, root, prefix):
    with path.open("rb") as raw:
        if hashlib.sha256(raw.read()).hexdigest() != ARCHIVES[key]:
            raise ValueError(
                f"Unexpected {key} archive. Check revision and content before building."
            )
        raw.seek(0)
        with tarfile.open(fileobj=raw, mode="r:gz") as archive:
            for member in archive:
                if not member.isfile() or not member.name.startswith(prefix):
                    continue
                tail = Path(member.name.removeprefix(prefix))
                if tail.is_absolute() or ".." in tail.parts:
                    raise ValueError("Bad archive path")
                dst = root / tail
                dst.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(member) as source, dst.open("xb") as out:
                    shutil.copyfileobj(source, out)


def sources():
    # Preserve the object order of the reference link, including the first
    # SM80 instantiation built alongside the host API.
    kernels = instantiations()
    yield "flash_api_stable.cpp", "host"
    yield next(kernels)
    yield "flash_prepare_scheduler.cu", "both"
    yield "flash_fwd_combine.cu", "both"
    yield from kernels


def instantiations():
    for width, dtype in itertools.product((64, 128, 96), ("fp16", "bf16")):
        for paged, split in itertools.product(("", "_paged"), ("", "_split")):
            name = f"instantiations/flash_fwd_hdim{width}_{dtype}{paged}{split}"
            yield name + "_softcapall_sm80.cu", "sm80"
            for cap in ("", "_softcap"):
                yield name + cap + "_sm90.cu", "sm90"
        for cap in ("", "_softcap"):
            yield f"instantiations/flash_bwd_hdim{width}_{dtype}{cap}_sm80.cu", "sm80"
        yield f"instantiations/flash_bwd_hdim{width}_{dtype}_softcapall_sm90.cu", "sm90"


def package(src, out):
    pkg = out / "flash_attn_3"
    pkg.mkdir(parents=True)
    interface = src / "flash_attn_interface.py"
    if hashlib.sha256(interface.read_bytes()).hexdigest() != INTERFACE:
        raise ValueError("Unexpected Python interface")
    shutil.copyfile(interface, out / interface.name)
    for file in (src / "flash_attn_3").glob("*.py"):
        shutil.copyfile(file, pkg / file.name)
    flags = {}
    for key in (*ENABLED, *DISABLED):
        prefix = "FLASH_ATTENTION" if "DIFF" in key else "FLASHATTENTION"
        flags[f"{prefix}_DISABLE_{key}"] = key in DISABLED
    flags["FLASHATTENTION_ENABLE_VCOLMAJOR"] = False
    (out / "flash_attn_config.py").write_text("CONFIG = " + repr({"build_flags": flags}) + "\n")


def commands(root, cuda, python):
    import torch

    tree = Path(torch.__file__).parent
    includes = (
        root / "fa",
        root / "cut" / "include",
        tree / "include",
        tree / "include/torch/csrc/api/include",
        cuda / "include",
        python,
        python.parent,
    )
    common = [
        "-O3",
        "-std=c++17",
        "-DNDEBUG",
        f"-D_GLIBCXX_USE_CXX11_ABI={int(torch._C._GLIBCXX_USE_CXX11_ABI)}",
        "-DTORCH_EXTENSION_NAME=_C",
        "-DTORCH_API_INCLUDE_EXTENSION_H",
        *(f"-DFLASHATTENTION_DISABLE_{key}" for key in DISABLED),
        *(f"-I{path}" for path in includes),
    ]
    host = [
        "g++",
        *common,
        "-fPIC",
        "-DPy_LIMITED_API=0x03090000",
        "-DTORCH_TARGET_VERSION=0x0209000000000000",
    ]
    device = [
        str(cuda / "bin/nvcc"),
        *common,
        "-Xcompiler=-fPIC",
        "--expt-relaxed-constexpr",
        "--ftemplate-backtrace-limit=0",
        "--use_fast_math",
        "-lineinfo",
        "-DCUTE_SM90_EXTENDED_MMA_SHAPES_ENABLED",
        "-DCUTLASS_ENABLE_GDC_FOR_SM90",
        "-DCUTLASS_DEBUG_TRACE_LEVEL=0",
        "-D__CUDA_NO_HALF_OPERATORS__",
        "-D__CUDA_NO_HALF_CONVERSIONS__",
        "-D__CUDA_NO_BFLOAT16_CONVERSIONS__",
        "-D__CUDA_NO_HALF2_OPERATORS__",
    ]
    sm80 = ["-gencode", "arch=compute_80,code=sm_80"]
    sm90 = ["-gencode", "arch=compute_90a,code=sm_90a"]
    link = ["g++", "-shared", f"-L{cuda}/lib64", f"-L{tree}/lib"]
    libs = ["-lc10", "-ltorch", "-ltorch_cpu", "-ltorch_cuda", "-lc10_cuda", "-lcudart"]

    def join(cmd):
        return shlex.join(cmd).replace("$", "$$")

    lines = ["rule link", f"  command = {join(link)} $in {join(libs)} -o $out"]
    for label, cmd in (
        ("host", host),
        ("sm80", device + sm80),
        ("sm90", device + sm90),
        ("both", device + sm80 + sm90),
    ):
        lines.extend(
            [
                f"rule {label}",
                f"  command = {join(cmd)} -c $in -o $out",
                f"  description = {label} $out",
            ]
        )
    objects = []
    for path, rule in sources():
        if not (root / "fa" / path).is_file():
            raise FileNotFoundError(path)
        name = Path(path).stem + ".o"
        objects.append(name)
        lines.append(f"build {name}: {rule} fa/{path}")
    lines.append("build lib/flash_attn_3/_C.abi3.so: link " + " ".join(objects))
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("flash", type=Path)
    p.add_argument("cutlass", type=Path)
    p.add_argument("output", type=Path, help="New directory, outside the source checkout")
    p.add_argument(
        "--cuda", type=Path, default=Path(os.environ.get("CUDA_HOME", "/usr/local/cuda"))
    )
    p.add_argument("--python-include", type=Path, default=Path(sysconfig.get_path("include")))
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--jobs", type=int, default=2)
    args = p.parse_args()
    root = args.output.resolve()
    if root.is_relative_to(Path(__file__).resolve().parents[1]) or args.jobs < 1:
        p.error("Choose a new external directory and positive job count")
    if not (args.python_include / "Python.h").is_file() or not (args.cuda / "bin/nvcc").is_file():
        p.error("Set --python-include and --cuda to the installed headers and toolkit")
    root.mkdir(parents=True, exist_ok=False)
    extract(args.flash, "flash", root / "fa", f"flash-attention-{UPSTREAM}/hopper/")
    extract(args.cutlass, "cutlass", root / "cut/include", f"cutlass-{CUTLASS}/include/")
    package(root / "fa", root / "lib")
    (root / "build.ninja").write_text(
        commands(root, args.cuda.absolute(), args.python_include.absolute())
    )
    print(f"Prepared {len(list(sources()))} translation units under {root}", flush=True)
    if not args.prepare_only:
        subprocess.run(["ninja", "-j", str(args.jobs)], cwd=root, check=True)


if __name__ == "__main__":
    main()
