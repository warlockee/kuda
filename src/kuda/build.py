"""Offline build. No compilation or downloads ever happen during an operator call."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess as sp
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ._paths import CACHE, SRC, bridge_path, bridge_sources, target


def enable_bridge(work):
    source, header = bridge_sources()
    sdk = os.environ.get("CUDA_HOME")
    inc = []
    if os.environ.get("KUDA_HOME"):
        inc.append(Path(os.environ["KUDA_HOME"]) / "toolchain/12.9.2/include")
    if sdk:
        inc.append(Path(sdk) / "include")
    if shutil.which("nvcc"):
        inc.append(Path(shutil.which("nvcc")).resolve().parents[1] / "include")
    inc.extend([Path("/usr/local/cuda/include"), Path("/usr/include")])
    include = next((v for v in inc if (v / "cuda.h").is_file()), None)
    if not include:
        raise SystemExit("Cannot find cuda.h. Set CUDA_HOME or activate toolchain/env.sh.")
    built = work / "libkuda.so"
    sp.run(
        [
            os.environ.get("CC", "gcc"),
            "-O2",
            "-std=c11",
            "-shared",
            "-fPIC",
            "-I" + str(header.parent),
            "-isystem",
            str(include),
            str(source),
            "-L/usr/lib/wsl/lib",
            "-Wl,-z,defs,-soname,libkuda.so",
            "-l:libcuda.so.1",
            "-o",
            str(built),
        ],
        check=True,
    )
    built.replace(bridge_path())


def main():
    names = sorted(x.stem for x in SRC.glob("*.cu"))
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arch", default="70", help="Comma-separated native targets, for example 70,75")
    p.add_argument("--compiler", choices=["nvcc", "nvcc-volta", "kvcc"], default=None)
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--only", nargs="+", choices=names)
    p.add_argument("--force", action="store_true")
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()
    sms = sorted({int(sm.removeprefix("sm_")) for sm in args.arch.split(",")})
    if any(sm not in (70, 75) for sm in sms):
        p.error("Optimized images currently target sm_70 and sm_75")
    compiler = args.compiler or ("nvcc-volta" if shutil.which("nvcc-volta") else "nvcc")
    tool = shutil.which(compiler)
    if not tool:
        p.error(f"{compiler} not on PATH")
    version = sp.check_output([tool, "--version"], text=True).strip()
    if "release 13." in version and compiler != "kvcc" and 70 in sms:
        p.error("Native NVCC 13 cannot assemble sm_70. Use CUDA 12.9 or KUDA-Volta.")
    CACHE.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=CACHE) as temp:
        work = Path(temp)
        enable_bridge(work)

        def build(pair):
            sm, name = pair
            out = target(name, sm)
            meta = out.with_suffix(".json")
            if not args.force and out.is_file() and meta.is_file():
                d = json.loads(meta.read_text())
                if (
                    d.get("version") == version
                    and d.get("compiler") == compiler
                    and d.get("sha256") == hashlib.sha256(out.read_bytes()).hexdigest()
                ):
                    print("Reuse", out.name, flush=True)
                    return
            obj = work / out.name
            cmd = [tool, "-std=c++20", "-O3", "--cubin", f"-arch=sm_{sm}", "-I" + str(SRC)]
            if compiler != "kvcc":
                cmd.extend(["-Wno-deprecated-gpu-targets", "-lineinfo"])
                if args.verbose:
                    cmd.append("-Xptxas=-v")
            cmd.extend([str(SRC / (name + ".cu")), "-o", str(obj)])
            print("Compile", name, f"sm_{sm}", compiler, flush=True)
            sp.run(cmd, check=True)
            data = obj.read_bytes()
            if data[:4] != b"\x7fELF":
                raise ValueError("Expected a native cubin")
            tmpmeta = work / meta.name
            tmpmeta.write_text(
                json.dumps(
                    {
                        "compiler": compiler,
                        "version": version,
                        "arch": sm,
                        "sha256": hashlib.sha256(data).hexdigest(),
                    },
                    indent=2,
                )
                + "\n"
            )
            obj.replace(out)
            tmpmeta.replace(meta)

        with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
            list(pool.map(build, [(sm, n) for sm in sms for n in (args.only or names)]))
    print("Ready", CACHE)


if __name__ == "__main__":
    main()
