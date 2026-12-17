"""Build a native Kepler cubin offline, without a GPU, PyTorch or a CUDA driver."""

from __future__ import annotations

import argparse
import ctypes as C
import json
import os
import re
import subprocess
import sys
import tempfile
from hashlib import sha256
from pathlib import Path

from . import SIGNATURES, TARGETS

SOURCE = Path(__file__).with_name("kernels.cu")
SUPPORTED = {"10.2": TARGETS, "11.8": (35, 37)}


def cache() -> Path:
    return Path(os.environ.get("KUDA_KEPLER_CACHE", Path.home() / ".cache/kuda/kepler"))


def source_bytes():
    return SOURCE.read_bytes().replace(b"\r\n", b"\n")


def open_compiler(root):
    libs = [root / "lib64", root / "targets/x86_64-linux/lib"]
    library = next(
        (
            p
            for lib in libs
            for name in ("libnvrtc.so", "libnvrtc.so.10.2", "libnvrtc.so.11.2")
            if (p := lib / name).is_file()
        ),
        None,
    )
    if library is None:
        raise FileNotFoundError(f"No supported libnvrtc under {root}")
    dll = C.CDLL(str(library))
    major, minor = C.c_int(), C.c_int()
    if dll.nvrtcVersion(C.byref(major), C.byref(minor)):
        raise RuntimeError("nvrtcVersion failed")
    version = f"{major.value}.{minor.value}"
    if version not in SUPPORTED:
        raise ValueError(f"Use a CUDA 10.2 or 11.8 toolkit. Found NVRTC {version}")
    builtins = library.with_name(
        "libnvrtc-builtins.so" if version == "10.2" else f"libnvrtc-builtins.so.{version}"
    )
    if not builtins.is_file():
        raise FileNotFoundError(builtins)
    dll.builtins = C.CDLL(str(builtins))
    dll.nvrtcGetErrorString.restype = C.c_char_p
    return version, dll


def compile_ptx(dll, sm):
    def check(code):
        if code:
            raise RuntimeError(dll.nvrtcGetErrorString(code).decode())

    program = C.c_void_p()
    check(dll.nvrtcCreateProgram(C.byref(program), source_bytes(), b"kernels.cu", 0, None, None))

    def read(field):
        size = C.c_size_t()
        check(getattr(dll, f"nvrtcGet{field}Size")(program, C.byref(size)))
        data = C.create_string_buffer(size.value)
        check(getattr(dll, f"nvrtcGet{field}")(program, data))
        return data.value

    try:
        opts = (C.c_char_p * 2)(b"--std=c++11", f"--gpu-architecture=compute_{sm}".encode())
        code = dll.nvrtcCompileProgram(program, len(opts), opts)
        if code:
            raise RuntimeError(
                f"NVRTC {code} for sm_{sm}\n{read('ProgramLog').decode(errors='replace')}"
            )
        return read("PTX")
    finally:
        dll.nvrtcDestroyProgram(C.byref(program))


def check_ptx(ptx, sm):
    src = ptx.decode()
    if not re.search(rf"^\.target\s+sm_{sm}\b", src, re.MULTILINE):
        raise ValueError(f"Expected PTX target sm_{sm}")
    entries = re.findall(r"\.entry\s+(\w+)\s*\(([^)]*)\)", src, re.DOTALL)
    observed = {name: re.findall(r"\.param\s+\.(\w+)", sig) for name, sig in entries}
    types = {"p": "u64", "i": "u32", "f": "f32"}
    expected = {name: [types[c] for c in sig] for name, sig in SIGNATURES.items()}
    if observed != expected:
        raise ValueError(f"Unexpected PTX ABI {observed}")


def check_elf(image, sm):
    if (
        sm not in TARGETS
        or len(image) < 64
        or image[:6] != b"\x7fELF\x02\x01"
        or int.from_bytes(image[18:20], "little") != 190
        or image[48] != sm
    ):
        raise ValueError(f"Invalid native ELF for sm_{sm}")


def load_image(sm, folder=None):
    base = (folder or cache()) / f"sm_{sm}"
    meta = json.loads(base.with_suffix(".json").read_text())
    image = base.with_suffix(".cubin").read_bytes()
    check_elf(image, sm)
    if (
        meta.get("sm") != sm
        or sm not in SUPPORTED.get(meta.get("toolkit"), ())
        or meta.get("bytes") != len(image)
        or meta.get("compute") != (30 if sm == 32 else sm)
        or meta.get("sha256") != sha256(image).hexdigest()
        or meta.get("source_sha256") != sha256(source_bytes()).hexdigest()
        or meta.get("abi") != SIGNATURES
    ):
        raise ValueError(f"Stale or inconsistent sm_{sm} image. Rebuild with kuda.kepler.build")
    return image


def _assemble(root, targets, folder, *, keep_ptx=False):
    root = Path(root).resolve()
    folder = folder or cache()
    version, dll = open_compiler(root)
    if targets is None:
        targets = SUPPORTED[version]
    if not targets or not set(targets).issubset(SUPPORTED[version]):
        raise ValueError(f"CUDA {version} supports {SUPPORTED[version]} in the Kepler backend")
    ptxas, dump = (root / "bin" / name for name in ("ptxas", "cuobjdump"))
    for tool in (ptxas, dump):
        if f"release {version}," not in subprocess.check_output([tool, "--version"], text=True):
            raise ValueError(f"NVRTC and {tool} versions disagree")
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    results = []
    for sm in targets:
        # Linux x86 CUDA 10.2 NVRTC lacks compute_32 builtins. Assemble the
        # common Kepler PTX subset for the physical sm_32 target instead.
        virtual = 30 if sm == 32 else sm
        ptx = compile_ptx(dll, virtual)
        check_ptx(ptx, virtual)
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            src = Path(tmp) / "kernels.ptx"
            src.write_bytes(ptx)
            binary = Path(tmp) / f"sm_{sm}.cubin"
            subprocess.run([ptxas, f"-arch=sm_{sm}", "-O2", src, "-o", binary], check=True)
            image = binary.read_bytes()
            check_elf(image, sm)
            symbols = subprocess.check_output([dump, "--dump-elf-symbols", binary], text=True)
            names = set(re.findall(r"\bSTO_ENTRY\s+(kp_\w+)\b", symbols))
            if names != SIGNATURES.keys():
                raise ValueError(f"Unexpected CUDA symbols {names}")
            info = {
                "sm": sm,
                "compute": virtual,
                "ptx_sha256": sha256(ptx).hexdigest(),
                "toolkit": version,
                "source_sha256": sha256(source_bytes()).hexdigest(),
                "sha256": sha256(image).hexdigest(),
                "bytes": len(image),
                "abi": SIGNATURES,
            }
            meta = binary.with_suffix(".json")
            meta.write_text(json.dumps(info, indent=2, sort_keys=True) + "\n")
            binary.replace(folder / binary.name)
            if keep_ptx:
                src.replace(folder / f"sm_{sm}.ptx")
            meta.replace(folder / meta.name)
            load_image(sm, folder)
            results.append(info)
    return results


def build(root, targets=None, folder=None, *, keep_ptx=False):
    # Old NVRTC dlopens the unversioned builtins by basename. Isolate each
    # toolkit in a child so a newer system library cannot silently take over.
    root = Path(root).resolve()
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[2])
    env["LD_LIBRARY_PATH"] = os.pathsep.join(
        str(root / subdir) for subdir in ("lib64", "targets/x86_64-linux/lib")
    )
    command = [
        sys.executable,
        "-m",
        "kuda.kepler.build",
        "--_worker",
        "--toolkit",
        str(root),
        "--output",
        str(folder or cache()),
    ]
    if keep_ptx:
        command.append("--keep-ptx")
    if targets is not None:
        if not targets:
            raise ValueError("Select one or more Kepler targets")
        command.extend(["--arch", ",".join(map(str, targets))])
    return json.loads(subprocess.check_output(command, env=env, text=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--_worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--toolkit", type=Path, required=True)
    parser.add_argument(
        "--arch", help="comma-separated SM numbers, default all supported by toolkit"
    )
    parser.add_argument("--output", type=Path, default=cache())
    parser.add_argument(
        "--keep-ptx", action="store_true", help="Keep the intermediate PTX for inspection"
    )
    args = parser.parse_args()
    targets = [int(x.removeprefix("sm_")) for x in args.arch.split(",")] if args.arch else None
    builder = _assemble if args._worker else build
    print(
        json.dumps(
            builder(args.toolkit, targets, args.output, keep_ptx=args.keep_ptx),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
