"""Stage a private read-only runtime for a compatible local Ubuntu 24.04 host.

No network access, registry operations, shell expansion, home-directory
mounts, or driver copying. Run only in a trusted, dedicated Python environment.
This is a local verification fixture. It is not a redistribution bundle.
"""

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from importlib.util import find_spec
from pathlib import Path


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(4 * 1024**2):
            digest.update(chunk)
    return digest.hexdigest()


def copy(src, dest):
    if src.is_dir():
        shutil.copytree(
            src,
            dest,
            ignore=shutil.ignore_patterns(
                "__pycache__",
                "*.pyc",
                ".git",
                ".env",
                "site-packages",
                "dist-packages",
                "sitecustomize.py",
                "usercustomize.py",
                "*.pth",
                "*.pem",
            ),
        )
    else:
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(src, dest)


def shared_libs(roots):
    """Collect SONAME dependencies from trusted, already installed local binaries."""
    found = {}
    for root in roots:
        output = subprocess.check_output(["ldd", str(root)], text=True)
        if "not found" in output:
            raise ValueError(f"Unresolved dependencies for {root.name}")
        for name, filename in re.findall(r"^\s*(\S+) => (/\S+) ", output, flags=re.MULTILINE):
            if name.startswith(
                (
                    "libcuda.so",
                    "libnvidia",
                    "libdxcore",
                    "libd3d12",
                    "libtorch",
                    "libc10",
                    "libshm",
                    "libpython",
                )
            ):
                continue
            if re.fullmatch(r"lib(c|m|pthread|resolv|util|rt|dl|nss_\w+)\.so\.\d+", name):
                continue
            if Path(name).name != name:
                raise ValueError("Unexpected shared library name")
            real = Path(filename).resolve(strict=True)
            if (
                name in found
                and not real.samefile(found[name])
                and sha256(real) != sha256(found[name])
            ):
                raise ValueError(f"Conflicting runtime libraries for {name}")
            found[name] = real
    return found


def prepare(root, with_tests=False):
    runtime = root / "runtime"
    exe = Path(sys.executable).resolve()
    stdlib = Path(sysconfig.get_path("stdlib"))
    copy(exe, runtime / "bin/python3.12")
    copy(stdlib, runtime / "lib/python3.12")
    # An explicit allowlist avoids including pip configuration, credentials,
    # arbitrary site customizations and unrelated packages from the host.
    packages = (
        "torch",
        "torchgen",
        "functorch",
        "typing_extensions",
        "numpy",
        "yaml",
        "tokenizers",
        "tqdm",
        "gguf",
        "sentencepiece",
        "packaging",
        "filelock",
        "jinja2",
        "markupsafe",
        "networkx",
        "fsspec",
        "sympy",
        "mpmath",
        "psutil",
    )
    if with_tests:
        # pytest still imports its top-level py.py compatibility shim.
        packages += ("pytest", "_pytest", "py", "iniconfig", "pluggy", "pygments")
    for name in packages:
        spec = find_spec(name)
        if spec is None or not spec.origin:
            if name in {"sentencepiece", "psutil"}:
                continue
            raise ImportError(f"Install {name} in the local environment first")
        src = Path(spec.origin)
        if spec.submodule_search_locations:
            src = src.parent
        copy(src, runtime / "site" / src.name)
        extra = src.parent / (name + ".libs")
        if extra.is_dir():
            copy(extra, runtime / "site" / extra.name)

    libdir = Path(find_spec("torch").origin).parent / "lib"
    files = [
        exe,
        *libdir.glob("libtorch_*.so"),
        libdir / "libtorch.so",
        *libdir.parent.glob("_C.*.so"),
        *libdir.glob("libc10*.so"),
    ]
    dyn = stdlib / "lib-dynload"
    for name in ("_ssl", "_hashlib", "_ctypes", "_lzma", "_bz2", "_uuid", "_sqlite3"):
        files.extend(dyn.glob(name + ".*.so"))
    libraries = shared_libs(files)
    # dlopen dependencies are invisible to ldd on libtorch alone. In
    # particular, the cuDNN dispatcher loads its convolution and graph
    # engines lazily when a reference test first calls torch.conv1d.
    lazy = {}
    if "libcudnn.so.9" in libraries:
        parent = libraries["libcudnn.so.9"].parent
        for part in (
            "adv",
            "cnn",
            "engines_precompiled",
            "engines_runtime_compiled",
            "graph",
            "heuristic",
            "ops",
        ):
            name = f"libcudnn_{part}.so.9"
            lazy[name] = (parent / name).resolve(strict=True)
    for name, file in libraries.items():
        if re.fullmatch(r"libnvrtc\.so\.\d+", name):
            for lib in file.parent.glob("libnvrtc-builtins*.so.*"):
                if re.fullmatch(r"libnvrtc-builtins(?:\.alt)?\.so\.\d+(?:\.\d+)*", lib.name):
                    lazy[lib.name] = lib.resolve(strict=True)
    for name, lib in {**libraries, **lazy}.items():
        copy(lib, runtime / "deps" / name)
    # Runtime library inventories are intentionally local and contain no paths to the host.
    from kuda._arch import SUPPORTED
    from kuda._paths import SRC, bridge_path, target

    architectures = []
    for sm in SUPPORTED:
        images = [target(f.stem, sm) for f in sorted(SRC.glob("*.cu"))]
        if not all(p.is_file() and p.with_suffix(".json").is_file() for p in images):
            continue
        for image in images:
            meta = image.with_suffix(".json")
            data = json.loads(meta.read_text())
            if data["arch"] != sm or data["sha256"] != sha256(image):
                raise ValueError(f"Invalid prebuilt kernel {image.name}")
            for file in (image, meta):
                copy(file, runtime / "kernels" / file.name)
        architectures.append(sm)
    if not architectures:
        raise FileNotFoundError("First build all modules for at least one target")
    bridge = bridge_path()
    copy(bridge, runtime / "kernels" / bridge.name)
    manifest = {
        "architectures": architectures,
        "with_tests": with_tests,
        "files": {
            f.relative_to(runtime).as_posix(): sha256(f)
            for f in sorted(runtime.rglob("*"))
            if f.is_file()
        },
    }
    (runtime / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return runtime, architectures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument(
        "--with-tests", action="store_true", help="Include the offline pytest dependencies"
    )
    args = parser.parse_args()
    if (
        sys.version_info[:2] != (3, 12)
        or platform.machine() != "x86_64"
        or platform.freedesktop_os_release().get("VERSION_ID") != "24.04"
        or platform.freedesktop_os_release().get("ID") != "ubuntu"
    ):
        parser.error("The local runtime template targets Ubuntu 24.04 x86_64 and CPython 3.12")
    dest = args.destination.absolute()
    if dest.exists() or dest.is_symlink() or not dest.parent.is_dir():
        parser.error("Choose a new path in an existing private directory")
    if shutil.disk_usage(dest.parent).free < 7 * 1024**3:
        parser.error("Allow 7 GiB for staging the measured environment")
    os.umask(0o077)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        directory, sms = prepare(Path(temp), args.with_tests)
        directory.rename(dest)
    print("Prepared local runtime for", ", ".join(f"sm_{i}" for i in sms))


if __name__ == "__main__":
    main()
