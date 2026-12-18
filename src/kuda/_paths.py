import hashlib
import os
from pathlib import Path

BASE = Path(__file__).resolve().parent
SRC = BASE / "csrc"
CACHE = Path(os.environ.get("KUDA_CACHE", Path.home() / ".cache/kuda-volta/kernels")).expanduser()


def kernel_source(module):
    if module == "fa3_gqa7":
        return SRC / "volta" / "fa3_gqa7.cu"
    return SRC / (module + ".cu")


def fingerprint(module):
    digest = hashlib.sha256()
    sources = [kernel_source(module)]
    if module == "fa3_gqa7":
        sources.append(kernel_source("fa3"))
    for src in [*sources, *sorted(SRC.glob("*.cuh"))]:
        digest.update(src.name.encode())
        digest.update(src.read_bytes())
    return digest.hexdigest()[:16]


def target(module, sm):
    return CACHE / f"{module}.{fingerprint(module)}.sm_{sm}.cubin"


def bridge_sources():
    root = BASE.parents[1] / "toolchain"
    if (root / "src/kuda.c").is_file():
        return root / "src/kuda.c", root / "include/kuda.h"
    return BASE / "_bridge/kuda.c", BASE / "_headers/kuda.h"


def bridge_path():
    source, header = bridge_sources()
    paired = SRC / "paged_launch.c"
    key = hashlib.sha256(
        source.read_bytes() + header.read_bytes() + paired.read_bytes()
    ).hexdigest()[:16]
    return CACHE / f"libkuda.{key}.so"
