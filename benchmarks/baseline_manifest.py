"""Inventory the trusted local reference build. This is a checksum, not a signature."""

import argparse
import hashlib
import subprocess
import tarfile
from pathlib import Path

if __package__:
    from ._records import write_record
    from .run_hybrid import PIN
else:
    from _records import write_record
    from run_hybrid import PIN

REQUIRED = {
    "GGML_CUDA": "ON",
    "GGML_CUDA_FA": "ON",
    "GGML_CUDA_GRAPHS": "ON",
    "GGML_CUDA_NCCL": "OFF",
    "GGML_NATIVE": "ON",
}


def digest(stream):
    h = hashlib.sha256()
    while block := stream.read(4 << 20):
        h.update(block)
    return h.hexdigest()


def checksum(path):
    with path.open("rb") as f:
        return digest(f)


def checked_archive(repo, src):
    """Compare extracted regular files and symlink targets with the pinned archive."""
    count = 0
    expected = set()
    cmd = ["git", "-C", str(repo), "archive", "--format=tar", PIN]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        try:
            with tarfile.open(fileobj=proc.stdout, mode="r|") as stream:
                for item in stream:
                    p = src / item.name
                    if not p.resolve().is_relative_to(src.resolve()):
                        raise ValueError("Unexpected file outside the source tree")
                    if item.isdir():
                        continue
                    expected.add(p)
                    if item.issym():
                        ok = p.is_symlink() and str(p.readlink()) == item.linkname
                    elif item.isreg():
                        ok = not p.is_symlink() and checksum(p) == digest(stream.extractfile(item))
                    else:
                        ok = False
                    if not ok:
                        raise ValueError(f"Reference source differs at {item.name}")
                    count += 1
            proc.stdout.read()
        finally:
            proc.stdout.close()
        if proc.wait() or not count:
            raise ValueError("Failed to read the reference archive")
    if any(p not in expected for p in src.rglob("*") if p.is_file() or p.is_symlink()):
        raise ValueError("Unexpected additional files in the reference tree")
    return count


def inventory(base):
    cache = {}
    for line in (base / "build/CMakeCache.txt").read_text().splitlines():
        if "=" in line and ":" in line.partition("=")[0] and not line.startswith(("#", "/")):
            key, _, value = line.partition("=")
            cache[key.split(":")[0]] = value
    if any(cache.get(k) != v for k, v in REQUIRED.items()):
        raise ValueError("Expected a native, CUDA, FA and graph enabled build without NCCL")
    target = cache["CMAKE_CUDA_ARCHITECTURES"]
    if target not in ("70-real", "75-real", "80-real", "86-real", "87-real", "89-real"):
        raise ValueError("Build exactly one supported CUDA target")
    libs = ["llama", "ggml", "ggml-base", "ggml-cpu", "ggml-cuda"]
    paths = ["router", "runner"] + [f"build/bin/lib{k}.so" for k in libs]
    hashes = {}
    for name in paths:
        p = base / name
        if not p.resolve(strict=True).is_relative_to(base.resolve()):
            raise ValueError("Use files in the reference build")
        hashes[name] = checksum(p)
    return {"pin": PIN, "architecture": target, "cmake": REQUIRED, "files": hashes}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("repo", type=Path)
    p.add_argument("build", type=Path)
    args = p.parse_args()
    count = checked_archive(args.repo, args.build / "src")
    data = {**inventory(args.build), "source_files_checked": count}
    write_record(args.build / "baseline.json", data)
    print("Checked", count, "source files and links at", PIN, flush=True)


if __name__ == "__main__":
    main()
