"""Fetch or validate the two exact, public Qwen3.5 text fixtures. Python stdlib only."""

import argparse
import hashlib
import os
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen

# The tokenizer is byte-identical between these two pinned Qwen revisions.
TOKENIZER = "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"
MODELS = {
    "0.8B": (
        "ggml-org/Qwen3.5-0.8B-GGUF",
        "1c0b5292de5ccd62235595d1557c0d70d46c3d9d",
        "Qwen3.5-0.8B-Q4_0.gguf",
        563036064,
        "57d1997790d1744fba5b40a7317df71ea5e2acee28c47e78f0cce39c0703f8cf",
        "2fc06364715b967f1860aea9cf38778875588b17",
    ),
    "9B": (
        "unsloth/Qwen3.5-9B-GGUF",
        "3885219b6810b007914f3a7950a8d1b469d598a5",
        "Qwen3.5-9B-Q4_K_M.gguf",
        5680522464,
        "03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8",
        "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
    ),
}


def verify(stream, size, sha256, sink=None):
    h = hashlib.sha256()
    count = 0
    while chunk := stream.read(4 * 1024 * 1024):
        count += len(chunk)
        if count > size:
            raise ValueError("Unexpected file size")
        h.update(chunk)
        if sink is not None:
            sink.write(chunk)
            if count % (512 * 1024**2) == 0:
                print(f"{count // 1024**2} MiB", flush=True)
    if count != size or h.hexdigest() != sha256:
        raise ValueError("Wrong size or SHA-256. Check the exact model revision.")


def ensure(dst, url, size, sha256, offline, *, quiet=False):
    if dst.is_symlink():
        raise ValueError(f"Refusing a symbolic link at {dst}")
    if dst.is_file():
        with dst.open("rb") as src:
            verify(src, size, sha256)
    else:
        if offline:
            raise FileNotFoundError(dst)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(dst.parent).free < size + 512 * 1024**2:
            raise OSError(f"Insufficient space to fetch {dst.name}")
        with tempfile.TemporaryDirectory(dir=dst.parent) as tmp:
            partial = Path(tmp) / "payload"
            with urlopen(url, timeout=120) as src, partial.open("xb") as sink:
                verify(src, size, sha256, sink)
                sink.flush()
                os.fsync(sink.fileno())
            # Publish atomically without replacing an existing or concurrent file.
            os.link(partial, dst)
    if not quiet:
        print(f"{sha256}  {dst}", flush=True)


def inputs(variant, root, offline):
    repo, rev, name, size, sha, tok_rev = MODELS[variant]
    dest = Path(root) / repo.split("/")[-1]
    base = "https://huggingface.co/"
    tokenizer_url = f"{base}Qwen/Qwen3.5-{variant}/resolve/{tok_rev}/tokenizer.json"
    ensure(dest / "tokenizer.json", tokenizer_url, 12807982, TOKENIZER, offline)
    ensure(dest / name, f"{base}{repo}/resolve/{rev}/{name}", size, sha, offline)
    return dest / name, dest / "tokenizer.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=MODELS)
    parser.add_argument("--root", default="models", type=Path)
    parser.add_argument("--offline", action="store_true", help="Verify only, never fetch")
    args = parser.parse_args()
    inputs(args.variant, args.root, args.offline)


if __name__ == "__main__":
    main()
