"""Extract pinned Linux x86-64 Kepler compiler files into a new local directory."""

import argparse
import json
import subprocess
import tempfile
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

MANIFEST = Path(__file__).resolve().parents[1] / "docs/kepler-packages.json"
ORIGIN = "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu1804/x86_64/"


def unpack(version, output, local=None):
    entries = json.loads(MANIFEST.read_text())["packages"]
    suffix = "-" + version.replace(".", "-")
    packages = [row for row in entries if row["name"].endswith(suffix)]
    expected = {"cuda-" + name + suffix for name in ["nvrtc", "nvcc", "cuobjdump", "nvdisasm"]}
    if len(packages) != len(expected) or {row["name"] for row in packages} != expected:
        raise ValueError("Incomplete toolkit manifest")
    if output.exists():
        raise FileExistsError(output)
    with tempfile.TemporaryDirectory() as tmp:
        paths = []
        for row in packages:
            name = f"{row['name']}_{row['version']}_amd64.deb"
            if Path(name).name != name or row["url"] != ORIGIN + name:
                raise ValueError("Unexpected toolkit archive path")
            dst = Path(tmp) / name
            src = (
                (local / name).open("rb") if local is not None else urlopen(row["url"], timeout=90)
            )
            with src:
                data = src.read(row["bytes"] + 1)
            if len(data) != row["bytes"] or sha256(data).hexdigest() != row["sha256"]:
                raise ValueError(f"Package size or SHA-256 mismatch for {name}")
            dst.write_bytes(data)
            del data
            paths.append(dst)
        output.mkdir(parents=True, exist_ok=False)
        for path in paths:
            subprocess.run(["dpkg-deb", "--extract", str(path), str(output.resolve())], check=True)
    return output.resolve() / "usr" / "local" / f"cuda-{version}"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("version", choices=["10.2", "11.8"])
    p.add_argument("output", type=Path, help="New directory. No root access required")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--from-directory", type=Path, help="Use local .deb files")
    group.add_argument(
        "--download", action="store_true", help="Fetch the listed packages from NVIDIA"
    )
    args = p.parse_args()
    print(unpack(args.version, args.output, args.from_directory))


if __name__ == "__main__":
    main()
