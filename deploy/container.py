"""Build or run a local, non-root GPU check. Does not register a persistent runner."""

import argparse
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TESTS = (
    "attention",
    "bf16",
    "compact",
    "decode_fusion",
    "decoder",
    "flash_apis",
    "fusion",
    "gguf",
    "int4",
    "local_attention",
    "nn",
    "paged",
    "quant",
    "qwen35",
    "scaled",
    "sdpa",
    "speech",
)


def sources():
    mapping = {
        "Dockerfile": "deploy/Dockerfile",
        "app/entry.py": "deploy/entry.py",
        "app/qwen35_inputs.py": "examples/qwen35_inputs.py",
        "app/LICENSE": "LICENSE",
        "app/NOTICE": "NOTICE",
        "app/kuda/_bridge/kuda.c": "toolchain/src/kuda.c",
        "app/kuda/_headers/kuda.h": "toolchain/include/kuda.h",
    }
    for test in TESTS:
        mapping[f"app/tests/test_{test}.py"] = f"tests/test_{test}.py"
    for path in sorted((ROOT / "src/kuda").rglob("*")):
        if path.is_file() and path.suffix in (".c", ".cu", ".cuh", ".py"):
            mapping["app/" + path.relative_to(ROOT / "src").as_posix()] = str(
                path.relative_to(ROOT)
            )
    for name, src in sorted(mapping.items()):
        path = ROOT / src
        if not path.is_file() or path.resolve() != path or not path.resolve().is_relative_to(ROOT):
            raise ValueError("Build inputs must be regular files in this trusted checkout")
        yield name, path.read_bytes()


def context():
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        for name, data in sources():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            info.mode = 0o444
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def mount(path, dest):
    path = path.resolve(strict=True)
    if any(c in str(path) for c in ',\n\r"'):
        raise ValueError("Use a simple path without CSV metacharacters")
    return ["--mount", f"type=bind,src={path},dst={dest},readonly"]


def gpu_indices(string):
    if not re.fullmatch(r"\d+(,\d+)*", string):
        raise ValueError("Provide numeric GPU indices separated by commas")
    values = [int(v) for v in string.split(",")]
    if len(set(values)) != len(values):
        raise ValueError("Do not repeat GPU indices")
    return values


def verify_runtime(root, *, tests=False):
    """Reject accidental changes to a trusted local staging tree before executing it."""
    root = root.resolve(strict=True)
    manifest = root / "manifest.json"
    if not manifest.is_file() or manifest.is_symlink():
        raise FileNotFoundError("Use a private, complete runtime from deploy/stage.py")
    data = json.loads(manifest.read_text())
    if tests and data.get("with_tests") is not True:
        raise ValueError("Stage the runtime with --with-tests")
    files = dict(data["files"])
    if not {"bin/python3.12", "site/torch/__init__.py"} <= files.keys():
        raise ValueError("Missing runtime entry point or PyTorch")
    for p in root.rglob("*"):
        if p.is_symlink():
            raise ValueError("Staging must not contain symlinks")
        if p == manifest or p.is_dir():
            continue
        name = p.relative_to(root).as_posix()
        if not p.is_file() or name not in files:
            raise ValueError("Unexpected staged file")
        digest = hashlib.sha256()
        with p.open("rb") as f:
            while block := f.read(4 << 20):
                digest.update(block)
        if digest.hexdigest() != files.pop(name):
            raise ValueError("Staged file digest mismatch")
    if files:
        raise ValueError("Missing staged files")


def local_daemon():
    """This private runtime must stay on the machine that built it."""
    if os.environ.get("DOCKER_HOST") and not os.environ["DOCKER_HOST"].startswith("unix:///"):
        raise ValueError("Select a local Docker daemon")
    endpoint = subprocess.check_output(
        ["docker", "context", "inspect", "--format", "{{.Endpoints.docker.Host}}"], text=True
    ).strip()
    if not endpoint.startswith("unix:///"):
        raise ValueError("Select a local Docker context")


def run(args, image, index):
    if os.geteuid() == 0:
        raise RuntimeError("Use a non-root local account with Docker access")
    uuid = subprocess.check_output(
        ["nvidia-smi", "-i", str(index), "--query-gpu=uuid", "--format=csv,noheader"], text=True
    ).strip()
    if not re.fullmatch(r"GPU-[a-f0-9A-F-]{36}", uuid):
        raise ValueError("Expected one physical NVIDIA GPU UUID")
    cmd = [
        "docker",
        "run",
        "--rm",
        "--pull=never",
        "--network=none",
        "--read-only",
        "--user",
        f"{os.getuid()}:{os.getgid()}",
        "--cap-drop",
        "ALL",
        "--pids-limit=256",
        "--security-opt",
        "no-new-privileges",
        "--tmpfs",
        "/tmp:rw,nosuid,nodev,size=256m",
        "--gpus",
        f"device={index}",
        "--env",
        "CUDA_VISIBLE_DEVICES",
    ]
    if not (args.runtime / "manifest.json").is_file():
        raise FileNotFoundError("Stage a private runtime with deploy/stage.py")
    cmd.extend(mount(args.runtime, "/runtime"))
    if args.mode not in ("check", "tests"):
        filename = {"9B": "Qwen3.5-9B-Q4_K_M.gguf", "0.8B": "Qwen3.5-0.8B-Q4_0.gguf"}[args.variant]
        directory = args.models / f"Qwen3.5-{args.variant}-GGUF"
        cmd.extend(mount(directory / filename, "/model/weights.gguf"))
        cmd.extend(mount(directory / "tokenizer.json", "/model/tokenizer.json"))
    interactive = args.mode in ("ask", "route")
    if interactive:
        cmd.append("--interactive")
    cmd.extend([image, args.mode, "--variant", args.variant])
    if args.full:
        cmd.append("--full")
    if args.tiled:
        cmd.append("--tiled")
    result = subprocess.run(
        cmd,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": uuid},
        check=False,
        text=True,
        stdout=None if interactive else subprocess.PIPE,
    )
    if result.returncode:
        if result.stdout:
            sys.stderr.write(result.stdout)
        raise RuntimeError(f"GPU check failed on index {index} (exit {result.returncode})")
    return result.stdout


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("build", "check", "smoke", "ask", "route", "tests"))
    p.add_argument("--runtime", type=Path)
    p.add_argument("--models", type=Path, default=Path("models"))
    p.add_argument("--variant", choices=("0.8B", "9B"), default="0.8B")
    p.add_argument("--gpus", type=gpu_indices, default="0")
    p.add_argument("--full", action="store_true")
    p.add_argument(
        "--tiled",
        action="store_true",
        help="9B route only. Reserves extra memory for graph buckets.",
    )
    p.add_argument(
        "--parallel", action="store_true", help="Independent checks only. Never benchmark this way."
    )
    args = p.parse_args()
    if args.tiled and (args.mode != "route" or args.variant != "9B"):
        p.error("--tiled is only for route --variant 9B")
    local_daemon()
    payload = context()
    tag = "kuda-local:probe-" + hashlib.sha256(payload).hexdigest()[:16]
    if args.mode == "build":
        subprocess.run(
            ["docker", "build", "--network=none", "--pull=false", "-t", tag, "-"],
            input=payload,
            check=True,
        )
        print(tag)
        return
    if args.runtime is None:
        p.error("Provide the staged --runtime directory")
    if args.mode in ("ask", "route") and (args.parallel or len(args.gpus) != 1):
        p.error("The interactive modes take one device")
    if args.full and args.mode not in ("check", "smoke"):
        p.error("Use --full with check or smoke")
    verify_runtime(args.runtime, tests=args.mode == "tests")
    image = subprocess.check_output(
        ["docker", "image", "inspect", tag, "--format", "{{.Id}}"], text=True
    ).strip()
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", image):
        p.error("First build the trusted local probe")
    with ThreadPoolExecutor(max_workers=len(args.gpus) if args.parallel else 1) as pool:
        for reply in pool.map(lambda i: run(args, image, i), args.gpus):
            if reply:
                sys.stdout.write(reply)


if __name__ == "__main__":
    main()
