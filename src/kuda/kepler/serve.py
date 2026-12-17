"""Start a loopback vLLM CPU host with a single Kepler GPU and a local GGUF."""

import argparse
import importlib.metadata
import json
import os
import shlex
import sys
from pathlib import Path

from .vllm import engine_args


def command(argv):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument(
        "--config", type=Path, required=True, help="Local HF model and tokenizer directory"
    )
    p.add_argument("--context", type=int, default=512)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--name", default="kuda-kepler")
    socket = p.add_mutually_exclusive_group()
    socket.add_argument("--port", type=int, default=8000)
    socket.add_argument("--uds", type=Path, help="New Unix socket inside a private directory")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args(argv)
    if not 1 <= a.port <= 65535 or not a.name.strip() or a.name.startswith("-"):
        p.error("Expected a valid port and model name")
    try:
        opts = engine_args(
            a.config.expanduser(), a.model.expanduser(), capacity=a.context, ordinal=a.device
        )
    except (OSError, ValueError) as exc:
        p.error(str(exc))
    if not (Path(opts["tokenizer"]) / "tokenizer.json").is_file():
        p.error("A matching local tokenizer.json is required")
    cmd = [
        sys.executable,
        "-m",
        "vllm.entrypoints.cli.main",
        "serve",
        opts.pop("model"),
        "--served-model-name",
        a.name,
        "--shutdown-timeout",
        "20",
    ]
    if a.uds is not None:
        path = a.uds.expanduser().absolute()
        if not path.parent.is_dir() or path.is_symlink() or path.exists():
            p.error("Supply an unused Unix socket path with an existing parent directory")
        cmd.extend(["--uds", str(path)])
    else:
        cmd.extend(["--host", "127.0.0.1", "--port", str(a.port)])
    # False by default. No positive or negative trust flag is required.
    opts.pop("trust_remote_code")
    for key, value in opts.items():
        flag = key.replace("_", "-")
        if isinstance(value, bool):
            cmd.append(("--" if value else "--no-") + flag)
        else:
            cmd.extend(["--" + flag, json.dumps(value) if isinstance(value, dict) else str(value)])
    env = {
        "KUDA_KEPLER_VLLM": "1",
        # The CPU sampler must stay on the CPU even when libcuda sees a GPU.
        "TRITON_DEFAULT_BACKEND": "cpu",
        "KUDA_VLLM": "0",
        "VLLM_PLUGINS": "kuda",
        "VLLM_HOST_IP": "127.0.0.1",
        "VLLM_ENABLE_V1_MULTIPROCESSING": "1",
        "VLLM_NO_USAGE_STATS": "1",
        "HF_HUB_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "DO_NOT_TRACK": "1",
    }
    return env, cmd, a.dry_run


def main():
    env, cmd, dry_run = command(sys.argv[1:])
    if dry_run:
        print(shlex.join([f"{k}={v}" for k, v in env.items()] + cmd))
        return
    if not importlib.metadata.entry_points(group="vllm.general_plugins", name="kuda"):
        raise SystemExit("Install kuda-volta in the vLLM CPU environment first")
    os.execve(cmd[0], cmd, {**os.environ, **env})


if __name__ == "__main__":
    main()
