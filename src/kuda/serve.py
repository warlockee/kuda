"""Serve local weights on loopback using the installed vLLM V1 engine and KUDA."""

import argparse
import importlib.metadata
import json
import os
import re
import shlex
import sys
from pathlib import Path

WARMUP_WORKER = "kuda._rocm_worker.WarmupWorker"


def decode_graph_config():
    """vLLM 0.35 separates uniform decode request counts from prefill sizes."""
    try:
        version = importlib.metadata.version("vllm")
    except importlib.metadata.PackageNotFoundError:
        version = ""
    match = re.match(r"^(\d+)\.(\d+)", version)
    split = match and tuple(map(int, match.groups())) >= (0, 35)
    key = "decode_cudagraph_capture_request_sizes" if split else "cudagraph_capture_sizes"
    return {"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY", key: [1, 2, 3, 4]}


def command(argv):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path, help="Local Hugging Face directory or rank-normalized GGUF")
    p.add_argument("--tokenizer", type=Path, help="Matching local tokenizer directory for GGUF")
    p.add_argument(
        "--gguf-projections",
        action="store_true",
        help="Use KUDA to repack and multiply dense Qwen2/2.5 or Qwen3 GGUF projections",
    )
    p.add_argument(
        "--engine-projections",
        action="store_true",
        help="Keep the engine's AWQ or GPTQ projections and use KUDA attention",
    )
    p.add_argument("--name", default="kuda")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--memory", type=float, default=0.80, help="Fraction of device memory")
    p.add_argument(
        "--kv-mib",
        type=int,
        help="Explicit KV cache budget per GPU in MiB. Overrides automatic KV sizing.",
    )
    p.add_argument("--context", type=int, default=2048)
    p.add_argument("--prefix-cache", action="store_true", help="Reuse identical prompt pages")
    p.add_argument(
        "--chunk",
        type=int,
        default=512,
        help="Prefill token budget per scheduler step, capped at the context size",
    )
    p.add_argument("--dtype", choices=("half", "bfloat16"), default="half")
    p.add_argument("--eager", action="store_true", help="Disable CUDA graph replay")
    p.add_argument(
        "--sync-warmup",
        action="store_true",
        help="Wait for each synthetic vLLM 0.35.0 sampling step during HIP graph startup",
    )
    p.add_argument("--trace", action="store_true", help="Log first kernel use per worker")
    p.add_argument(
        "--short-decode", action="store_true", help="Single-pass HIP FA3 reads up to 2048 tokens"
    )
    p.add_argument(
        "--fa3", action="store_true", help="Use KUDA FA3 for short paged decode at width 64 or 128"
    )
    p.add_argument("--dry-run", action="store_true", help="Print the command without running it")
    a = p.parse_args(argv)
    if a.short_decode:
        import torch

        if not torch.version.hip or not a.fa3:
            p.error("--short-decode needs --fa3 on the HIP backend")
    model = a.model.expanduser().resolve()
    if (
        not 1 <= a.port <= 65535
        or not 0 < a.memory < 1
        or (a.kv_mib is not None and a.kv_mib < 1)
        or a.context < 16
        or a.chunk < 4
        or not a.name.strip()
        or a.name.startswith("-")
    ):
        p.error(
            "Check the port, memory fraction, KV budget, model name, context and chunk size (>= 4)"
        )
    if a.gguf_projections and (not model.is_file() or model.suffix.lower() != ".gguf"):
        p.error("KUDA GGUF projections need a local Qwen2/2.5 or Qwen3 GGUF")
    hip_gguf = False
    extra = []
    method = None
    if model.is_file() and model.suffix.lower() == ".gguf":
        if not a.tokenizer or not a.tokenizer.expanduser().is_dir():
            p.error("A GGUF needs --tokenizer pointing to its local Hugging Face directory")
        extra = ["--tokenizer", str(a.tokenizer.expanduser().resolve())]
        if a.gguf_projections:
            import torch

            from .vllm_plugin import gguf_model_class

            hip_gguf = bool(torch.version.hip)
            if a.dtype == "bfloat16" and not hip_gguf:
                p.error("KUDA BF16 GGUF projections require Q4_K or Q6_K on gfx1102")

            try:
                name = gguf_model_class(model)
            except ValueError as exc:
                p.error(str(exc))
            extra.extend(["--hf-overrides", json.dumps({"architectures": [name]})])
    elif model.is_dir() and (model / "config.json").is_file():
        if a.tokenizer:
            p.error("The model directory must include its own tokenizer")
        quant = json.loads((model / "config.json").read_text()).get("quantization_config")
        if quant:
            method = quant.get("quant_method")
            if method not in ("awq", "gptq") or a.dtype != "half":
                p.error("Packed checkpoints require AWQ/GPTQ INT4 and --dtype half")
            if not a.engine_projections:
                extra = ["--quantization", "kuda_" + method]
    else:
        p.error("Expected a local model directory with config.json or a GGUF file")
    if a.engine_projections and method is None:
        p.error("--engine-projections requires a local AWQ or GPTQ directory")
    if a.kv_mib is not None:
        extra.extend(["--kv-cache-memory-bytes", str(a.kv_mib << 20)])
    if a.sync_warmup:
        import torch

        if a.eager or not torch.version.hip:
            p.error("--sync-warmup requires HIP graph startup")
        extra.extend(["--worker-cls", WARMUP_WORKER])
    if a.eager:
        extra.append("--enforce-eager")
    else:
        extra.extend(
            [
                "--compilation-config",
                json.dumps(decode_graph_config(), separators=(",", ":")),
            ]
        )
    env = {
        "KUDA_VLLM": "1",
        "KUDA_VLLM_GGUF": str(int(a.gguf_projections)),
        "KUDA_VLLM_INT4": str(int(method is not None and not a.engine_projections)),
        "KUDA_VLLM_TRACE": str(int(a.trace)),
        "KUDA_VLLM_FA3": str(int(a.fa3)),
        "KUDA_VLLM_SHORT_DECODE": str(int(a.short_decode)),
        "VLLM_HOST_IP": "127.0.0.1",
        "VLLM_NO_USAGE_STATS": "1",
        "VLLM_DO_NOT_TRACK": "1",
        "HF_HUB_OFFLINE": "1",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
    }
    if hip_gguf:
        env["VLLM_GGUF_USE_CUDA"] = "0"
    cmd = [
        sys.executable,
        "-m",
        "vllm.entrypoints.cli.main",
        "serve",
        str(model),
        "--host",
        "127.0.0.1",
        "--port",
        str(a.port),
        "--served-model-name",
        a.name,
        "--dtype",
        a.dtype,
        "--attention-backend",
        "CUSTOM",
        "--max-model-len",
        str(a.context),
        "--max-num-seqs",
        "4",
        "--max-num-batched-tokens",
        str(min(a.chunk, a.context)),
        "--gpu-memory-utilization",
        str(a.memory),
        "--enable-prefix-caching" if a.prefix_cache else "--no-enable-prefix-caching",
        "--enable-chunked-prefill",
        *extra,
    ]
    return env, cmd, a.dry_run


def main():
    env, cmd, dry_run = command(sys.argv[1:])
    if dry_run:
        print(shlex.join([f"{k}={v}" for k, v in env.items()] + cmd))
        return
    if not importlib.metadata.entry_points(group="vllm.general_plugins", name="kuda"):
        raise SystemExit("Install kuda-volta in the vLLM environment before serving")
    plugins = os.environ.get("VLLM_PLUGINS")
    if plugins is not None and "kuda" not in plugins.split(","):
        raise SystemExit("VLLM_PLUGINS must include kuda")
    os.execve(cmd[0], cmd, {**os.environ, **env})


if __name__ == "__main__":
    main()
