"""Launch a local Qwen server, check the OpenAI API concurrently, then stop it."""

import argparse
import json
import os
import re
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

NAME = "kuda-acceptance"


def request(port, path, payload=None):
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/{path}",
        data=json.dumps(payload).encode() if payload is not None else None,
        headers={"Content-Type": "application/json"},
    )
    return urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=90)


def chat(port, stream, *, prompt=None, usage=None):
    payload = {
        "model": NAME,
        "temperature": 0,
        "stream": stream,
        "chat_template_kwargs": {"enable_thinking": False},
        "max_tokens": 16,
        "messages": [
            {
                "role": "user",
                "content": prompt or "What is the capital of France? Reply with one word.",
            }
        ],
    }
    if usage is not None:
        payload["stream_options"] = {"include_usage": True}
        payload["max_tokens"] = 192
    initial = len(usage) if usage is not None else 0
    with request(port, "chat/completions", payload) as response:
        if stream:
            parts = []
            for raw in response:
                line = raw.decode().strip()
                if line == "data: [DONE]":
                    break
                if line.startswith("data: "):
                    item = json.loads(line[6:])
                    if usage is not None and item.get("usage"):
                        usage.append(
                            {
                                k: item["usage"][k]
                                for k in ("prompt_tokens", "completion_tokens", "total_tokens")
                            }
                        )
                    if item["choices"]:
                        parts.append(item["choices"][0]["delta"].get("content") or "")
            else:
                raise ValueError("Missing SSE completion marker")
            if usage is not None and len(usage) != initial + 1:
                raise ValueError("Expected one usage record per stream")
            content = "".join(parts)
        else:
            result = json.load(response)
            if result["usage"]["completion_tokens"] <= 0:
                raise ValueError("Empty completion")
            content = result["choices"][0]["message"]["content"]
    if prompt is None and "paris" not in content.casefold():
        raise ValueError(f"Unexpected answer {content!r}")
    return content


def check(port, process, timeout, archive=None):
    deadline = time.monotonic() + timeout
    while process.poll() is None:
        if time.monotonic() >= deadline:
            raise TimeoutError("Server did not become ready")
        try:
            with request(port, "models") as response:
                models = json.load(response)["data"]
            if not any(m["id"] == NAME for m in models):
                raise ValueError("The test server did not advertise its model")
            break
        except urllib.error.URLError:
            try:
                process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                pass
    else:
        raise RuntimeError(f"vLLM exited during startup ({process.returncode})")
    if archive is not None:
        from benchmarks.rocm_context import chat_bodies

        texts = chat_bodies()
        return [chat(port, True, prompt=texts[i], usage=archive["usage"]) for i in archive["order"]]
    with ThreadPoolExecutor(max_workers=4) as pool:
        answers = list(pool.map(lambda stream: chat(port, stream), [False, True, True, False]))
    print("OpenAI chat and SSE", answers, flush=True)
    return answers


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--tokenizer", type=Path, help="Supply a local tokenizer for KUDA GGUF")
    p.add_argument("--report", action="store_true", help="Print JSON evidence after verification")
    p.add_argument("--prefix-cache", action="store_true")
    p.add_argument("--fa3", action="store_true", help="Require a KUDA FA3 paged decode trace")
    p.add_argument("--sync-warmup", action="store_true", help="Require guarded HIP startup")
    p.add_argument("--rocm", action="store_true", help="Require native HIP worker traces")
    p.add_argument("--archive-8k", action="store_true", help="Stream the long Q4 edit and replay")
    p.add_argument("--short-decode", action="store_true", help="Verify the short HIP FA3 read")
    p.add_argument("--kv-mib", type=int, help="Limit the vLLM KV pool to this many MiB")
    p.add_argument("--timeout", type=int, default=360)
    p.add_argument("--memory", type=float, default=0.80)
    p.add_argument("--eager", action="store_true")
    p.add_argument("--dtype", choices=["half", "bfloat16"], default="half")
    args = p.parse_args()
    if args.sync_warmup and (not args.rocm or args.eager):
        p.error("Use --sync-warmup with --rocm and graph execution")
    if args.short_decode and not (args.rocm and args.fa3):
        p.error("Use --short-decode with --rocm and --fa3")
    if args.model.is_file() and args.model.suffix.lower() == ".gguf":
        if not args.tokenizer or not args.tokenizer.is_dir():
            p.error("A GGUF needs a local --tokenizer directory")
        quant = "GGUF"
    else:
        if args.tokenizer:
            p.error("Use --tokenizer only with GGUF")
        cfg = json.loads((args.model / "config.json").read_text())
        quant = (cfg.get("quantization_config") or {}).get("quant_method")
    archive = None
    if args.archive_8k:
        if not (
            args.rocm
            and args.fa3
            and args.sync_warmup
            and args.prefix_cache
            and args.dtype == "half"
            and args.kv_mib == 2048
            and args.tokenizer
            and not args.short_decode
            and quant == "GGUF"
        ):
            p.error(
                "The Q4 archive needs HIP FA3, guarded startup, FP16 and a 2048 MiB prefix cache"
            )
        from benchmarks import rocm_context

        archive = rocm_context.prepare_chat(args.model, args.tokenizer)
    context, chunk = (8192, 512) if archive is not None else (256, 32)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    cmd = [
        sys.executable,
        "-m",
        "kuda.serve",
        str(args.model),
        "--trace",
        "--name",
        NAME,
        "--context",
        str(context),
        "--dtype",
        args.dtype,
        "--port",
        str(port),
        "--memory",
        str(args.memory),
    ]
    if args.tokenizer:
        cmd.extend(["--tokenizer", str(args.tokenizer), "--gguf-projections"])
    if args.prefix_cache:
        cmd.extend(["--prefix-cache", "--chunk", str(chunk)])
    if args.eager:
        cmd.append("--eager")
    if args.fa3:
        cmd.append("--fa3")
    if args.short_decode:
        cmd.append("--short-decode")
    if args.sync_warmup:
        cmd.append("--sync-warmup")
    if args.kv_mib is not None:
        cmd.extend(["--kv-mib", str(args.kv_mib)])
    with tempfile.TemporaryFile(mode="w+t") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            try:
                answers = check(port, proc, args.timeout, archive)
            finally:
                if proc.poll() is None:
                    proc.send_signal(signal.SIGINT)
                    try:
                        proc.wait(timeout=35)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid, signal.SIGTERM)
                        proc.wait(timeout=15)
            log.seek(0)
            trace = log.read()
            decode = "paged_fa3_decode" if args.fa3 else "paged_decode"
            expected = ["paged_prefill executed", f"{decode} executed"]
            if args.rocm:
                expected = ["paged_hip_fa3_prefill executed", "paged_hip_fa3_decode executed"]
            if args.short_decode:
                expected.append("paged_hip_fa3_short executed")
            if args.sync_warmup:
                steps = re.findall(r"KUDA HIP warmup complete, synchronized steps=(\d+)", trace)
                if steps != ["4"]:
                    raise RuntimeError(f"Unexpected HIP warmup steps {steps}")
                expected.append("HIP warmup complete, synchronized steps=4")
            if quant:
                expected.append(quant + " projection executed")
            for item in expected:
                if "KUDA " + item not in trace:
                    raise RuntimeError("Missing backend trace " + item)
            print("Worker path verified", expected)
            if args.report or archive is not None:
                formats = re.findall(r"KUDA GGUF projection executed, formats=\(([\d, ]+)\)", trace)
                stats = {
                    "answers": answers,
                    "stream": [False, True, True, False],
                    "traces": expected,
                    "projections": sorted(
                        {tuple(int(n) for n in group.split(",") if n.strip()) for group in formats}
                    ),
                    "prefix_cache": args.prefix_cache,
                    "eager": args.eager,
                    "dtype": args.dtype,
                }
                if archive is not None:
                    stats.update(
                        archive=archive,
                        context=context,
                        chunk=chunk,
                        kv_mib=args.kv_mib,
                        stream=[True] * len(answers),
                    )
                    print("Long streaming check", rocm_context.verify_chat(stats), flush=True)
                if args.report:
                    print("KUDA_HTTP " + json.dumps(stats), flush=True)
        except BaseException:
            log.seek(0)
            print(log.read()[-4000:], file=sys.stderr)
            raise


if __name__ == "__main__":
    main()
