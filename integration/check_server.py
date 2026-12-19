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


def chat(port, stream):
    payload = {
        "model": NAME,
        "temperature": 0,
        "stream": stream,
        "chat_template_kwargs": {"enable_thinking": False},
        "max_tokens": 16,
        "messages": [
            {"role": "user", "content": "What is the capital of France? Reply with one word."}
        ],
    }
    with request(port, "chat/completions", payload) as response:
        if stream:
            parts = []
            for raw in response:
                line = raw.decode().strip()
                if line == "data: [DONE]":
                    break
                if line.startswith("data: "):
                    item = json.loads(line[6:])
                    if item["choices"]:
                        parts.append(item["choices"][0]["delta"].get("content") or "")
            else:
                raise ValueError("Missing SSE completion marker")
            content = "".join(parts)
        else:
            result = json.load(response)
            if result["usage"]["completion_tokens"] <= 0:
                raise ValueError("Empty completion")
            content = result["choices"][0]["message"]["content"]
    if "paris" not in content.casefold():
        raise ValueError(f"Unexpected answer {content!r}")
    return content


def check(port, process, timeout):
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
        "256",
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
        cmd.extend(["--prefix-cache", "--chunk", "32"])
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
                answers = check(port, proc, args.timeout)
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
                expected.append("HIP warmup complete, synchronized steps=4")
            if quant:
                expected.append(quant + " projection executed")
            for item in expected:
                if "KUDA " + item not in trace:
                    raise RuntimeError("Missing backend trace " + item)
            print("Worker path verified", expected)
            if args.report:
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
                print("KUDA_HTTP " + json.dumps(stats), flush=True)
        except BaseException:
            log.seek(0)
            print(log.read()[-4000:], file=sys.stderr)
            raise


if __name__ == "__main__":
    main()
