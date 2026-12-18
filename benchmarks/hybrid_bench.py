"""Batch-one Qwen3.5 text comparison, one fresh process per engine.

Use --llama-runner to run the unmodified llama.cpp library through the
repository's C++ harness. Omit this option for KUDA. No network calls.
"""

import argparse
import hashlib
import json
import os
import re
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

from _records import write_record
from fixture import make


def digest(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        while block := f.read(4 * 1024 * 1024):
            h.update(block)
    return h.hexdigest()


def llama(args, prompt, ids, *, route_fixture=None):
    """Run in a clean environment with no Python, preload or KUDA configuration."""
    with tempfile.TemporaryDirectory() as tmp:
        fixture = Path(tmp) / "input.txt"
        if route_fixture is None:
            values = ids if not args.generate else [args.steps + 1, 248046, 248044, *ids]
            fixture.write_text(" ".join(map(str, values)) + "\n")
        else:
            fixture.write_text(route_fixture)
        env = {
            k: os.environ[k]
            for k in ["CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER"]
            if k in os.environ
        }
        env.update(PATH="/usr/bin:/bin", LANG="C.UTF-8", HOME=tmp, TMPDIR=tmp)
        dirs = [str(p.resolve()) for p in args.library_dir]
        if dirs:
            env["LD_LIBRARY_PATH"] = os.pathsep.join(dirs)
        runner = str(args.llama_runner.resolve())
        libs = subprocess.check_output(["ldd", runner], text=True, env=env)
        names = [s.split(" =>")[0].strip() for s in libs.splitlines() if " => " in s]
        if (
            "not found" in libs
            or not any(x.startswith("libggml-cuda") for x in names)
            or any(x.startswith(("libtorch", "libkuda", "libpython")) for x in names)
        ):
            raise RuntimeError("Use a dynamically linked, standalone CUDA llama.cpp build")
        cmd = [
            runner,
            str(args.model.resolve()),
            str(fixture),
            str(prompt),
            str(args.reps),
            str(args.warmup),
        ]
        if route_fixture is None:
            cmd.append("--generate" if args.generate else "--backend-greedy")
        proc = subprocess.run(cmd, text=True, capture_output=True, env=env, check=False)
        if proc.returncode:
            raise RuntimeError(proc.stderr[-1800:])
        gpu = re.search(r"Device 0: (.+?), compute capability (\d+)\.(\d+)", proc.stderr)
        layers = re.search(r"offloaded (\d+)/(\d+) layers to GPU", proc.stderr)
        if (
            not gpu
            or not layers
            or layers[1] != layers[2]
            or not re.search(r"using device CUDA0 ", proc.stderr)
        ):
            raise RuntimeError("GPU identity or full layer offload not confirmed")
        return {
            "name": "llama.cpp",
            "device": gpu[1],
            "sm": int(gpu[2] + gpu[3]),
            "offloaded": int(layers[1]),
            "libraries": sorted(names),
            "build": args.llama_commit,
            "runner_sha256": digest(Path(runner)),
        }, [json.loads(s) for s in proc.stdout.splitlines() if s.strip()]


def device_code(sm, adaptive, tiled=False):
    from kuda._paths import target

    manifest = {}
    compilers = set()
    modules = ["gguf", "quant", "fusion", "prefill", "hybrid"]
    if adaptive:
        modules.extend(["hybrid_split", "hybrid_mm"])
    if tiled:
        modules.append("router_mm")
    for name in modules:
        path = target(name, sm)
        info = json.loads(path.with_suffix(".json").read_text())
        if info["arch"] != sm or digest(path) != info["sha256"]:
            raise ValueError(f"Stale image for {name}")
        manifest[name] = info["sha256"]
        compilers.add(info["compiler"])
    if len(compilers) != 1:
        raise ValueError("Build all required modules with one compiler")
    return manifest, compilers.pop()


def local(args, prompt, ids):
    import torch

    from kuda._driver import capability
    from kuda.qwen35 import Qwen35

    with torch.inference_mode():
        sm = capability("cuda:0")
        manifest, compiler = device_code(sm, args.adaptive)
        model = Qwen35(args.model)
        cap = ((prompt + args.steps + 255) // 256) * 256
        session = model.session(capacity=cap, graph=True, adaptive=args.adaptive)
        tokens = torch.tensor(ids, device=model.device, dtype=torch.int32)
        first = tokens[:prompt]
        tail = list(tokens[prompt:].unbind())
        rows = []
        for i in range(-args.warmup, args.reps):
            predicted = []
            torch.cuda.synchronize()
            t = time.perf_counter()
            current = session.prefill(first).argmax().item()
            u = time.perf_counter()
            predicted.append(current)
            for j in range(args.steps):
                if args.generate and current in (248046, 248044):
                    break
                token = current if args.generate else tail[j]
                current = session.step(token, copy=False).argmax().item()
                predicted.append(current)
            v = time.perf_counter()
            rows.append(
                {
                    "iteration": i,
                    "first_ms": 1000 * (u - t),
                    "decode_ms": 1000 * (v - u),
                    "top1": predicted,
                }
            )
        return {
            "name": "kuda",
            "device": torch.cuda.get_device_name(0),
            "sm": sm,
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
            "compiler": compiler,
            "cubins": manifest,
            "adaptive": args.adaptive,
            "peak_torch_bytes": torch.cuda.max_memory_allocated(),
        }, rows


def calculate(rows):
    measured = [r for r in rows if r["iteration"] >= 0]

    def med(key):
        return statistics.median(r[key] for r in measured)

    return {
        "first_ms": med("first_ms"),
        "decode_ms": med("decode_ms"),
        "tokens_s": statistics.median(
            1000 * (len(r["top1"]) - 1) / r["decode_ms"] for r in measured
        ),
        "total_ms": statistics.median(r["first_ms"] + r["decode_ms"] for r in measured),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("tokenizer", type=Path, help="Matching tokenizer.json")
    p.add_argument("output", type=Path)
    p.add_argument("--prompt", type=int, default=128)
    p.add_argument("--steps", type=int, default=64, help="Decode calls after the first decision")
    p.add_argument("--reps", type=int, default=9)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--generate", action="store_true", help="Greedy Python task, allow early EOS")
    p.add_argument("--adaptive", action="store_true", help="KUDA split decode and long-prompt GEMM")
    p.add_argument("--llama-runner", type=Path)
    p.add_argument("--llama-commit", help="SHA of the llama.cpp checkout used for this runner")
    p.add_argument("--library-dir", type=Path, action="append", default=[])
    args = p.parse_args()
    if args.llama_runner and args.adaptive:
        p.error("--adaptive is a KUDA-only option")
    if args.llama_runner and not re.fullmatch(r"[0-9a-f]{40}", args.llama_commit or ""):
        p.error("Record the full llama.cpp commit")
    if args.output.exists():
        p.error("Use a new output path")
    if args.reps < 1 or args.warmup < 0 or not 1 <= args.steps <= 2047:
        p.error("Invalid repetition or decode count")
    prompt = args.prompt
    if args.generate:
        from tokenizers import Tokenizer

        text = (
            "<|im_start|>user\nWrite a Python function to square an integer. "
            "Return only the code.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
        ids = Tokenizer.from_file(str(args.tokenizer)).encode(text, add_special_tokens=False).ids
        prompt = len(ids)
    else:
        if not 1 <= prompt <= 4096 - args.steps:
            p.error("Invalid prompt length")
        ids = make(args.tokenizer, prompt + args.steps)
    sha = digest(args.model)
    engine, rows = (llama if args.llama_runner else local)(args, prompt, ids)
    if [r["iteration"] for r in rows] != list(range(-args.warmup, args.reps)):
        raise ValueError("Incomplete trial")
    if any(
        (not args.generate and len(r["top1"]) != args.steps + 1)
        or r["first_ms"] <= 0
        or r["decode_ms"] <= 0
        for r in rows
    ):
        raise ValueError("Check trial output")
    result = {
        "model": args.model.name,
        "model_sha256": sha,
        "tokenizer_sha256": digest(args.tokenizer),
        "fixture_sha256": hashlib.sha256((" ".join(map(str, ids)) + "\n").encode()).hexdigest(),
        "protocol": "greedy" if args.generate else "fixed",
        "prompt": prompt,
        "steps": args.steps,
        "reps": args.reps,
        "warmup": args.warmup,
        "engine": engine,
        "trials": rows,
        "median": calculate(rows),
    }
    write_record(args.output, result)
    print(engine["name"], engine["device"], result["protocol"], result["median"], flush=True)


if __name__ == "__main__":
    main()
