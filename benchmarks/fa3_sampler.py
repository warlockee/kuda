"""Control decision placement and free-running generation for the Qwen3 FA3 experiment.

The backend sampler runs in the pinned C++ runner, with no Python search
paths, KUDA environment, or LD_PRELOAD. Each invocation uses a fresh HOME.
"""

import argparse
import json
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer

from kuda.generate import encode
from kuda.model import Decoder

if __package__:
    from . import fa3_baseline as base
    from . import fa3_models as models
    from . import fa3_replay as replay
    from ._records import write_record
    from .fixture import make
else:
    import fa3_baseline as base
    import fa3_models as models
    import fa3_replay as replay
    from _records import write_record
    from fixture import make

QUESTION = (
    "Return one JSON array containing the integers 1 through 24 in ascending order. "
    "Do not include Markdown or any other text."
)
LIMIT = 96


def run_backend(args, model, numbers, length, stop, libraries):
    generate = stop is not None
    values = [LIMIT, *stop, *numbers] if generate else numbers
    temp = base.cool(args.smi_index)
    with tempfile.TemporaryDirectory() as tmp:
        env = {
            k: os.environ[k]
            for k in ("CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER")
            if k in os.environ
        }
        env.update(PATH="/usr/bin:/bin", LANG="C.UTF-8", HOME=tmp, TMPDIR=tmp)
        if args.library_dir:
            env["LD_LIBRARY_PATH"] = os.pathsep.join(str(p.resolve()) for p in args.library_dir)
        runner = args.runner.resolve()
        info = subprocess.check_output(["ldd", runner], env=env, text=True)
        matches = re.findall(r"(lib(?:llama|ggml)[^ ]*) => (.+?) \(0x[0-9a-f]+\)", info)
        if (
            "not found" in info
            or any(x in info for x in ("libkuda", "libtorch", "libpython"))
            or {name: models.digest(Path(path)) for name, path in matches} != libraries
        ):
            raise ValueError("Use the same standalone llama.cpp build for both sampling controls")
        source = Path(tmp) / "input.ids"
        source.write_text(" ".join(map(str, values)) + "\n")
        cmd = [
            runner,
            model.resolve(),
            source,
            str(length),
            "4",
            "2",
            "--generate" if generate else "--backend-greedy",
        ]
        result = subprocess.run(
            cmd, env=env, text=True, capture_output=True, timeout=180, check=False
        )
        log = result.stderr
        if (
            result.returncode
            or "offloaded 37/37 layers to GPU" not in log
            or "using device CUDA0 " not in log
            or not re.search(r"flash_attn\s*= enabled", log)
            or "NVIDIA TITAN V" not in log
        ):
            raise RuntimeError("Expected full TITAN V offload and Flash Attention\n" + log[-1400:])
    return temp, [json.loads(line) for line in result.stdout.splitlines()]


def control(args, model, ids, length, stop, libraries):
    row = {
        "case": length,
        "input_sha256": replay.sha(replay.raw(torch.tensor(ids, dtype=torch.long))),
        "start_c": [],
        "ms": [],
    }
    for _ in range(3):
        temp, trials = run_backend(args, model, ids, length, stop, libraries)
        row["start_c"].append(temp)
        if [r["iteration"] for r in trials] != list(range(-2, 4)):
            raise ValueError("Incomplete sampler trial")
        for trial in trials:
            tokens = trial["top1"]
            if tokens != row.setdefault("top1", tokens):
                raise ValueError("Changed greedy decisions")
            if stop is None:
                if len(tokens) != models.DECODE + 1:
                    raise ValueError("Missing teacher-forced decisions")
            elif not 2 <= len(tokens) <= LIMIT or (len(tokens) != LIMIT and tokens[-1] not in stop):
                raise ValueError("Generation stopped early")
            if trial["iteration"] >= 0:
                a, b = trial["first_ms"], trial["decode_ms"]
                row["ms"].append([a, b, a + b])
    print("llama.cpp", "free" if stop else length, len(row["ms"]), "trials", flush=True)
    return row


def valid(text):
    try:
        obj = json.loads(text)
        return obj == list(range(1, 25)) and all(type(x) is int for x in obj)
    except ValueError:
        return False


def generate(args, path, tok, libraries):
    ids = encode(tok, QUESTION)
    stop = [tok.token_to_id(s) for s in ("<|im_end|>", "<|endoftext|>")]
    other = control(args, path, ids, len(ids), stop, libraries)
    model = Decoder.load(path, device="cuda:0")
    prompt = torch.tensor([ids], device="cuda", dtype=torch.long)
    sessions = [
        model.session(len(ids) + LIMIT - 1, graph=True, prefill_graph=True, fa3=flag)
        for flag in (False, True)
    ]

    def once(j):
        ctx = sessions[j]
        a = time.perf_counter_ns()
        token = ctx.prefill(prompt).argmax(-1)
        chosen = [token.item()]
        b = time.perf_counter_ns()
        while chosen[-1] not in stop and len(chosen) < LIMIT:
            token = ctx.step(token, copy=False).argmax(-1)
            chosen.append(token.item())
        c = time.perf_counter_ns()
        return [(b - a) / 1e6, (c - b) / 1e6, (c - a) / 1e6], chosen

    timings, outputs = models.paired(once, args)
    timings["ms"]["llama"] = other["ms"]
    outputs["llama"] = other["top1"]
    # Only suppress the final stop token. Retain any other special tokens.
    strings = {
        k: tok.decode(v[:-1] if v[-1] in stop else v, skip_special_tokens=False)
        for k, v in outputs.items()
    }
    return {
        "question": QUESTION,
        "input_sha256": other["input_sha256"],
        "prompt_ids": ids,
        "stop": stop,
        "limit": LIMIT,
        "llama_start_c": other["start_c"],
        "prefill_graphs": [s.prefill_graph.captures for s in sessions],
        "ids": outputs,
        "text": strings,
        "valid": {k: valid(v) for k, v in strings.items()},
        **timings,
    }


@torch.inference_mode()
def main(args):
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name() != "NVIDIA TITAN V":
        raise ValueError("Select the TITAN V alone")
    root = args.root / "models"
    path = root / "Qwen3-8B-GGUF" / models.FILES[args.workload]
    tokenizer = root / "Qwen3-8B/tokenizer.json"
    tok = Tokenizer.from_file(str(tokenizer))
    record = {
        **base.provenance(args.llama_source, args.runner),
        "sm": 70,
        "device": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "suite_sha256": models.digest(Path(__file__)),
        "images": replay.images(),
        "weights_sha256": models.digest(path),
        "tokenizer_sha256": models.digest(tokenizer),
        "workload": args.workload,
        "sampler": "llama_sampler_init_greedy",
    }
    libraries = record["libraries"]
    record["results"] = [
        control(args, path, make(tokenizer, n + models.DECODE), n, None, libraries)
        for n in (128, 1024, 2048)
    ]
    record["generation"] = generate(args, path, tok, libraries)
    print("JSON check", record["generation"]["valid"], flush=True)
    write_record(args.output, record)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("workload", choices=tuple(models.FILES))
    p.add_argument("llama_source", type=Path)
    p.add_argument("runner", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--smi-index", required=True, type=int)
    p.add_argument("--library-dir", action="append", type=Path, default=[])
    p.set_defaults(rounds=12)
    main(p.parse_args())
