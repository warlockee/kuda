"""Use the same Qwen fixture with llama.cpp, then compare semantic routing.

A single visible GPU is required. Build the existing llama_runner.cpp harness
against the pinned checkout first. Only use local, trusted binaries. Model
loading and tokenization stay outside the timers.
"""

import argparse
import json
import re
import subprocess
import tempfile
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer

from kuda.model import Decoder
from kuda.routing import LABELS, choices, prompt_ids

if __package__:
    from . import fa3_models as models
    from . import fa3_replay as replay
    from ._records import write_record
    from .fixture import make
else:
    import fa3_models as models
    import fa3_replay as replay
    from _records import write_record
    from fixture import make


PIN = "f48d38cc2985ac28cab5e6414623ddaedcee496d"
HERE = Path(__file__).resolve().parent


def provenance(source, runner):
    def git(*args):
        return subprocess.check_output(["git", "-C", source, *args], text=True).strip()

    if git("rev-parse", "HEAD") != PIN or git("status", "--porcelain", "--untracked-files=no"):
        raise ValueError("Use the unmodified llama.cpp revision " + PIN)
    links = subprocess.check_output(["ldd", runner], text=True)
    libs = {}
    for lib, path in re.findall(r"(lib(?:llama|ggml)[^ ]*) => (.+?) \(0x[0-9a-f]+\)", links):
        libs[lib] = models.digest(Path(path))
    if not all(
        any(lib.startswith(prefix) for lib in libs) for prefix in ("libllama", "libggml-cuda")
    ):
        raise ValueError("Check the llama.cpp CUDA build and shared library search path")
    return {
        "llama_cpp": PIN,
        "libraries": libs,
        "runner_sha256": models.digest(runner),
        "source_sha256": models.digest(HERE / "llama_runner.cpp"),
    }


def cool(index):
    if index is None:
        return None
    deadline = time.monotonic() + 120
    while True:
        start = models.temperature(index)
        if start < 68:
            return start
        if time.monotonic() > deadline:
            raise TimeoutError("GPU did not cool between llama.cpp sessions")
        time.sleep(2)


def llama(args, path, text, prompt, reps, warmup, routes=False):
    with tempfile.TemporaryDirectory() as tmp:
        data = Path(tmp) / "input.ids"
        data.write_text(text)
        cmd = [args.runner, path, data, str(prompt), str(reps), str(warmup)]
        if routes:
            cmd.append("--routes")
        temp = cool(args.smi_index)
        result = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=180)
    if (
        result.returncode
        or "offloaded 37/37 layers to GPU" not in result.stderr
        or not re.search(r"flash_attn\s*= enabled", result.stderr)
    ):
        raise RuntimeError("Expected 37 GPU layers and Flash Attention\n" + result.stderr[-1600:])
    return temp, [json.loads(row) for row in result.stdout.splitlines()]


def score(args, path, tokenizer, length):
    ids = make(tokenizer, length + models.DECODE)
    text = " ".join(map(str, ids)) + "\n"
    out = {
        "case": length,
        "input_sha256": replay.sha(replay.raw(torch.tensor(ids, dtype=torch.long))),
        "start_c": [],
        "ms": [],
    }
    for _ in range(3):
        temp, rows = llama(args, path, text, length, 4, 2)
        if [r["iteration"] for r in rows] != list(range(-2, 4)):
            raise ValueError("Incomplete llama.cpp fixture")
        out["start_c"].append(temp)
        for r in rows:
            if len(r["top1"]) != 65 or r["top1"] != out.setdefault("top1", r["top1"]):
                raise ValueError("Changed predictions on identical prefixes")
            if r["iteration"] >= 0:
                a, b = r["first_ms"], r["decode_ms"]
                out["ms"].append([a, b, a + b])
    print("llama.cpp", length, len(out["ms"]), "trials", flush=True)
    return out


def routing_inputs(args, path, tok, kind):
    fixture = HERE / "fixtures" / f"route-{kind}.jsonl"
    rows = [json.loads(line) for line in fixture.read_text().splitlines()]
    targets = [LABELS.index(row["label"]) for row in rows]
    prompts = [prompt_ids(tok, row["text"], semantic=True) for row in rows]
    keys = choices(tok, semantic=True)
    header = " ".join(map(str, keys)) + "\n"
    lines = [str(len(p)) + " " + " ".join(map(str, p)) + "\n" for p in prompts]
    route = {
        "set": kind,
        "fixture_sha256": models.digest(fixture),
        "targets": targets,
        "keys": keys,
        "tokens": [len(p) for p in prompts],
        "prompt_sha256": replay.sha((header + "".join(lines)).encode()),
        "selected": {},
        "ms": {},
        "llama_start_c": [],
    }
    labels, ms = [], [[], []]
    for first in range(0, len(lines), 18):
        text = header + "".join(lines[first : first + 18])
        temp, records = llama(args, path, text, 1, 2, 1, routes=True)
        route["llama_start_c"].append(temp)
        if len(records) != 54:
            raise ValueError("Expected a warmup and two passes over 18 requests")
        for i, r in enumerate(records):
            iteration, row = divmod(i, 18)
            if (r["iteration"], r["query"]) != (iteration - 1, row):
                raise ValueError("Unexpected route order")
            if not iteration:
                labels.append(r["label"])
            else:
                if labels[first + row] != r["label"]:
                    raise ValueError("Unstable llama.cpp classification")
                ms[iteration - 1].append(r["ms"])
    route["selected"]["llama"] = labels
    route["ms"]["llama"] = ms
    return route, prompts


def route_kuda(args, sessions, route, prompts):
    indices = torch.tensor(route["keys"], device="cuda")
    methods = models.MODES
    labels, timing = route["selected"], route["ms"]
    for name in methods:
        labels[name] = []
        timing[name] = [[], []]
    for it in (-1, 0, 1):
        for i, prompt in enumerate(prompts):
            if i % 6 == 0:
                models.temperature(args.smi_index)
            for name in methods if (i + it) % 2 == 0 else reversed(methods):
                session = sessions[name]
                torch.cuda.synchronize()
                t = time.perf_counter_ns()
                logits = session.prefill(torch.tensor([prompt], device="cuda"))
                selected = logits[0].index_select(0, indices)
                label = selected.argmax().item()
                elapsed = (time.perf_counter_ns() - t) / 1e6
                if not selected.isfinite().all():
                    raise ValueError("Nonfinite route logits")
                if it < 0:
                    labels[name].append(label)
                else:
                    if labels[name][i] != label:
                        raise ValueError("Unstable KUDA classification")
                    timing[name][it].append(round(elapsed, 5))
    route["correct"] = {
        k: sum(x == y for x, y in zip(v, route["targets"], strict=True)) for k, v in labels.items()
    }
    print(route["set"], route["correct"], "of", len(prompts), flush=True)


@torch.inference_mode()
def main(args):
    if torch.cuda.device_count() != 1:
        raise ValueError("Expose one GPU")
    root = args.root / "models"
    path = root / "Qwen3-8B-GGUF" / models.FILES[args.workload]
    tokenizer = root / "Qwen3-8B/tokenizer.json"
    tok = Tokenizer.from_file(str(tokenizer))
    out = {
        **provenance(args.llama_source, args.runner),
        "device": torch.cuda.get_device_name(),
        "sm": int("".join(map(str, torch.cuda.get_device_capability()))),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "images": replay.images(),
        "suite_sha256": models.digest(Path(__file__)),
        "weights_sha256": models.digest(path),
        "tokenizer_sha256": models.digest(tokenizer),
        "workload": args.workload,
        "results": [score(args, path, tokenizer, length) for length in (128, 1024, 2048)],
    }
    routes = [routing_inputs(args, path, tok, kind) for kind in ("mixed", "challenge")]
    model = Decoder.load(path, device="cuda:0")
    sessions = {name: model.session(512, graph=False, fa3=name == "fa3") for name in models.MODES}
    out["routing"] = []
    for route, prompts in routes:
        route_kuda(args, sessions, route, prompts)
        out["routing"].append(route)
    write_record(args.output, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("workload", choices=tuple(models.FILES))
    p.add_argument("llama_source", type=Path)
    p.add_argument("runner", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--smi-index", type=int, help="Physical index for optional cooldowns")
    main(p.parse_args())
