"""Route support tickets with identical token IDs and a resident, serial model.

Pass a separate llama_route_prefix.cpp runner for the standalone llama.cpp
process. Both engines either recompute the prompt or reuse the exact same
instruction prefix. Timing includes prefix restoration and host decisions.
"""

import argparse
import hashlib
import re
import time
from pathlib import Path

import torch
from _records import write_record
from _tickets import EXAMPLES
from _tickets import load as load_tickets
from hybrid_bench import device_code, digest, llama
from routes import HELD_OUT, summarize
from tokenizers import Tokenizer

from kuda.routing import LABELS, Qwen35Router, choices, prompt_ids, shared_prefix


@torch.inference_mode()
def run_local(args, tok, prefix, prompts, cases):
    from kuda.qwen35 import Qwen35

    router = Qwen35Router(
        Qwen35(args.model), tok, reuse=args.reuse, graph_tokens=args.graph_tokens, tiled=args.tiled
    )
    if router.prefix != prefix or [router.encode(text) for _, text in cases] != prompts:
        raise ValueError("Model received different token IDs")
    rows = []
    for i in range(-args.warmup, args.reps):
        for j, ids in enumerate(prompts):
            torch.cuda.synchronize()
            start = time.perf_counter()
            scores = router.scores(ids)
            label = scores.argmax().item()
            elapsed = (time.perf_counter() - start) * 1000
            if not scores.isfinite().all().item():
                raise ValueError("Non-finite label scores")
            rows.append({"iteration": i, "query": j, "label": label, "ms": elapsed})
    arch = torch.cuda.get_device_capability()
    cubins, compiler = device_code(arch[0] * 10 + arch[1], True, args.tiled)
    return {
        "name": "kuda",
        "device": torch.cuda.get_device_name(),
        "sm": arch[0] * 10 + arch[1],
        "torch": str(torch.__version__),
        "peak_torch_bytes": torch.cuda.max_memory_allocated(),
        "compiler": compiler,
        "cubins": cubins,
    }, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("output", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--example", choices=EXAMPLES)
    group.add_argument(
        "--private-tickets",
        type=Path,
        help="Local JSONL for pilot.py. Keep all per-ticket results private.",
    )
    parser.add_argument("--reuse", action="store_true")
    parser.add_argument("--graph-tokens", type=int, default=0)
    parser.add_argument(
        "--tiled",
        action="store_true",
        help="Use the extended prefix on both engines and tiled 9B graphs on KUDA",
    )
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--llama-runner", type=Path, help="Executable built with --routes")
    parser.add_argument("--llama-commit")
    parser.add_argument("--library-dir", type=Path, action="append", default=[])
    args = parser.parse_args()
    if args.tiled and (args.graph_tokens or not args.reuse):
        parser.error("Use --tiled only with --reuse, omitting --graph-tokens")
    if args.graph_tokens and (args.llama_runner or not args.reuse):
        parser.error("Set --graph-tokens only on KUDA with --reuse")
    if args.llama_runner and not re.fullmatch(r"[0-9a-f]{40}", args.llama_commit or ""):
        parser.error("Pass the full llama.cpp commit")
    if args.output.exists() or args.reps < 1 or args.warmup < 1:
        parser.error("Use a new output file and positive counts")
    tok = Tokenizer.from_file(str(args.tokenizer))
    prefix = shared_prefix(tok, tiled=args.tiled) if args.reuse else []
    source = EXAMPLES[args.example] if args.example else args.private_tickets
    cases = load_tickets(source) if source else HELD_OUT
    prompts = [prompt_ids(tok, text, semantic=True) for _, text in cases]
    keys = choices(tok, semantic=True)
    if any(p[: len(prefix)] != prefix or not len(prefix) < len(p) <= 512 for p in prompts):
        raise ValueError("Invalid shared prefix or prompt length")
    fixture = " ".join(map(str, keys)) + "\n"
    for ids in prompts:
        fixture += f"{len(ids)} " + " ".join(map(str, ids)) + "\n"
    sha = digest(args.model)
    if args.llama_runner:
        engine, rows = llama(args, len(prefix), [], route_fixture=fixture)
    else:
        engine, rows = run_local(args, tok, prefix, prompts, cases)
    scores = summarize(rows, args.warmup, args.reps, cases)
    if source:
        # Language fields assume exactly 12 English and 12 Chinese public examples.
        del scores["correct_en"], scores["correct_zh"]
    record = {
        "model": args.model.name,
        "model_sha256": sha,
        "tokenizer_sha256": digest(args.tokenizer),
        "fixture_sha256": hashlib.sha256(fixture.encode()).hexdigest(),
        "set": "private" if args.private_tickets else args.example or "held-out",
        "labels": LABELS,
        "targets": [a for a, _ in cases],
        "tokens": list(map(len, prompts)),
        "prefix": len(prefix),
        "warmup": args.warmup,
        "reps": args.reps,
        "engine": engine,
        "scores": scores,
        "graph_tokens": 64 if args.tiled and not args.llama_runner else args.graph_tokens,
    }
    if args.tiled:
        record["buckets"] = [] if args.llama_runner else [32, 48, 64]
    write_record(args.output, record)
    print(
        engine["name"],
        args.model.name,
        "prefix",
        len(prefix),
        "stable",
        scores["stable"],
        "correct",
        scores["correct"],
        "p50",
        scores["median_ms"],
        "p95",
        scores["p95_ms"],
        flush=True,
    )


if __name__ == "__main__":
    main()
