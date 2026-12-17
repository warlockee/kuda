"""Measure real autoregressive generation with device greedy sampling and early stopping."""

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from report import stats

PROMPTS = {
    "list": "List the integers from 1 through 40 in ascending order, one integer per line. "
    "Use decimal digits only, with no heading, commentary or code block.",
    "code": "Write a Python function called latest_by_id(records). Each record is a dictionary "
    "with an id and an updated_at timestamp. Keep the latest record per id. "
    "Skip incomplete records and return a dictionary. Only output the Python code.",
}


def generate_kuda(model, fixture, reps, warmup):
    import torch

    from kuda import Decoder

    limit, stop0, stop1, *ids = map(int, fixture.read_text().split())
    decoder = Decoder.load(model, device="cuda:0")
    if not (0 < len(ids) and 2 <= limit <= 2048 and len(ids) + limit <= 4096):
        raise ValueError("Invalid prompt or limit")
    if any(not 0 <= t < decoder.vocab for t in [stop0, stop1, *ids]):
        raise ValueError("Invalid token")
    # Match the runner's rounded cache capacity. Like the console, graph only decode.
    ctx = decoder.session(
        ((len(ids) + limit - 1 + 255) // 256) * 256, graph=True, prefill_graph=False
    )
    with torch.inference_mode():
        prompt = torch.tensor([ids], device=ctx.device)
        for iteration in range(-warmup, reps):
            torch.cuda.synchronize()
            start = time.perf_counter()
            logits = ctx.prefill(prompt)
            token = logits.argmax(-1)
            result = [token.item()]
            first = time.perf_counter()
            while len(result) < limit and result[-1] not in (stop0, stop1):
                logits = ctx.step(token, copy=False)
                token = logits.argmax(-1)
                result.append(token.item())
            end = time.perf_counter()
            if not torch.isfinite(logits).all().item():
                raise ValueError("Nonfinite output")
            print(
                json.dumps(
                    {
                        "iteration": iteration,
                        "first_ms": (first - start) * 1000,
                        "decode_ms": (end - first) * 1000,
                        "top1": result,
                    }
                ),
                flush=True,
            )


def summarize(rows, tokenizer, stop, limit):
    warm = [r for r in rows if r["iteration"] >= 0]
    ids = warm[0]["top1"]
    if any(
        len(r["top1"]) < 2
        or len(r["top1"]) > limit
        or any(t in stop for t in r["top1"][:-1])
        or (len(r["top1"]) < limit and r["top1"][-1] not in stop)
        for r in warm
    ):
        raise ValueError("Invalid generated sequence or no decode steps")
    answer = tokenizer.decode(ids, skip_special_tokens=True).strip()
    return {
        "stable": all(r["top1"] == ids for r in warm),
        "first_ms": stats([r["first_ms"] for r in warm]),
        "decode_tps": stats([1000 * (len(r["top1"]) - 1) / r["decode_ms"] for r in warm]),
        "total_ms": stats([r["first_ms"] + r["decode_ms"] for r in warm]),
        "first_sequence": {
            "tokens": len(ids),
            "stopped": ids[-1] in stop,
            "exact_1_to_40": answer.splitlines() == [str(i) for i in range(1, 41)],
        },
        "runs": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("tokenizer", type=Path, help="Matching Qwen tokenizer.json")
    parser.add_argument("runner", type=Path, nargs="?")
    parser.add_argument("--work", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--task", choices=list(PROMPTS), default="code")
    parser.add_argument("--limit", type=int, default=128)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--reps", type=int, default=9)
    args = parser.parse_args()
    if args.warmup < 0 or args.reps < 2 or not 2 <= args.limit <= 2048:
        parser.error("Need at least two tokens and two measured runs")
    if args.work:
        generate_kuda(args.model, args.tokenizer, args.reps, args.warmup)
        return
    if not args.runner:
        parser.error("Provide a compiled llama-runner")
    from tokenizers import Tokenizer

    from kuda.generate import encode

    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    ids = encode(tokenizer, PROMPTS[args.task])
    stop = [tokenizer.token_to_id(t) for t in ("<|im_end|>", "<|endoftext|>")]
    if None in stop or not ids:
        parser.error("A Qwen tokenizer with stop symbols is required")
    result = {
        "model": args.model.name,
        "task": args.task,
        "prompt": PROMPTS[args.task],
        "prompt_ids": ids,
        "stop": stop,
        "limit": args.limit,
        "warmup": args.warmup,
        "reps": args.reps,
        "order": ["llama", "kuda", "kuda", "llama"],
    }
    runs = {"kuda": [], "llama": []}
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "prompt.ids"
        path.write_text(" ".join(map(str, [args.limit, *stop, *ids])) + "\n")
        for engine in result["order"]:
            if engine == "llama":
                cmd = [
                    args.runner.resolve(),
                    args.model,
                    path,
                    str(len(ids)),
                    str(args.reps),
                    str(args.warmup),
                    "--generate",
                ]
            else:
                cmd = [
                    sys.executable,
                    __file__,
                    args.model,
                    path,
                    "--work",
                    "--reps",
                    str(args.reps),
                    "--warmup",
                    str(args.warmup),
                ]
            output = subprocess.check_output(cmd, text=True)
            rows = [json.loads(line) for line in output.splitlines()]
            if [r["iteration"] for r in rows] != list(range(-args.warmup, args.reps)):
                raise ValueError("Incomplete run")
            runs[engine].extend(rows)
    for name, rows in runs.items():
        result[name] = summarize(rows, tokenizer, stop, args.limit)
        if args.task != "list":
            del result[name]["first_sequence"]["exact_1_to_40"]
    a, b = [runs[e][args.warmup]["top1"] for e in ("kuda", "llama")]
    result["first_sequences_equal"] = a == b
    result["shared_prefix"] = next(
        (i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b))
    )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
