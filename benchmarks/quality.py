"""Compare margins on a fixed prompt and its teacher-forced continuation."""

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path

import torch

from kuda.model import Decoder


def collect(logits, index, expected):
    scores = logits.view(-1).float()
    if not torch.isfinite(scores).all():
        raise ValueError(f"Invalid scores at step {index}")
    v, t = scores.topk(5)
    # torch.topk does not specify which index wins a tie. Match the
    # timed decoder's argmax, including ties at the FP16 precision limit.
    if t[0].item() != scores.argmax().item():
        t = torch.argsort(scores, descending=True, stable=True)[:5]
        v = scores[t]
    record = {"index": index, "top": list(zip(t.tolist(), v.tolist()))}
    if expected is not None:
        record["nll"] = -scores.log_softmax(-1)[expected].item()
    return record


@torch.inference_mode()
def compare(args):
    ids = list(map(int, args.fixture.read_text().split()))
    seq = torch.tensor(ids, device="cuda")
    capacity = ((len(ids) + 255) // 256) * 256
    if not 1 <= args.prompt < len(ids):
        raise ValueError("Expected a nonempty prompt and continuation")
    if getattr(args, "qwen35", False):
        from kuda.qwen35 import Qwen35

        ctx = Qwen35(args.model).session(capacity, adaptive=getattr(args, "adaptive", False))
        logits = ctx.prefill(seq[: args.prompt])
    else:
        model = Decoder.load(args.model)
        ctx = model.session(capacity, prefill_graph=True)
        logits = ctx.prefill(seq[: args.prompt].view(1, -1))
    ours = []
    for end in range(args.prompt, len(ids) + 1):
        expected = ids[end] if end < len(ids) else None
        ours.append(collect(logits, end - args.prompt, expected))
        if expected is not None:
            logits = ctx.step(seq[end : end + 1])
    other = [json.loads(x) for x in args.llama.read_text().splitlines()]
    if len(ours) != len(other):
        raise ValueError("Expected a single llama.cpp run with the same fixture")

    if getattr(args, "details", False):
        report = {
            "model": args.model.name,
            "prompt": args.prompt,
            "fixture_sha256": hashlib.sha256(args.fixture.read_bytes()).hexdigest(),
            "adaptive": args.adaptive,
            "kuda": ours,
            "llama.cpp": other,
        }
        if getattr(args, "output", None):
            with args.output.open("x", encoding="utf-8") as stream:
                print(json.dumps(report, allow_nan=False, separators=(",", ":")), file=stream)
        else:
            print(json.dumps(report, allow_nan=False, separators=(",", ":")))
        return

    def margin(row):
        return round(row["top"][0][1] - row["top"][1][1], 5)

    def nll(seq):
        value = statistics.mean(row["nll"] for row in seq if "nll" in row)
        return {"mean_nll": round(value, 6), "perplexity": round(math.exp(value), 6)}

    diffs = []
    for i, (a, b) in enumerate(zip(ours, other)):
        if a["index"] != i or b["index"] != i:
            raise ValueError("Missing or unordered positions")
        if a["top"][0][0] != b["top"][0][0]:
            diffs.append(
                {
                    "index": i,
                    "kuda_top2": a["top"][:2],
                    "llama_top2": b["top"][:2],
                    "kuda_margin": margin(a),
                    "llama_margin": margin(b),
                }
            )
    print(
        json.dumps(
            {
                "model": args.model.name,
                "positions": len(ours),
                "scored_continuation": len(ours) - 1,
                "disagreements": diffs,
                "kuda": nll(ours),
                "llama": nll(other),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("fixture", type=Path)
    p.add_argument(
        "llama", type=Path, help="File written by llama-runner MODEL FIXTURE 128 1 0 SCORES"
    )
    p.add_argument("--prompt", type=int, default=128)
    p.add_argument("--qwen35", action="store_true", help="Use the dense text-only hybrid decoder")
    p.add_argument("--adaptive", action="store_true", help="Test KUDA adaptive Qwen3.5")
    p.add_argument(
        "--details", action="store_true", help="Emit all top-5 scores and per-token losses"
    )
    p.add_argument("--output", type=Path, help="New file for --details")
    args = p.parse_args()
    if args.output and (not args.details or args.output.exists()):
        p.error("Use --details and an unused output path")
    if args.adaptive and not args.qwen35:
        p.error("Use --qwen35 with --adaptive")
    compare(args)
