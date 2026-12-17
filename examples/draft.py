"""Compare verified greedy proposals to the target model, using local Qwen checkpoints."""

import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer

from kuda.generate import encode
from kuda.model import Decoder
from kuda.speculative import speculative_generate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("target", type=Path)
    p.add_argument("draft", type=Path, help="Safetensors folder with matching tokenizer.json")
    p.add_argument("--tokenizer", required=True, type=Path, help="Target tokenizer.json")
    p.add_argument(
        "--prompt", default="Write a Python function to calculate the Fibonacci sequence."
    )
    p.add_argument("--lookahead", type=int, choices=[1, 2, 3], default=2)
    p.add_argument("--max-new-tokens", type=int, default=48)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--reps", type=int, default=1)
    p.add_argument("--json", action="store_true", help="Include per-run timings and token IDs")
    args = p.parse_args()
    if args.reps < 1:
        p.error("At least one measured run is required")

    def digest(path):
        return hashlib.sha256(path.read_bytes()).digest()

    if digest(args.tokenizer) != digest(args.draft / "tokenizer.json"):
        p.error("Both models must use identical tokenizer files")
    tok = Tokenizer.from_file(str(args.tokenizer))
    ids = torch.tensor([encode(tok, args.prompt)], device=args.device)
    capacity = ids.size(1) + args.max_new_tokens + args.lookahead
    stop = [tok.token_to_id(x) for x in ("<|im_end|>", "<|endoftext|>")]

    def load(path):
        return Decoder.load(path, device=args.device).session(capacity, prefill_graph=True)

    target, draft = load(args.target), load(args.draft)

    def run():
        return speculative_generate(
            target,
            draft,
            ids,
            args.max_new_tokens,
            stop=stop,
            lookahead=args.lookahead,
            vocabulary=tok.get_vocab_size(),
        )

    def greedy():
        return target.generate(ids, args.max_new_tokens, stop=stop)

    for fn in (greedy, run):
        fn()

    def timed(fn):
        torch.cuda.synchronize(args.device)
        t = time.perf_counter()
        result = fn()
        torch.cuda.synchronize(args.device)
        return result, (time.perf_counter() - t) * 1000

    records = []
    for i in range(args.reps):
        if i % 2:
            spec, spec_ms = timed(run)
            reference, ref_ms = timed(greedy)
        else:
            reference, ref_ms = timed(greedy)
            spec, spec_ms = timed(run)
        torch.testing.assert_close(spec.tokens, reference, rtol=0, atol=0)
        records.append(
            {
                "iteration": i,
                "first": "draft" if i % 2 else "greedy",
                "greedy_ms": ref_ms,
                "speculative_ms": spec_ms,
                "target_ids": reference[0].tolist(),
                "verified_ids": spec.tokens[0].tolist(),
                "accepted": spec.accepted,
                "proposed": spec.proposed,
                "verification_steps": spec.verification_steps,
            }
        )
    if args.json:
        print(
            json.dumps(
                {
                    "target": args.target.name,
                    "draft": args.draft.name,
                    "lookahead": args.lookahead,
                    "prompt_tokens": ids.numel(),
                    "max_new_tokens": args.max_new_tokens,
                    "runs": records,
                },
                indent=2,
                allow_nan=False,
            )
        )
        return
    ref_ms = statistics.median(r["greedy_ms"] for r in records)
    spec_ms = statistics.median(r["speculative_ms"] for r in records)
    print(
        f"Matched {reference.numel()} target tokens. Accepted {spec.accepted}/{spec.proposed} proposals."
    )
    print(
        f"Greedy {ref_ms:.1f} ms. Speculative {spec_ms:.1f} ms. Warm median of {args.reps}, including prefill."
    )
    print(tok.decode(spec.tokens[0].tolist(), skip_special_tokens=True))


if __name__ == "__main__":
    main()
