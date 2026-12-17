"""Warm single-stream prefill and sequential decode with host top-1 reads.

Outputs one JSON record per iteration. Negative indices are warmups.
Use one invocation per checkpoint and backend, with CUDA_VISIBLE_DEVICES set.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from torch_reference import TorchReference

from kuda.model import Decoder


def load(args, capacity):
    if args.backend == "transformers":
        from transformers import AutoModelForCausalLM

        model = (
            AutoModelForCausalLM.from_pretrained(
                args.model,
                local_files_only=True,
                use_safetensors=True,
                dtype=torch.float16,
                attn_implementation="sdpa",
            )
            .eval()
            .cuda()
        )

        class HuggingFace:
            def prefill(self, tokens):
                out = model(tokens, use_cache=True, logits_to_keep=1)
                self.cache = out.past_key_values
                return out.logits[:, -1]

            def step(self, ids, **kwargs):
                out = model(
                    ids[:, None], past_key_values=self.cache, use_cache=True, logits_to_keep=1
                )
                self.cache = out.past_key_values
                return out.logits[:, -1]

        return HuggingFace(), model.config.vocab_size
    if args.backend == "kuda":
        # Import and load images outside timing, exactly once per context.
        from kuda import preload

        preload("cuda:0")
    model = Decoder.load(args.model, device="cuda:0", fp32_q4=not args.round_q4)
    if args.backend == "unfused":
        return TorchReference(model, capacity, graph=not args.eager), model.vocab
    return model.session(
        capacity, graph=not args.eager, prefill_graph=not args.eager and not args.dynamic_prompt
    ), model.vocab


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("fixture", type=Path)
    p.add_argument("--backend", choices=("kuda", "unfused", "transformers"), default="kuda")
    p.add_argument("--prompt", type=int, default=128)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--reps", type=int, default=9)
    p.add_argument(
        "--round-q4", action="store_true", help="Round compact Q4_K GEMV weights to FP16"
    )
    p.add_argument("--eager", action="store_true", help="Disable CUDA graphs")
    p.add_argument("--dynamic-prompt", action="store_true", help="Only graph the decoder")
    args = p.parse_args()
    ids = list(map(int, args.fixture.read_text().split()))
    if not 0 < args.prompt < len(ids) <= 4096 or args.warmup < 0 or args.reps < 1:
        p.error("Invalid prompt, token count, warmup or repetitions")
    if args.backend == "transformers" and not args.model.is_dir():
        p.error("Pass a safetensors directory for Transformers")
    ctx, vocab = load(args, ((len(ids) + 255) // 256) * 256)
    if min(ids) < 0 or max(ids) >= vocab:
        p.error("Out-of-range token id")
    tokens = torch.tensor(ids, device="cuda", dtype=torch.long)
    prompt = tokens[: args.prompt].unsqueeze(0)
    remaining = tokens[args.prompt :].split(1)
    torch.cuda.synchronize()
    print(f"Model plus cache {torch.cuda.memory_allocated() / 2**20:.2f} MiB", file=sys.stderr)
    for iteration in range(-args.warmup, args.reps):
        torch.cuda.synchronize()
        a = time.perf_counter()
        logits = ctx.prefill(prompt)
        out = [logits.argmax(-1).item()]
        b = time.perf_counter()
        for token in remaining:
            logits = ctx.step(token, copy=False)
            out.append(logits.argmax(-1).item())
        c = time.perf_counter()
        if not torch.isfinite(logits).all().item():
            raise ValueError("Nonfinite logits")
        print(
            json.dumps(
                {
                    "iteration": iteration,
                    "first_ms": 1000 * (b - a),
                    "decode_ms": 1000 * (c - b),
                    "top1": out,
                    "peak_mib": torch.cuda.max_memory_allocated() / 2**20,
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
