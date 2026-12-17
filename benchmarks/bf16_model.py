"""Run a local Qwen checkpoint in Transformers with BF16 storage and frozen weights."""

import argparse
import json
import statistics
import time
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.nn.functional as F
from fixture import make
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

import kuda
from kuda._replay import Replay
from kuda.generate import encode


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path, help="Local Qwen2.5-0.5B-Instruct or Qwen3-0.6B")
    p.add_argument("--reps", type=int, default=11)
    args = p.parse_args()
    if args.reps < 2:
        p.error("Choose at least two repetitions")
    repo = args.checkpoint
    tokenizer = Tokenizer.from_file(str(repo / "tokenizer.json"))
    ids = torch.tensor([make(repo / "tokenizer.json", 129)], device="cuda")
    tokens = ids[:, :-1].contiguous()
    prompts = [
        "What is the capital of France? Reply with one word.",
        "计算 12 加 23 的和，只回复数字。",
    ]
    model = (
        AutoModelForCausalLM.from_pretrained(
            repo,
            dtype=torch.float32,
            attn_implementation="sdpa",
            local_files_only=True,
            use_safetensors=True,
        )
        .cuda()
        .eval()
    )

    # The loaded source files contain BF16 weights. Widening to FP32 provides
    # a reference for logit comparisons, with the same tokenizer and prefixes.
    def call(full=False):
        return model(tokens, use_cache=False, logits_to_keep=0 if full else 1).logits

    def evaluate(reference, compat):
        with kuda.sdpa_kernel(strict=True) if compat else nullcontext() as mode:
            y = call(True).float()
            if not torch.isfinite(y).all():
                raise ValueError("Nonfinite model logits")
            cosine = F.cosine_similarity(reference, y, dim=-1)
            result = {
                "matched_top1_of_128": int((reference.argmax(-1) == y.argmax(-1)).sum()),
                "min_cosine": cosine.min().item(),
                "mean_cosine": cosine.mean().item(),
                "max_abs_logit_error": (reference - y).abs().max().item(),
                "next_token_nll": F.cross_entropy(y[0], ids[0, 1:]).item(),
                "attention_paths_per_forward": dict(mode.counts) if compat else {},
            }
            del y
            for _ in range(3):
                call()
            torch.cuda.synchronize()
            ms = []
            for _ in range(args.reps):
                t = time.perf_counter()
                prediction = call()
                torch.cuda.synchronize()
                ms.append((time.perf_counter() - t) * 1000)
                del prediction
            result["warm_ms"] = ms
            result["median_ms"] = statistics.median(ms)
            # Measure the exact same HF forward on all paths. Reuse the model,
            # capture one input shape, and change token values to check replay.
            graph = Replay(True)

            def forward(x):
                return model(x, use_cache=False, logits_to_keep=1).logits

            for z in (tokens, tokens.roll(1, dims=1), tokens):
                torch.testing.assert_close(graph(forward, z), forward(z), atol=0, rtol=0)
            if graph.captures != 1:
                raise RuntimeError("Graph was recaptured")
            torch.cuda.synchronize()
            samples = []
            for _ in range(args.reps):
                t = time.perf_counter()
                graph(forward, tokens)
                torch.cuda.synchronize()
                samples.append((time.perf_counter() - t) * 1000)
            result["graph_warm_ms"] = samples
            result["graph_median_ms"] = statistics.median(samples)
            answers = []
            for text in prompts:
                x = torch.tensor([encode(tokenizer, text)], device="cuda")
                response = model.generate(
                    x,
                    attention_mask=torch.ones_like(x),
                    max_new_tokens=8,
                    do_sample=False,
                    pad_token_id=tokenizer.token_to_id("<|endoftext|>"),
                )
                answers.append(
                    tokenizer.decode(response[0, x.size(1) :].tolist(), skip_special_tokens=True)
                )
            result["answers"] = answers
            return result

    result = {
        "checkpoint": repo.name,
        "device": torch.cuda.get_device_name(),
        "reports_native_bf16": torch.cuda.is_bf16_supported(including_emulation=False),
        "prompts": prompts,
        "warmup": 3,
        "reps": args.reps,
    }
    ref = call(True).clone()
    result["torch_fp32"] = evaluate(ref, False)
    model.bfloat16()
    # This control uses PyTorch's own BF16 execution on the tested build.
    result["torch_bf16"] = evaluate(ref, False)
    result["bf16_with_fp32_sdpa"] = evaluate(ref, True)
    kuda.freeze_bf16_linears_(model)
    layers = [layer for layer in model.modules() if isinstance(layer, kuda.ScaledBF16Linear)]
    result["frozen"] = {
        "linears": len(layers),
        "weight_rows": sum(m.out_features for m in layers),
        "exception_rows": sum(len(m.exceptions) for m in layers),
        "linear_buffers_bytes": sum(v.nbytes for m in layers for v in m.buffers()),
        **evaluate(ref, True),
    }
    print(json.dumps(result, indent=2, allow_nan=False, ensure_ascii=False))


if __name__ == "__main__":
    main()
