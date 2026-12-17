"""Check a local HF FP16 checkpoint against its Transformers reference at each step."""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

from kuda.generate import encode
from kuda.model import Decoder

QUERIES = [
    "What is the capital of France? Reply with one word.",
    "计算 12 加 23 的和，只回复数字。",
    "Write a Python function to reverse a string.",
]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Local Qwen safetensors directory")
    args = parser.parse_args()
    tokenizer = Tokenizer.from_file(str(args.folder / "tokenizer.json"))
    target = (
        AutoModelForCausalLM.from_pretrained(
            args.folder,
            dtype=torch.float16,
            attn_implementation="sdpa",
            use_safetensors=True,
            local_files_only=True,
        )
        .cuda()
        .eval()
    )
    session = Decoder.load(args.folder).session(256, prefill_graph=True)
    results = []
    for prompt in QUERIES:
        ids = torch.tensor([encode(tokenizer, prompt)], device="cuda")
        out = session.prefill(ids)
        steps = []
        for _ in range(10):
            ref = target(ids, logits_to_keep=1).logits[:, -1]
            sim = F.cosine_similarity(out.float(), ref.float()).item()
            arg = out.argmax(-1)
            token = arg.item()
            if not sim > 0.999:
                raise AssertionError(f"Logit cosine fell to {sim} on {prompt}")
            steps.append((token, ref.argmax(-1).item(), sim))
            if token == tokenizer.token_to_id("<|im_end|>"):
                break
            ids = torch.cat([ids, arg[:, None]], dim=1)
            out = session.step(arg)
        results.append(
            {
                "prompt": prompt,
                "compared": len(steps),
                "same_top1": sum(a == b for a, b, _ in steps),
                "min_cosine": min(t[2] for t in steps),
                "response": tokenizer.decode([t[0] for t in steps], skip_special_tokens=True),
            }
        )
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
