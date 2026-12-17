"""Validate actual token generation, cached decoding and graph replay."""

import argparse
import gc
from pathlib import Path

import torch
from tokenizers import Tokenizer

from kuda.generate import encode
from kuda.model import Decoder

PROMPTS = [
    "What is the capital of France? Reply with one word.",
    "Classify the message as BILLING, TECH or SALES. Reply with one label. Message: I was charged twice.",
    "计算 12 加 23 的和，只回复数字。",
    "Complete the Python function. Reply with the return statement only.\ndef square(x):",
]


@torch.inference_mode()
def run(model_file, tokenizer, device):
    print("loading", model_file.name, flush=True)
    model = Decoder.load(model_file, device=device)
    print(
        "resident MiB",
        round(torch.cuda.memory_allocated(device) / 2**20, 2),
        "fused QKV blocks",
        sum(x.can_fuse for x in model.blocks),
        flush=True,
    )
    graph = model.session(128, graph=True)
    plain = model.session(128, graph=False, fused=False)
    check = model.session(128, graph=False)
    stop = [tokenizer.token_to_id(x) for x in ("<|im_end|>", "<|endoftext|>")]
    result = {}
    max_diff = 0.0
    for prompt in PROMPTS:
        ids = torch.tensor([encode(tokenizer, prompt)], device=device)
        z = graph.prefill(ids)
        base = plain.prefill(ids)
        torch.testing.assert_close(z, base, atol=0, rtol=0)
        steps = []
        for i in range(12):
            assert torch.isfinite(z).all()
            nxt = z.argmax(-1)
            steps.append(nxt.item())
            if nxt.item() in stop:
                break
            z = graph.step(nxt)
            base = plain.step(nxt)
            err = (z.float() - base.float()).abs().max().item()
            max_diff = max(err, max_diff)
            torch.testing.assert_close(z, base, rtol=0.003, atol=0.03)
            if i == 0:
                cold = check.prefill(torch.cat((ids, nxt[:, None]), dim=1))
                cosine = torch.nn.functional.cosine_similarity(z.float(), cold.float()).item()
                assert cosine > 0.999, (cosine, z.argmax(-1), cold.argmax(-1))
        text = tokenizer.decode(steps, skip_special_tokens=True)
        result[prompt] = text
        print("decoded", repr(text), flush=True)
    assert "paris" in result[PROMPTS[0]].lower()
    assert "35" in result[PROMPTS[2]]
    print(
        "PASS",
        model_file.name,
        "max_abs_fused_vs_split",
        max_diff,
        "peak_allocated_MiB",
        round(torch.cuda.max_memory_allocated(device) / 2**20, 1),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+", type=Path)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    tok = Tokenizer.from_file(str(args.tokenizer))
    with torch.cuda.device(args.device):
        for f in args.models:
            torch.cuda.reset_peak_memory_stats()
            run(f, tok, args.device)
            gc.collect()
            torch.cuda.empty_cache()
