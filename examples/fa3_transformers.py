"""Run a local Transformers chat model with and without scoped KUDA FA3.

This uses the model's own generate() and dynamic cache. Both runs feed their
own greedy decisions back into the model. Compare logits only while inputs
match. Use an unpadded prompt, one device and a small FP16 checkpoint.
"""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from kuda import sdpa_kernel


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, help="Local safetensors chat checkpoint with a template")
    p.add_argument("--prompt", default="What is the capital of France? Reply with just the city.")
    p.add_argument("--max-new-tokens", type=int, default=16)
    args = p.parse_args()
    if not args.folder.is_dir() or not 1 <= args.max_new_tokens <= 128:
        p.error("Provide a local folder and 1 to 128 new tokens")
    opts = {"local_files_only": True, "trust_remote_code": False}
    tokenizer = AutoTokenizer.from_pretrained(args.folder, **opts)
    model = (
        AutoModelForCausalLM.from_pretrained(
            args.folder,
            **opts,
            dtype=torch.float16,
            attn_implementation="sdpa",
            use_safetensors=True,
        )
        .cuda()
        .eval()
    )
    ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": args.prompt}],
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        enable_thinking=False,
    ).to("cuda")
    params = {
        "input_ids": ids,
        "attention_mask": torch.ones_like(ids),
        "max_new_tokens": args.max_new_tokens,
        "do_sample": False,
        "num_beams": 1,
        "use_cache": True,
        "return_dict_in_generate": True,
        "output_logits": True,
        "pad_token_id": tokenizer.pad_token_id
        if tokenizer.pad_token_id is not None
        else tokenizer.eos_token_id,
    }
    control = model.generate(**params)
    with sdpa_kernel(fa3=True, strict=True) as dispatch:
        result = model.generate(**params)
    length = ids.shape[1]
    tokens = [r.sequences[0, length:].tolist() for r in (control, result)]
    calls = int(model.config.num_hidden_layers) * len(tokens[1])
    if not calls or dict(dispatch.counts) != {"kuda_fa3": calls}:
        raise RuntimeError(f"Expected {calls} FA3 calls, observed {dispatch.counts}")
    similarities = []
    for i, (a, b) in enumerate(zip(control.logits, result.logits)):
        similarities.append(F.cosine_similarity(a.float(), b.float()).item())
        if tokens[0][i] != tokens[1][i]:
            break
    if not similarities or not all(v > 0.999 for v in similarities):
        raise AssertionError("Logit direction changed on the shared prefix")
    summary = {
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "model": args.folder.name,
        "tokens_in": length,
        "calls": dict(dispatch.counts),
        "outputs": dict(zip(("sdpa", "fa3"), tokens)),
        "same_ids": tokens[0] == tokens[1],
        "compared": len(similarities),
        "min_cosine": min(similarities),
        "answers": [tokenizer.decode(x, skip_special_tokens=True) for x in tokens],
    }
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
