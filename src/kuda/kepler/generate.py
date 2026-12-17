"""Run a local, dense GGUF on a single Kepler GPU. No network or JIT."""

import argparse
from pathlib import Path

from .device import Device
from .model import Model


def encode(tokenizer, text, family, *, raw=False):
    if raw:
        return tokenizer.encode(text, add_special_tokens=False).ids
    if family == "llama":
        return tokenizer.encode(text, add_special_tokens=True).ids
    if any(tokenizer.token_to_id(t) is None for t in ("<|im_start|>", "<|im_end|>")):
        raise ValueError("Qwen chat markers missing. Use a matching tokenizer or --raw")
    prompt = (
        f"<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
        f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n"
    )
    if tokenizer.token_to_id("<think>") is not None:
        prompt += "<think>\n\n</think>\n\n"
    return tokenizer.encode(prompt, add_special_tokens=False).ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument(
        "--tokenizer", type=Path, help="Local tokenizer.json or its parent directory"
    )
    parser.add_argument("--prompt", default="What is the capital of France? Reply with one word.")
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--raw", action="store_true", help="Disable chat and special tokens")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument(
        "--estimate",
        type=int,
        metavar="CAPACITY",
        help="Validate shapes and report buffer bytes. No GPU or tokenizer needed",
    )
    args = parser.parse_args()
    model = Model(args.model)
    if args.estimate is not None:
        total = model.required_bytes(args.estimate)
        kv = 8 * args.estimate * model.layers * model.dim * model.groups
        print(f"{model.family} | vocabulary {model.vocab} | capacity {args.estimate}")
        print(
            f"Weights {model.weight_bytes} B | KV {kv} B | scratch {total - kv - model.weight_bytes} B"
        )
        print(f"Minimum {total} B ({total / (1 << 30):.3f} GiB) plus CUDA and allocation overhead")
        return
    if args.tokenizer is None or args.max_new_tokens < 1:
        parser.error("Pass --tokenizer and a positive --max-new-tokens")
    from tokenizers import Tokenizer

    path = args.tokenizer
    tok = Tokenizer.from_file(str(path / "tokenizer.json" if path.is_dir() else path))
    ids = encode(tok, args.prompt, model.family, raw=args.raw)
    if not ids or not all(0 <= i < model.vocab for i in ids):
        parser.error("Empty prompt or token outside the model vocabulary")
    stop = {
        t
        for name in ("<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|eos|>", "</s>")
        if (t := tok.token_to_id(name)) is not None
    }
    if "tokenizer.ggml.eos_token_id" in model.reader.fields:
        stop.add(int(model.reader.fields["tokenizer.ggml.eos_token_id"].contents()))
    capacity = len(ids) + args.max_new_tokens - 1
    model.required_bytes(capacity)
    with Device(args.device) as device:
        tokens = model.session(device, capacity).generate(ids, args.max_new_tokens, stop=stop)
        print(tok.decode(tokens, skip_special_tokens=True))


if __name__ == "__main__":
    main()
