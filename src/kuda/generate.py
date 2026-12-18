"""Minimal reproducible local Qwen inference example. No model downloads."""

import argparse
from pathlib import Path

import torch

from .model import Decoder


def encode(tokenizer, text, *, chat=True):
    if chat:
        text = f"<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n"
        if tokenizer.token_to_id("<think>") is not None:
            text += "<think>\n\n</think>\n\n"
    return tokenizer.encode(text, add_special_tokens=False).ids


def parse_decoder_args(parser):
    """Add the options shared by the console and single-request generator."""
    parser.add_argument("--no-graph", action="store_true")
    parser.add_argument("--fa3", action="store_true", help="Use KUDA FA3 for prompt attention")
    parser.add_argument(
        "--prefill-chunk-size", type=int, help="Process long prompts in chunks of this many tokens"
    )
    parser.add_argument(
        "--fa3-kv",
        choices=("fp16", "fp8"),
        help="FA3 prompt and decode with FP16 or lossy E4M3FN cache",
    )
    parser.add_argument(
        "--fa3-kv-splits",
        type=int,
        default=0,
        help="Cache partitions for --fa3-kv (0 auto, 1..256)",
    )
    args = parser.parse_args()
    if args.prefill_chunk_size is not None and args.prefill_chunk_size <= 0:
        parser.error("--prefill-chunk-size must be positive")
    if not 0 <= args.fa3_kv_splits <= 256 or (args.fa3_kv_splits and not args.fa3_kv):
        parser.error("Use --fa3-kv-splits 1..256 with --fa3-kv, or 0 for automatic selection")
    return args


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="Local Qwen GGUF or HF safetensors folder")
    parser.add_argument(
        "--tokenizer", type=Path, help="Matching tokenizer.json or folder (required for GGUF)"
    )
    parser.add_argument(
        "--bits", type=int, choices=[4, 5, 6, 8], help="Quantize safetensors when loading"
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--prompt", default="What is the capital of France? Reply with one word.")
    source.add_argument("--prompt-file", type=Path, help="Read the prompt from a local UTF-8 file")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--split",
        nargs=2,
        metavar=("FIRST_SECONDARY_LAYER", "DEVICE"),
        help="Split layers across two GPUs, for example --split 17 cuda:1",
    )
    parser.add_argument("--unfused", action="store_true")
    parser.add_argument(
        "--raw", action="store_true", help="Use a plain prompt without Qwen's chat template"
    )
    args = parse_decoder_args(parser)
    path = args.tokenizer or args.model
    if path.is_dir():
        path = path / "tokenizer.json"
    if path.suffix != ".json" or not path.is_file():
        parser.error("Pass --tokenizer pointing to a local tokenizer.json or directory")
    if args.prompt_file is not None:
        if not args.prompt_file.is_file():
            parser.error("--prompt-file must be a regular file")
        try:
            args.prompt = args.prompt_file.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeError) as err:
            parser.error(f"Cannot read --prompt-file as UTF-8 ({err})")
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(path))
    ids = encode(tok, args.prompt, chat=not args.raw)
    stop = [
        t
        for name in ("<|im_end|>", "<|endoftext|>", "<|eos|>", "<|eot_id|>")
        if (t := tok.token_to_id(name)) is not None
    ]
    with torch.cuda.device(args.device), torch.inference_mode():
        split = (int(args.split[0]), args.split[1]) if args.split else None
        model = Decoder.load(args.model, device=args.device, bits=args.bits, split=split)
        ctx = model.session(
            capacity=len(ids) + args.max_new_tokens,
            graph=not args.no_graph,
            fused=not args.unfused,
            fa3=args.fa3,
            fa3_kv=args.fa3_kv,
            fa3_kv_splits=args.fa3_kv_splits,
            prefill_chunk_size=args.prefill_chunk_size,
        )
        out = ctx.generate(torch.tensor([ids], device=args.device), args.max_new_tokens, stop=stop)
        print(tok.decode(out[0].tolist(), skip_special_tokens=True))


if __name__ == "__main__":
    main()
