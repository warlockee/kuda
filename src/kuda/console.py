"""Keep a local Qwen model resident for independent prompts and constrained routing."""

import argparse
import sys
from pathlib import Path

import torch

from .generate import encode, parse_decoder_args
from .model import Decoder
from .routing import LABELS, route


@torch.inference_mode()
def respond(session, tokenizer, text, *, limit, write):
    """Emit complete UTF-8 fragments as they arrive. Reset the prefix for each line."""
    from tokenizers.decoders import DecodeStream

    ids = encode(tokenizer, text)
    if not ids or len(ids) > session.capacity or limit < 1:
        raise ValueError("Empty prompt, full context or invalid generation limit")
    if min(ids) < 0 or max(ids) >= session.model.vocab:
        raise ValueError("Tokenizer and model do not match")
    stop = {
        tokenizer.token_to_id(t) for t in ("<|im_end|>", "<|endoftext|>", "<|eos|>", "<|eot_id|>")
    }
    decoder = DecodeStream(skip_special_tokens=True)
    scores = session.prefill(torch.tensor([ids], device=session.device))
    budget = min(limit, session.capacity - len(ids) + 1)
    for i in range(budget):
        token = scores.argmax(dim=-1)
        index = token.item()
        if index in stop:
            break
        if index >= tokenizer.get_vocab_size():
            raise ValueError("Selected token outside tokenizer vocabulary")
        chunk = decoder.step(tokenizer, index)
        if chunk:
            write(chunk)
        if i + 1 < budget:
            scores = session.step(token, copy=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--tokenizer", type=Path, help="Qwen tokenizer.json or folder")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--capacity", type=int, default=2048)
    p.add_argument("--max-new-tokens", type=int, default=192)
    args = parse_decoder_args(p)
    path = args.tokenizer or args.model
    path = path / "tokenizer.json" if path.is_dir() else path
    if not path.is_file() or path.suffix != ".json" or args.max_new_tokens < 1:
        p.error("Use a matching local tokenizer.json and a positive token limit")
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(path))
    print(f"Loading {args.model.name} on {args.device}", file=sys.stderr, flush=True)
    model = Decoder.load(args.model, device=args.device)
    if model.cfg.family not in ("qwen2", "qwen3"):
        p.error("This console uses Qwen chat prompts")
    session = model.session(
        capacity=args.capacity,
        graph=not args.no_graph,
        fa3=args.fa3,
        fa3_kv=args.fa3_kv,
        fa3_kv_splits=args.fa3_kv_splits,
        prefill_chunk_size=args.prefill_chunk_size,
    )
    print(
        "Each line starts fresh. /route TEXT · /semantic TEXT · /quit", file=sys.stderr, flush=True
    )

    def emit(chunk):
        print(chunk, end="", flush=True)

    while True:
        try:
            request = input("> " if sys.stdin.isatty() else "").strip()
            if request in ("/quit", "/exit"):
                break
            if not request:
                continue
            command, _, payload = request.partition(" ")
            if command in ("/route", "/semantic"):
                if not payload.strip():
                    raise ValueError("Add the message after the command")
                label, probs = route(session, tokenizer, payload, semantic=command == "/semantic")
                print(label, " ".join(f"{a}={b:.3f}" for a, b in zip(LABELS, probs)), flush=True)
            else:
                respond(session, tokenizer, request, limit=args.max_new_tokens, write=emit)
                print(flush=True)
        except (EOFError, KeyboardInterrupt):
            break
        except ValueError as err:
            print(err, file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
