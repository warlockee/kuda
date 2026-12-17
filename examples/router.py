"""One forward pass per request. Route by comparing three answer-token logits."""

import argparse
from pathlib import Path

import torch
from tokenizers import Tokenizer

from kuda.generate import encode
from kuda.model import Decoder


def route(session, tokenizer, request):
    instructions = (
        "Route this customer request. A = payments and refunds. B = technical support. "
        "C = sales and quotes. Answer with A, B, or C only. Request: "
    )
    ids = encode(tokenizer, instructions + request)
    labels = ["BILLING", "TECH", "SALES"]
    keys = [tokenizer.token_to_id(letter) for letter in "ABC"]
    if None in keys or len(ids) > session.capacity:
        raise ValueError("Expected Qwen single-letter tokens and an in-context request")
    logits = session.prefill(torch.tensor([ids], device=session.device))
    scores = logits[0, keys].float().softmax(-1)
    return labels[scores.argmax().item()], scores.tolist()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "requests",
        nargs="*",
        default=[
            "I was charged twice. Please return the extra payment.",
            "The app crashes every time I try to sign in.",
            "Can you quote a price for 25 seats?",
        ],
    )
    args = parser.parse_args()
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    session = Decoder.load(args.model, device=args.device).session(512)
    for request in args.requests:
        label, scores = route(session, tokenizer, request)
        print(label, request, [round(s, 4) for s in scores])
