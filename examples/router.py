"""One forward pass per request. Route by comparing three answer-token logits."""

import argparse
from pathlib import Path

from tokenizers import Tokenizer

from kuda.model import Decoder
from kuda.routing import route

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
    parser.add_argument(
        "--semantic", action="store_true", help="Use named labels and three examples"
    )
    args = parser.parse_args()
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    session = Decoder.load(args.model, device=args.device).session(512)
    for request in args.requests:
        label, scores = route(session, tokenizer, request, semantic=args.semantic)
        print(label, request, [round(s, 4) for s in scores])
