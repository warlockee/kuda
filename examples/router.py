"""One forward pass per request. Route by comparing three answer-token logits."""

import argparse
from pathlib import Path

from tokenizers import Tokenizer

from kuda.model import Decoder
from kuda.routing import Qwen35Router, route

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
    parser.add_argument(
        "--qwen35",
        action="store_true",
        help="Dense Qwen3.5 GGUF with named labels and cached examples",
    )
    parser.add_argument(
        "--tiled",
        action="store_true",
        help="Qwen3.5-9B only. Use additional memory for 32/48/64-token graphs.",
    )
    parser.add_argument("--fa3", action="store_true", help="Use KUDA FA3 for Qwen2/3 prefill")
    args = parser.parse_intermixed_args()
    if args.tiled and not args.qwen35:
        parser.error("--tiled requires --qwen35")
    if args.fa3 and args.qwen35:
        parser.error("Qwen3.5 uses a separate hybrid attention backend")
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    if args.qwen35:
        from kuda.qwen35 import Qwen35

        router = Qwen35Router(
            Qwen35(args.model, device=args.device),
            tokenizer,
            graph_tokens=0 if args.tiled else 32,
            tiled=args.tiled,
        )
    else:
        session = Decoder.load(args.model, device=args.device).session(512, fa3=args.fa3)
    for request in args.requests:
        if args.qwen35:
            label, scores = router(request)
        else:
            label, scores = route(session, tokenizer, request, semantic=args.semantic)
        print(label, request, [round(s, 4) for s in scores])
