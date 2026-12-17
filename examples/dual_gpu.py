"""Validate sequential sharding and report prompt and decode timings for one chat request."""

import argparse
import json
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer

from kuda.generate import encode
from kuda.model import Decoder


@torch.inference_mode()
def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--cut", type=int, required=True)
    parser.add_argument(
        "--compare-single", action="store_true", help="For a model small enough on GPU 0"
    )
    args = parser.parse_args()
    tok = Tokenizer.from_file(str(args.tokenizer))
    prompt = "What is the capital of France? Reply with one word."
    tokens = torch.tensor([encode(tok, prompt)], device="cuda:0")
    stop = [tok.token_to_id(s) for s in ("<|im_end|>", "<|endoftext|>")]

    def mem(key):
        return [round(key(i) / 2**20, 2) for i in range(2)]

    model = Decoder.load(args.model, device="cuda:0", split=(args.cut, "cuda:1"))
    print(
        json.dumps(
            {
                "peer": torch.cuda.can_device_access_peer(0, 1),
                "layers": [args.cut, model.cfg.layers - args.cut],
                "weights_mib": mem(torch.cuda.memory_allocated),
            }
        ),
        flush=True,
    )
    session = model.session(capacity=256, prefill_graph=True)
    answer = session.generate(tokens, 8, stop=stop)
    text = tok.decode(answer[0].tolist(), skip_special_tokens=True)
    print(json.dumps({"answer": text}), flush=True)
    if "paris" not in text.lower():
        raise AssertionError(text)
    if args.compare_single:
        ref = Decoder.load(args.model, device="cuda:0").session(256)
        expected = ref.generate(tokens, 8, stop=stop)
        torch.testing.assert_close(answer, expected)
        eager = model.session(256, graph=False)

        def compare(label, actual, ungraphed, single):
            # Within the same placement, graph and eager must agree exactly.
            # Across Volta/Turing, report the original pointwise discrepancy
            # and test the decisions and cosine for every position.
            torch.testing.assert_close(actual, ungraphed, atol=0, rtol=0)
            torch.testing.assert_close(actual.argmax(-1), single.argmax(-1))
            similarity = torch.nn.functional.cosine_similarity(
                actual.float(), single.float(), dim=-1
            )
            delta = (actual.float() - single.float()).abs()
            print(
                json.dumps(
                    {
                        "operation": label,
                        "graph_exact": True,
                        "same_top1": True,
                        "cosine_min": similarity.min().item(),
                        "max_abs": delta.max().item(),
                        "above_original_tolerance": int(
                            (delta > 0.05 + 0.015 * single.float().abs()).sum().item()
                        ),
                    }
                )
            )
            if not similarity.min().item() > 0.9999:
                raise AssertionError("Low cosine across GPU architectures")

        sessions = (session, eager, ref)
        compare("prefill", *(s.prefill(tokens) for s in sessions))
        ids = answer[:, :2]
        compare("verify", *(s.extend(ids) for s in sessions))
        for s in sessions:
            s.rewind(tokens.size(1))
        compare("after_rewind", *(s.step(answer[:, 0]) for s in sessions))
    else:
        for i in range(6):
            t = time.perf_counter()
            first = session.prefill(tokens).argmax(-1).item()
            t1 = time.perf_counter()
            last = first
            for _ in range(32):
                z = session.step(torch.tensor([last], device="cuda:0"), copy=False)
                last = z.argmax(-1).item()
            t2 = time.perf_counter()
            print(
                json.dumps(
                    {
                        "iteration": i,
                        "prompt": tokens.numel(),
                        "first_ms": 1000 * (t1 - t),
                        "decode_tps": 32 / (t2 - t1),
                        "peak_mib": mem(torch.cuda.max_memory_allocated),
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    run()
