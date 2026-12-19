"""Test native KUDA FA3 GGUF generation on gfx1102 against the frozen Qwen fixtures."""

import argparse
from functools import partial
from pathlib import Path
from types import SimpleNamespace

from . import rocm_qwen as suite
from ._records import write_record
from .rocm_attention import environment


def run(model_path, output, cache):
    import torch

    from kuda import Decoder, _hip

    if output.exists():
        raise FileExistsError(output)
    checksum = suite.digest(model_path)
    tag = next((k for k, value in suite.MODELS.items() if value == checksum), None)
    suite.need(tag in ("q4", "q6"), "Use the pinned Qwen3-8B Q4_K_M or Q6_K GGUF")
    suite.need(suite.digest(suite.FIXTURE) == suite.FIXTURE_ID, "Fixture changed")
    info = environment()
    with torch.inference_mode():
        decoder = Decoder.load(model_path)
        # Keep both the free-running prompts and the timed forced-token loop identical.
        model = SimpleNamespace(session=partial(decoder.session, fa3=True, fa3_kv=cache))
        predictions = suite.answers(model, tag)
        matches = sum(r["exact"] for r in predictions)
        print(f"{tag} {cache} KV | {matches}/{len(predictions)} exact answers", flush=True)
        runs = suite.replay(model, "graph")
        first, decode, total = suite.rates(runs)
        print(f"First {first:.2f} ms | decode {decode:.2f} tok/s | total {total:.2f} ms")
        write_record(
            output,
            {
                "device": info,
                "gguf_source": _hip.fingerprint(_hip.sources()),
                "model": tag,
                "weights": checksum,
                "fixture": suite.FIXTURE_ID,
                "kv": cache,
                "layers": decoder.cfg.layers,
                "peak_allocated": torch.cuda.max_memory_allocated(),
                "answers": predictions,
                "runs": runs,
            },
        )
        if cache == "fp16" and matches != len(predictions):
            raise SystemExit("Inspect saved FP16 KV output before promoting this configuration")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--kv", choices=("fp16", "fp8"), default="fp16")
    args = p.parse_args()
    run(args.model, args.output, args.kv)
