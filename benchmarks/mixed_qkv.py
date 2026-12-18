"""Measure Qwen2.5-0.5B Q5_0/Q8_0 decode on a synthetic layer or a full GGUF."""

import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from kuda.fusion import fused_qkv, rms_norm, rope_cache, rotary_table
from kuda.quant import _mixed_qkv, quantize

if __package__:
    from ._records import write_record
    from .kernels import timed
else:
    from _records import write_record
    from kernels import timed


@torch.inference_mode()
def compare(batch, repeats, loops):
    torch.manual_seed(51)
    width, heads, kv, d = 896, 14, 2, 64
    shape = ((heads * d, 5), (kv * d, 5), (kv * d, 8))
    weights = [quantize(torch.randn(n, width, device="cuda") * 0.02, bits) for n, bits in shape]
    bias = torch.randn((heads + 2 * kv) * d, device="cuda")
    parts = bias.split([w.n for w in weights])
    x = torch.randn(batch, width, device="cuda", dtype=torch.float16)
    scale = torch.randn(width, device="cuda")
    cs = rotary_table(128, d, device="cuda")
    pos = torch.arange(67, 67 + batch, device="cuda", dtype=torch.int32)
    cache = torch.zeros(2, batch, kv, 128, d, device="cuda", dtype=x.dtype)

    def separate():
        a = rms_norm(x, scale)
        packed = torch.cat([w(a, b) for w, b in zip(weights, parts)], dim=-1)
        return rope_cache(packed, cs, *cache, position=pos)

    def grouped():
        packed = _mixed_qkv(rms_norm(x, scale), weights, bias)
        return rope_cache(packed, cs, *cache, position=pos)

    def fused():
        return fused_qkv(x, scale, weights, bias, cs, pos, *cache)

    expected, kv_expected = separate(), cache.clone()
    result = {}
    for fn in (separate, grouped, fused):
        cache.zero_()
        direct = fn()
        torch.testing.assert_close(direct, expected, rtol=0, atol=0)
        torch.testing.assert_close(cache, kv_expected, rtol=0, atol=0)
        cache.zero_()
        stats, out = timed(fn, repeats=repeats, loops=loops)
        torch.testing.assert_close(out, expected, rtol=0, atol=0)
        torch.testing.assert_close(cache, kv_expected, rtol=0, atol=0)
        # One invocation can contain several launches.
        stats["calls_per_graph"] = stats.pop("launches_per_graph")
        result[fn.__name__] = stats
    return result


@torch.inference_mode()
def generation(path, tokenizer):
    """Paired, alternating runs of both public Session.fused modes on the same weights."""
    if __package__:
        from .ada_serving import GGUF, TOKENIZER, WEIGHTS, sha256
        from .fixture import make
    else:
        from ada_serving import GGUF, TOKENIZER, WEIGHTS, sha256
        from fixture import make

    from kuda.model import Decoder

    if sha256(path) != WEIGHTS[GGUF] or sha256(tokenizer) != TOKENIZER:
        raise ValueError("Use the pinned Qwen2.5-0.5B-Instruct Q4_K_M model and tokenizer")
    prompt = torch.tensor([make(tokenizer, 128)], dtype=torch.int32, device="cuda")
    model = Decoder.load(path, device="cuda:0")
    mixed = sum(
        layer.can_fuse and tuple(w.gemv_format for w in layer.qkv) == (5, 5, 8)
        for layer in model.blocks
    )
    if not mixed:
        raise RuntimeError("The model did not select the mixed QKV path")
    sessions = {
        name: model.session(192, graph=True, prefill_graph=True, fused=enabled)
        for name, enabled in (("off", False), ("on", True))
    }
    baseline = sessions["off"].generate(prompt, 65)
    torch.testing.assert_close(sessions["on"].generate(prompt, 65), baseline, atol=0, rtol=0)
    samples = {key: [] for key in sessions}
    for trial in range(-4, 10):
        for name in ("off", "on") if trial % 2 == 0 else ("on", "off"):
            ctx = sessions[name]
            torch.cuda.synchronize()
            start = time.perf_counter()
            logits = ctx.prefill(prompt)
            ids = [logits.argmax(-1)]
            torch.cuda.synchronize()
            first = time.perf_counter()
            for _ in range(64):
                logits = ctx.step(ids[-1], copy=False)
                ids.append(logits.argmax(-1))
            torch.cuda.synchronize()
            stop = time.perf_counter()
            torch.testing.assert_close(torch.stack(ids, dim=1), baseline, rtol=0, atol=0)
            if not torch.isfinite(logits).all():
                raise ValueError("Nonfinite final logits")
            if trial >= 0:
                samples[name].append(
                    {
                        "first_ms": 1000 * (first - start),
                        "decode_ms": 1000 * (stop - first),
                    }
                )
    return {
        "model_sha256": WEIGHTS[GGUF],
        "tokenizer_sha256": TOKENIZER,
        "prompt_tokens": 128,
        "mixed_layers": mixed,
        "total_layers": len(model.blocks),
        "greedy": baseline[0].tolist(),
        "samples": samples,
        "median_decode_tokens_s": {
            key: round(64000 / statistics.median(s["decode_ms"] for s in runs), 3)
            for key, runs in samples.items()
        },
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path)
    p.add_argument("--model", type=Path, help="Also measure full Qwen2.5-0.5B-Instruct Q4_K_M")
    p.add_argument("--tokenizer", type=Path, help="Path to its tokenizer.json")
    p.add_argument("--loops", type=int, default=64)
    p.add_argument("--repeats", type=int, default=31)
    a = p.parse_args()
    if bool(a.model) != bool(a.tokenizer):
        p.error("Provide both --model and --tokenizer for full generation")
    if a.loops < 1 or a.repeats < 2:
        p.error("Use positive loops and at least two repeats")
    result = {
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "repeats": a.repeats,
        "batches": {str(b): compare(b, a.repeats, a.loops) for b in range(1, 5)},
    }
    if a.model:
        result["generation"] = generation(a.model, a.tokenizer)
    print(json.dumps(result, indent=2))
    if a.output:
        write_record(a.output, result)


if __name__ == "__main__":
    main()
