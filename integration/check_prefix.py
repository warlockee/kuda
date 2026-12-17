"""Check chunked prefill and cache reuse with a real local Qwen2.5 model."""

import argparse
import os
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--memory", type=float, default=0.8)
    p.add_argument("--dtype", choices=["half", "bfloat16"], default="half")
    args = p.parse_args()
    if not (args.model / "config.json").is_file():
        p.error("Provide a local unquantized Qwen2.5 directory")
    os.environ.update(
        KUDA_VLLM="1",
        KUDA_VLLM_INT4="0",
        KUDA_VLLM_GGUF="0",
        KUDA_VLLM_TRACE="1",
        HF_HUB_OFFLINE="1",
        VLLM_ENABLE_V1_MULTIPROCESSING="0",
        VLLM_NO_USAGE_STATS="1",
        VLLM_DO_NOT_TRACK="1",
        VLLM_HOST_IP="127.0.0.1",
    )
    import torch
    from vllm import LLM, SamplingParams
    from vllm.distributed.parallel_state import cleanup_dist_env_and_memory

    from kuda.vllm_backend import _traced

    n = 32
    llm = LLM(
        model=str(args.model.resolve()),
        dtype=args.dtype,
        attention_backend="CUSTOM",
        block_size=16,
        max_model_len=1024,
        max_num_seqs=4,
        max_num_batched_tokens=n,
        enable_prefix_caching=True,
        enable_chunked_prefill=True,
        disable_log_stats=True,
        seed=42,
        gpu_memory_utilization=args.memory,
        compilation_config={
            "mode": 0,
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "cudagraph_capture_sizes": [1, 2, 3, 4],
        },
    )
    try:
        prefix = (
            "Use the reference table to answer. Respond with one city name only. "
            + "The following notes are unrelated to the table. " * 44
            + "Reference table of capitals. France = Paris. Japan = Tokyo. Italy = Rome."
        )
        prompts = [
            [
                {"role": "system", "content": prefix},
                {"role": "user", "content": f"What is the capital of {country}?"},
            ]
            for country in ("France", "Japan", "France", "Italy")
        ]
        sampling = SamplingParams(temperature=0.0, max_tokens=8)
        # Compare every generated token with a cold, individually submitted request.
        cold = []
        for prompt in prompts:
            if not llm.reset_prefix_cache():
                raise RuntimeError("Failed to reset prefix cache")
            item = llm.chat(prompt, sampling, use_tqdm=False)[0]
            if item.num_cached_tokens:
                raise RuntimeError("A cold prompt unexpectedly used the cache")
            cold.append(item.outputs[0].token_ids)
        if not llm.reset_prefix_cache():
            raise RuntimeError("Failed to reset prefix cache before warmup")
        initial = llm.chat(prompts[0], sampling, use_tqdm=False)[0]
        outputs = llm.chat(prompts, sampling, use_tqdm=False)
        length = len(initial.prompt_token_ids)
        hits = [o.num_cached_tokens for o in outputs]
        if length <= 4 * n or not all(h and h >= length - 64 for h in hits):
            raise RuntimeError(
                f"Expected shared prefix cache hits after chunking {length} tokens, got {hits}"
            )
        cached = [o.outputs[0].token_ids for o in outputs]
        if cold != cached or cold[0] != initial.outputs[0].token_ids or cold[0] != cold[2]:
            raise ValueError(f"Token mismatch with cache reuse, {cold=} {cached=}")
        if not {"prefill", "decode"} <= _traced:
            raise RuntimeError("Missing KUDA prefill or decode")
        answers = [out.outputs[0].text.strip() for out in outputs]
        for city, answer in zip(["Paris", "Tokyo", "Paris", "Rome"], answers):
            if city.casefold() not in answer.casefold():
                raise ValueError(f"Unexpected answer for {city}, got {answer!r}")
        print(torch.cuda.get_device_name(), length, "prompt tokens", hits, "cached", answers)
    finally:
        llm.llm_engine.engine_core.shutdown(timeout=20)
        cleanup_dist_env_and_memory()


if __name__ == "__main__":
    main()
