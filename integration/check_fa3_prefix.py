"""Check prefix invalidation and reordered paged reads on two long AWQ prompts.

Run as python -m integration.check_fa3_prefix from the checkout. The paired
documents use the standalone retrieval fixture and Qwen2.5's answer template.
No HTTP or remote model code is used. This is a correctness test.
"""

import argparse
import json
import os
from pathlib import Path

from benchmarks import awq_demo

LIMIT = 8192
CHUNK = 512
PAGE = 16


def exercise(llm, prompts, sampling):
    def submit(phase, indices, reset):
        if reset and not llm.reset_prefix_cache():
            raise RuntimeError("Could not clear prefix cache")
        result = llm.generate(
            [{"prompt_token_ids": prompts[i]} for i in indices], sampling, use_tqdm=False
        )
        rows = []
        for i, answer in zip(indices, result, strict=True):
            if list(answer.prompt_token_ids) != prompts[i] or len(answer.outputs) != 1:
                raise ValueError("Lost, truncated or reordered input")
            value = answer.outputs[0]
            rows.append(
                {
                    "phase": phase,
                    "index": i,
                    "hits": answer.num_cached_tokens,
                    "output": list(value.token_ids),
                    "text": value.text.strip(),
                }
            )
        print(phase, [(r["hits"], r["text"]) for r in rows], flush=True)
        return rows

    # Establish independent answers first. A stays resident for the B edit.
    rows = submit("cold", [1], True)
    rows += submit("cold", [0], True)
    rows += submit("edit", [1], False)
    rows += submit("reordered", [1, 0], False)
    return rows


def validate(record):
    size, changed = record["length"], record["changed"]
    if (
        record["capacity"] != LIMIT
        or record["page"] != PAGE
        or record["chunk"] != CHUNK
        or not LIMIT - 64 <= size <= LIMIT - 12
        or not size // 4 < changed < size // 2
        or len(record["prompts"]) != 2
        or len(set(record["prompts"])) != 2
    ):
        raise ValueError("Long prompt geometry")
    full, shared = (size - 1) // PAGE * PAGE, changed // PAGE * PAGE
    order = [
        ("cold", 1, 0),
        ("cold", 0, 0),
        ("edit", 1, shared),
        ("reordered", 1, full),
        ("reordered", 0, full),
    ]
    saved = {}
    for row, (phase, i, hits) in zip(record["results"], order, strict=True):
        if (row["phase"], row["index"], row["hits"]) != (phase, i, hits):
            raise ValueError("Incorrect reuse boundary")
        if row["text"].removesuffix(".") != ("Oslo", "Rome")[i]:
            raise ValueError("Incorrect city")
        ids = row["output"]
        if (
            not 1 <= len(ids) <= 12
            or any(type(x) is not int or not 0 <= x < 152064 for x in ids)
            or saved.setdefault(i, ids) != ids
        ):
            raise ValueError("Cold and cached outputs differ")
    if saved[0] == saved[1]:
        raise ValueError("City edit did not change token IDs")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--memory", type=float, default=0.8)
    p.add_argument("--path", choices=("default", "prior", "fa3"), default="fa3")
    args = p.parse_args()
    awq_demo.check_files(args.model)
    custom = args.path != "default"
    os.environ.update(
        KUDA_VLLM=str(int(custom)),
        KUDA_VLLM_INT4=str(int(custom)),
        KUDA_VLLM_GGUF="0",
        KUDA_VLLM_TRACE="1",
        KUDA_VLLM_FA3=str(int(args.path == "fa3")),
        VLLM_PLUGINS="kuda" if custom else "",
        HF_HUB_OFFLINE="1",
        VLLM_ENABLE_V1_MULTIPROCESSING="0",
        VLLM_NO_USAGE_STATS="1",
        VLLM_DO_NOT_TRACK="1",
        VLLM_HOST_IP="127.0.0.1",
    )
    import torch
    import vllm
    from tokenizers import Tokenizer
    from vllm import LLM, SamplingParams
    from vllm.distributed.parallel_state import cleanup_dist_env_and_memory

    from benchmarks.fa3_context import QUESTION, make_documents

    tok = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    docs, changed, _ = make_documents(tok, LIMIT - 64)
    suffix = tok.encode(QUESTION.partition("<think>")[0], add_special_tokens=False).ids
    prompts = [doc + suffix for doc in docs]
    if any(len(row) > LIMIT - 12 for row in prompts):
        raise ValueError("Insufficient room for the answer")

    opts = {"attention_backend": "CUSTOM", "quantization": "kuda_awq"} if custom else {}
    llm = LLM(
        model=str(args.model.resolve()),
        **opts,
        dtype="half",
        block_size=PAGE,
        max_model_len=LIMIT,
        max_num_seqs=2,
        max_num_batched_tokens=CHUNK,
        enable_prefix_caching=True,
        enable_chunked_prefill=True,
        disable_log_stats=True,
        seed=42,
        gpu_memory_utilization=args.memory,
        compilation_config={
            "mode": 0,
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "cudagraph_capture_sizes": [1, 2],
        },
    )
    try:
        config = llm.llm_engine.vllm_config
        schedule = config.compilation_config
        rows = exercise(llm, prompts, SamplingParams(temperature=0.0, max_tokens=12))
        traces, projections = [], []
        if custom:
            from kuda.vllm_backend import _traced
            from kuda.vllm_int4 import _seen

            traces, projections = sorted(_traced), sorted(_seen)
            decode = "fa3_decode" if args.path == "fa3" else "decode"
            if traces != [decode, "prefill"] or projections != ["awq"]:
                raise RuntimeError("Missing paged attention or AWQ projection")
        record = {
            "gpu": torch.cuda.get_device_name(),
            "torch": str(torch.__version__),
            "vllm": vllm.__version__,
            "path": args.path,
            "quantization": config.model_config.quantization,
            "graph": str(schedule.cudagraph_mode).split(".")[-1],
            "memory": args.memory,
            "capacity": LIMIT,
            "chunk": CHUNK,
            "page": PAGE,
            "length": len(prompts[0]),
            "changed": changed,
            "prompts": [awq_demo.ids_digest(row) for row in prompts],
            "traces": traces,
            "projections": projections,
            "results": rows,
        }
        validate(record)
        print("KUDA_LONG " + json.dumps(record), flush=True)
    finally:
        llm.llm_engine.engine_core.shutdown(timeout=20)
        cleanup_dist_env_and_memory()


if __name__ == "__main__":
    main()
