"""Isolate vLLM JSON constraints on the six structured cases, using Q4 BF16."""

import argparse
from pathlib import Path

from . import fa3_quality, rocm_qwen, rocm_vllm
from ._records import write_record
from .rocm_qwen import need


def schemas():
    # Encode only the shapes requested in the question. The runtime never
    # receives an expected answer, sorted order, enum or numeric limits.
    arrays = ("en-sort", "zh-sort", "en-list", "zh-list")
    result = {key: {"type": "array", "items": {"type": "integer"}} for key in arrays}
    for key, first, second in (
        ("en-extract", "project", "budget"),
        ("zh-extract", "name", "count"),
    ):
        result[key] = {
            "type": "object",
            "properties": {first: {"type": "string"}, second: {"type": "integer"}},
            "required": [first, second],
            "additionalProperties": False,
        }
    return result


def verify(data, check, packed, short):
    need(
        data["version"] == "0.35.0"
        and data["model"] == "q4"
        and data["weights"] == rocm_qwen.MODELS["q4"]
        and data["dtype"] == "bfloat16"
        and data["kv_mib"] == 512
        and data["graph"] is True,
        "Different schema settings",
    )
    need(
        data["fa3_image"] == check["images"]["fa3"]
        and data["short_image"] == short["image"]
        and data["packed_image"] == packed["image"],
        "Different schema image",
    )
    mapping = schemas()
    targets = {key: value for key, _, value in fa3_quality.CASES if not isinstance(value, str)}
    need(data["schemas"] == mapping and set(mapping) == set(targets), "Missing or changed schema")
    cases, limit, _ = rocm_qwen.reference("q4")
    selected = [(key, ids) for key, ids, _ in cases if key in mapping]
    result = {}
    for key in ("free", "constrained"):
        valid = []
        previous = []
        for (name, prompt), row in zip(selected, data[key], strict=True):
            need(row["case"] == name and row["prompt"] == prompt, "Different structured input")
            ids = row["ids"]
            need(
                0 < len(ids) <= limit and all(type(i) is int and 0 <= i < 152064 for i in ids),
                "Invalid structured response",
            )
            n = row["cached"]
            need(
                type(n) is int
                and 0 <= n < len(prompt)
                and n % 16 == 0
                and (not n or any(p[:n] == prompt[:n] for p in previous)),
                "Incorrect schema cache state",
            )
            previous.append(prompt)
            need(type(row["text"]) is str and row["text"], "Missing output text")
            if fa3_quality.score(row["text"], targets[name]):
                valid.append(name)
        result[key] = valid
    return result


def run(args):
    need(rocm_qwen.digest(args.model) == rocm_qwen.MODELS["q4"], "Use the Qwen3 Q4_K_M file")
    args.backend = "CUSTOM"
    args.projections = None
    args.packed_bf16 = args.short_decode = args.graph = True
    config = rocm_vllm.options(args, "q4")

    import vllm
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import StructuredOutputsParams

    from kuda import _hip

    mapping = schemas()
    cases, limit, stop = rocm_qwen.reference("q4")
    selected = [(key, ids) for key, ids, _ in cases if key in mapping]
    llm = LLM(**config)
    try:
        data = {
            "version": vllm.__version__,
            "model": "q4",
            "weights": rocm_qwen.MODELS["q4"],
            "hardware": rocm_vllm.hardware(),
            "kv_mib": config["kv_cache_memory_bytes"] >> 20,
            "graph": not config["enforce_eager"],
            "dtype": config["dtype"],
            "schemas": mapping,
            **{
                name + "_image": _hip._digest(_hip._image(mod))
                for name, mod in (("packed", "qbf16"), ("short", "short"), ("fa3", "fa3"))
            },
        }
        for mode in ("free", "constrained"):
            need(llm.reset_prefix_cache(), "Could not clear the prefix cache")
            params = [
                SamplingParams(
                    temperature=0.0,
                    max_tokens=limit,
                    stop_token_ids=stop,
                    structured_outputs=StructuredOutputsParams(json=mapping[key])
                    if mode == "constrained"
                    else None,
                )
                for key, _ in selected
            ]
            replies = rocm_vllm.sample(llm, [ids for _, ids in selected], params)
            rows = []
            for (name, prompt), req in zip(selected, replies, strict=True):
                (out,) = req.outputs
                need(list(req.prompt_token_ids) == prompt, "Truncated prompt")
                rows.append(
                    {
                        "case": name,
                        "prompt": prompt,
                        "text": out.text,
                        "ids": list(out.token_ids),
                        "cached": req.num_cached_tokens,
                    }
                )
            data[mode] = rows
            print(mode, [(r["case"], r["text"][:80]) for r in rows], flush=True)
        write_record(args.output, data)
    finally:
        if hasattr(llm, "shutdown"):
            llm.shutdown()
        elif vllm.__version__ == "0.35.0":
            llm.llm_engine.engine_core.shutdown(timeout=30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tokenizer", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output path")
    run(args)
