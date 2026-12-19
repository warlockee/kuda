"""Verify an 8K Qwen3 GGUF edit, reuse and reorder in a real ROCm vLLM worker."""

import argparse
import hashlib
import json
from pathlib import Path

from integration import check_fa3_prefix as prefix

from . import rocm_qwen as suite
from . import rocm_vllm as runner
from ._records import write_record
from .rocm_qwen import need

KV_MIB = 2048
PROMPTS = [
    "838e198c4931c69d5e1e035d1616d5985f929d969d35d85f5b6e5af89fd69784",
    "1d9df396d6216ad7dc09969dda34728126eefa423db7aec49186fc68c536b14d",
]
REFERENCE = suite.HERE / "results/fa3/context-q4-8192-fp16.json"


ARCHIVE_TEXT_SHA = [
    "2c69c3f75213c77d9340057ab2943859ce4dafe6fa8f31c506eccc843b4dc4ed",
    "b9ee07a3cf8617139b927b2618f92132099a5cb23ccd3acc7a26aa5f90206b6b",
]


def chat_bodies():
    """One-line versions for a terminal and the streaming HTTP endpoint."""
    records = [
        f"Record {i:05d} lists a box of {i % 37 + 1} receipts in the storage annex. "
        for i in range(397)
    ]
    before = "Read the archive. " + "".join(records[:124])
    before += "Approved register entry. The launch city for Project Lark is "
    after = ". " + "".join(records[124:])
    after += (
        "According to the approved register, what is the launch city for Project Lark? "
        "Reply with the city name alone."
    )
    texts = [before + city + after for city in ("Oslo", "Rome")]
    need(
        [hashlib.sha256(x.encode()).hexdigest() for x in texts] == ARCHIVE_TEXT_SHA,
        "Changed chat inputs",
    )
    return texts


def prepare_chat(model, tokenizer):
    from tokenizers import Tokenizer

    path = tokenizer / "tokenizer.json"
    need(suite.digest(model) == suite.MODELS["q4"], "Use the Q4_K_M weights")
    need(suite.digest(path) == reference()["tokenizer_sha256"], "Use the Qwen3 tokenizer")
    tok = Tokenizer.from_file(str(path))
    texts = chat_bodies()
    a, b = [tok.encode(x, add_special_tokens=False).ids for x in texts]
    diff = [i for i, (x, y) in enumerate(zip(a, b, strict=True)) if x != y]
    need(len(a) == 7882 and diff == [2460], "Unexpected long chat tokenization")
    return {
        "weights": suite.MODELS["q4"],
        "tokenizer": reference()["tokenizer_sha256"],
        "bodies": ARCHIVE_TEXT_SHA,
        "body_tokens": len(a),
        "changed": diff[0],
        "order": [0, 1, 0],
        "usage": [],
    }


def verify_chat(data):
    chat_bodies()  # Recheck the two texts against the archived hashes.
    item = data["archive"]
    need(
        item["weights"] == suite.MODELS["q4"]
        and item["tokenizer"] == reference()["tokenizer_sha256"]
        and item["bodies"] == ARCHIVE_TEXT_SHA
        and item["body_tokens"] == 7882
        and item["changed"] == 2460
        and item["order"] == [0, 1, 0],
        "Different archive inputs",
    )
    need(data["context"] == 8192 and data["chunk"] == 512 and data["kv_mib"] == 2048, "8K settings")
    need(
        len(data["stream"]) == 3 and all(flag is True for flag in data["stream"]),
        "Expected streaming responses",
    )
    need(
        [x.strip().removesuffix(".") for x in data["answers"]] == ["Oslo", "Rome", "Oslo"],
        "Incorrect city after the edit or replay",
    )
    prompts = []
    for usage in item["usage"]:
        n, m = usage["prompt_tokens"], usage["completion_tokens"]
        need(
            type(n) is int
            and type(m) is int
            and n == 7894
            and 1 <= m <= 12
            and type(usage["total_tokens"]) is int
            and n + m == usage["total_tokens"],
            "Missing or truncated usage",
        )
        prompts.append(n)
    need(len(prompts) == 3 and len(set(prompts)) == 1, "Inconsistent chat lengths")
    return {"body": item["body_tokens"], "prompt": prompts[0], "answers": data["answers"]}


def reference():
    original = json.loads(REFERENCE.read_bytes())
    need(original["weights_sha256"] == suite.MODELS["q4"], "Wrong Q4 weights")
    need(
        original["capacity"] == prefix.LIMIT and original["document_tokens"] == 8128, "8K geometry"
    )
    return original


def verify(data, check):
    original = reference()
    refs = original["results"]
    need(data["version"] == "0.35.0" and data["backend"] == "CUSTOM", "Expected vLLM custom")
    need(
        data["weights"] == original["weights_sha256"]
        and data["tokenizer"] == original["tokenizer_sha256"],
        "Long prompt inputs changed",
    )
    need(
        data["kv_mib"] == KV_MIB and data["dtype"] == "half" and data["graph"] is True,
        "Long prompt settings changed",
    )
    need(
        data["fa3_image"] == check["images"]["fa3"] and data["serving_source"] == check["source"],
        "Long prompt image changed",
    )
    need(
        data["changed"] == refs[0]["city_index"] == refs[1]["city_index"]
        and data["length"] == original["document_tokens"] + len(original["question_ids"])
        and data["documents"] == [r["document_sha256"] for r in refs],
        "Different 8K documents",
    )
    need(data["prompts"] == PROMPTS, "Changed full input IDs")
    prefix.validate(data)
    for row in data["results"]:
        need(row["output"] == refs[row["index"]]["answer_ids"], "Different retrieval tokens")
    return {
        "tokens": data["length"],
        "hits": [r["hits"] for r in data["results"]],
        "answers": [r["text"] for r in data["results"]],
    }


def run(args):
    original = reference()
    source = args.tokenizer / "tokenizer.json"
    need(suite.digest(source) == original["tokenizer_sha256"], "Use the Qwen3 tokenizer")
    need(suite.digest(args.model) == original["weights_sha256"], "Use the Qwen3 Q4_K_M GGUF")
    args.backend = "CUSTOM"
    args.projections = None
    args.packed_bf16 = False
    args.graph = True
    args.short_decode = False
    config = runner.options(args, "q4")
    config.update(
        max_model_len=prefix.LIMIT,
        max_num_batched_tokens=prefix.CHUNK,
        kv_cache_memory_bytes=KV_MIB << 20,
    )

    import vllm
    from tokenizers import Tokenizer
    from vllm import LLM, SamplingParams

    from kuda import _hip

    from .fa3_context import digest, make_documents

    tok = Tokenizer.from_file(str(source))
    docs, changed, suffix = make_documents(tok, original["document_tokens"])
    documents = [digest(doc) for doc in docs]
    need(
        documents == [r["document_sha256"] for r in original["results"]]
        and suffix == original["question_ids"],
        "Wrong tokens",
    )
    prompts = [doc + suffix for doc in docs]
    need([prefix.awq_demo.ids_digest(x) for x in prompts] == PROMPTS, "Changed prompts")
    llm = LLM(**config)
    try:
        params = SamplingParams(temperature=0.0, max_tokens=12, stop_token_ids=original["stop"])
        rows = prefix.exercise(llm, prompts, params)
        data = {
            "hardware": runner.hardware(),
            "version": vllm.__version__,
            "backend": args.backend,
            "dtype": config["dtype"],
            "graph": args.graph,
            "weights": original["weights_sha256"],
            "tokenizer": original["tokenizer_sha256"],
            "capacity": prefix.LIMIT,
            "page": prefix.PAGE,
            "chunk": prefix.CHUNK,
            "kv_mib": KV_MIB,
            "changed": changed,
            "length": len(prompts[0]),
            "documents": documents,
            "prompts": [prefix.awq_demo.ids_digest(x) for x in prompts],
            "results": rows,
            "serving_source": _hip.fingerprint(_hip.serving_sources()),
            "fa3_image": _hip._digest(_hip._image("fa3")),
        }
        prefix.validate(data)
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
