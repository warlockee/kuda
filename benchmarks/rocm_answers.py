"""Score the 8B vLLM replies against the existing small bilingual FA3 fixture.

Offline scoring uses the saved response text. Supply the pinned tokenizer to
regenerate the short table of ID sequences missing from the TITAN V records.
"""

import argparse
from pathlib import Path

from . import fa3_quality, rocm_qwen
from ._records import write_record
from .rocm_qwen import need
from .verify_rocm import read

HERE = Path(__file__).resolve().parent
ROOT = HERE / "results/rocm-serving"
TOKENIZER = "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
RUNS = (
    "q4-vllm",
    "q4-vllm-auto",
    "q4-attention",
    "q4-projection",
    "q4-vllm-bf16",
    "q4-vllm-bf16-short",
    "q4-vllm-auto-bf16",
    "q6-vllm",
    "q6-vllm-auto",
    "q6-vllm-bf16",
    "q6-vllm-bf16-repeat",
    "q6-short-sync",
    "q6-stock-sync",
    "q6-split-sync",
)


def known():
    table = {}
    for tag in ("q4", "q6"):
        ref = read(HERE / "results/fa3" / f"answers-{tag}.json")
        need(
            ref["weights_sha256"] == rocm_qwen.MODELS[tag] and ref["tokenizer_sha256"] == TOKENIZER,
            "Different reference inputs",
        )
        for row, (case, _, target) in zip(ref["results"], fa3_quality.CASES, strict=True):
            original = row["previous"]
            need(
                row["case"] == case
                and row["target"] == target
                and fa3_quality.score(original["text"], target) == original["correct"],
                "Reference answer or scoring rule changed",
            )
            ids = tuple(original["ids"])
            need(table.setdefault(ids, original["text"]) == original["text"], "Conflicting answers")
    return table


def batches(directory):
    return {key: read(directory / f"{key}.json")["replies"] for key in RUNS}


def inventory(runs):
    return {tuple(row["ids"]) for pair in runs.values() for rows in pair for row in rows}


def decode_ids(tokenizer, ids, stop):
    body = ids[:-1] if ids[-1] in stop else ids
    return tokenizer.decode(list(body), skip_special_tokens=False)


def check_schema_text(tokenizer, stop, directory):
    data = read(directory / "q4-structured.json")
    for group in ("free", "constrained"):
        for row in data[group]:
            text = decode_ids(tokenizer, row["ids"], stop)
            need(text == row["text"], "Structured text does not decode from its token IDs")


def decode(tokenizer, directory):
    from tokenizers import Tokenizer

    need(rocm_qwen.digest(tokenizer) == TOKENIZER, "Different tokenizer")
    tok = Tokenizer.from_file(str(tokenizer))
    stop = [tok.token_to_id(name) for name in ("<|im_end|>", "<|endoftext|>")]
    check_schema_text(tok, stop, directory)
    table = known()
    added = []
    for ids in sorted(inventory(batches(directory))):
        text = decode_ids(tok, ids, stop)
        if ids in table:
            need(text == table[ids], "Reference decode mismatch")
        else:
            added.append({"ids": list(ids), "text": text})
    return {"tokenizer": TOKENIZER, "extra": added}


def verify(directory):
    runs = batches(directory)
    table = known()
    extra = read(directory / "reply-text.json")
    need(extra["tokenizer"] == TOKENIZER, "Different tokenizer for extra responses")
    missing = sorted(inventory(runs) - set(table))
    for seq, row in zip(missing, extra["extra"], strict=True):
        need(seq == tuple(row["ids"]) and type(row["text"]) is str, "Mismatched response")
        table[seq] = row["text"]
    result = {}
    for name, pair in runs.items():
        scores = []
        for batch in pair:
            score = 0
            for row, (case, _, target) in zip(batch, fa3_quality.CASES, strict=True):
                need(row["case"] == case, "Reordered task answers")
                score += fa3_quality.score(table[tuple(row["ids"])], target)
            scores.append(score)
        result[name] = scores
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tokenizer", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--runs", type=Path, default=ROOT)
    args = p.parse_args()
    write_record(args.output, decode(args.tokenizer, args.runs))
