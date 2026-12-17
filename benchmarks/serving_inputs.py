"""Check local Qwen2.5-7B serving inputs without loading models on a GPU."""

import argparse
import hashlib
import json
from pathlib import Path

if __package__:
    from ._records import write_record
    from .verify_serving import ROOT, read, require
else:
    from _records import write_record
    from verify_serving import ROOT, read, require

MODEL = "Qwen2.5-7B-Instruct"
ORIGINAL = MODEL + "-Q4_K_M.gguf"
TOKENIZER = ["config.json", "tokenizer.json", "tokenizer_config.json"]


def fingerprint(path, payload=None):
    whole = hashlib.sha256()
    data = hashlib.sha256()
    with path.open("rb") as f:
        if payload is not None:
            whole.update(f.read(payload))
        while block := f.read(8 << 20):
            whole.update(block)
            if payload is not None:
                data.update(block)
        result = {"bytes": f.tell(), "sha256": whole.hexdigest()}
    if payload is not None:
        result["payload_sha256"] = data.hexdigest()
    return result


def measure(original, q4, tokenizer, awq, gptq):
    from kuda._index import ModelReader

    baseline = read(ROOT / "titan-v/manifest.json")["checkpoints"][ORIGINAL]
    readers = [ModelReader(str(p)) for p in (original, q4)]
    original_info, q4_info = [
        fingerprint(path, int(r.data_offset)) for path, r in zip((original, q4), readers)
    ]
    require(
        all(original_info[k] == baseline[k] for k in ("bytes", "sha256")), "Original GGUF mismatch"
    )
    require(original_info["payload_sha256"] == q4_info["payload_sha256"], "GGUF payload changed")

    def table(r):
        return [
            (t.name, int(t.tensor_type), int(t.n_bytes), int(t.data_offset - r.data_offset))
            for t in r.tensors
        ]

    require(table(readers[0]) == table(readers[1]), "GGUF directory changed")
    changes = 0
    for source, dest in zip(readers[0].tensors, readers[1].tensors):
        dims = list(source.shape)
        while len(dims) > 1 and dims[-1] == 1:
            dims.pop()
        require(dims == list(dest.shape), "Normalized tensor has the wrong shape")
        changes += int(len(dims) != len(source.shape))
    data = {
        "original": original_info,
        "q4": q4_info,
        "ranks_trimmed": changes,
        "tokenizer": {key: fingerprint(tokenizer / key) for key in TOKENIZER},
    }

    # GPTQ stores the same tokenizer with different serialization.
    # Keep each raw digest and compare the complete parsed object as well.
    def canonical(directory):
        obj = read(directory / "tokenizer.json")
        blob = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    data["canonical_tokenizer_sha256"] = canonical(tokenizer)
    for fmt, directory in (("awq", awq), ("gptq", gptq)):
        index = "model.safetensors.index.json"
        config = read(directory / "config.json")["quantization_config"]
        require(config["quant_method"] == fmt and config["bits"] == 4, "Wrong INT4 checkpoint")
        shards = sorted(set(read(directory / index)["weight_map"].values()))
        require(
            shards and all(Path(s).name == s and s.endswith(".safetensors") for s in shards),
            "Invalid shard list",
        )
        data[fmt] = {key: fingerprint(directory / key) for key in [*TOKENIZER, index, *shards]}
        require(
            canonical(directory) == data["canonical_tokenizer_sha256"],
            "Different tokenizer",
        )
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("original", "q4", "tokenizer", "awq", "gptq"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--record", type=Path, default=ROOT / "titan-v/serving/inputs.json")
    p.add_argument("--write", action="store_true", help="Publish a new, non-overwriting record")
    args = p.parse_args()
    data = measure(args.original, args.q4, args.tokenizer, args.awq, args.gptq)
    if args.write:
        write_record(args.record, data)
    require(data == json.loads(args.record.read_text(encoding="utf-8")), "Input digest mismatch")
    print(
        "Verified Qwen2.5-7B GGUF payload, tokenizer, AWQ and GPTQ weights.",
        data["ranks_trimmed"],
        "tensor ranks trimmed.",
    )


if __name__ == "__main__":
    main()
