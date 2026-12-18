"""Exercise the RTX 4090 vLLM plugin with pinned Qwen2.5 inputs, or verify saved results."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

if __package__:
    from ._records import write_record
    from .verify_targets import DATA, ROOT, archived, fingerprints, read, require
else:
    from _records import write_record
    from verify_targets import DATA, ROOT, archived, fingerprints, read, require


GGUF = "qwen2.5-0.5b-instruct-q4_k_m.gguf"
WEIGHTS = {
    GGUF: "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db",
    "model.safetensors": "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe",
}
TOKENIZER = "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539"
KINDS = {"gguf": (GGUF, "half"), "bf16": ("model.safetensors", "bfloat16")}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(4 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def check(name, arguments, plugins):
    cmd = [
        sys.executable,
        str(ROOT.parent / "integration" / f"check_{name}.py"),
        *arguments,
        "--report",
    ]
    proc = subprocess.run(
        cmd,
        check=False,
        stdout=subprocess.PIPE,
        text=True,
        env={**os.environ, "VLLM_PLUGINS": plugins},
    )
    print(proc.stdout, flush=True)
    proc.check_returncode()
    marker = "KUDA_PREFIX " if name == "prefix" else "KUDA_HTTP "
    rows = [
        json.loads(line.split(marker, 1)[1]) for line in proc.stdout.splitlines() if marker in line
    ]
    require(len(rows) == 1, f"Missing or duplicated {name} report")
    return rows[0]


def collect(model, tokenizer, memory, *, fa3=False):
    from kuda._paths import target

    gguf = model.is_file()
    kind = "gguf" if gguf else "bf16"
    name, dtype = KINDS[kind]
    weights = model if gguf else model / name
    require(weights.name == name and sha256(weights) == WEIGHTS[name], "Wrong Qwen weights")
    require(gguf == bool(tokenizer), "Pass the matching tokenizer directory only with GGUF")
    require(sha256((tokenizer or model) / "tokenizer.json") == TOKENIZER, "Wrong tokenizer")
    hashes, compilers = {}, set()
    for module in sorted(fingerprints()):
        path = target(module, 89)
        meta = read(path.with_suffix(".json"))
        hashes[module] = sha256(path)
        require(meta["arch"] == 89 and hashes[module] == meta["sha256"], "Wrong CUDA image")
        compilers.add(meta["compiler"])
    require(len(compilers) == 1, "Mixed compilers")
    args = [str(model.resolve()), "--memory", str(memory), "--dtype", dtype]
    if fa3:
        args += ["--fa3"]
    if gguf:
        args += ["--tokenizer", str(tokenizer.resolve())]
    plugins = "kuda,gguf" if gguf else "kuda"
    return {
        "compiler": compilers.pop(),
        "cubin_sha256": hashes,
        "case": kind,
        "model_sha256": WEIGHTS[name],
        "tokenizer_sha256": TOKENIZER,
        "vllm_gguf_plugin": version("vllm-gguf-plugin") if gguf else None,
        "prefix": check("prefix", args, plugins),
        "http": check("server", [*args, "--prefix-cache"], plugins),
    }


def verify(row, images, *, fa3=False):
    kind = row["case"]
    require(kind in KINDS, "Unknown serving case")
    name, dtype = KINDS[kind]
    gguf = kind == "gguf"
    require(row["model_sha256"] == WEIGHTS[name] and row["tokenizer_sha256"] == TOKENIZER, "Inputs")
    require(row["vllm_gguf_plugin"] == ("0.0.5" if gguf else None), "GGUF plugin")
    modules = images["targets"]["sm_89"]["modules"]
    require(
        row["compiler"] == images["compiler"]
        and (images["sources"] == fingerprints() or (not fa3 and archived(images)))
        and row["cubin_sha256"] == {k: v["sha256"] for k, v in modules.items()},
        "Image mismatch",
    )
    prefix, http = row["prefix"], row["http"]
    require(prefix["gpu"] == "NVIDIA GeForce RTX 4090" and prefix["sm"] == [8, 9], "GPU")
    require(
        prefix["torch"] == "2.14.0+cu130"
        and prefix["cuda"] == "13.0"
        and prefix["vllm"] == "0.35.0",
        "Unexpected runtime",
    )
    require(prefix["dtype"] == http["dtype"] == dtype, "Wrong activation dtype")
    decode = "fa3_decode" if fa3 else "decode"
    require(prefix["attention"] == [decode, "prefill"], "Attention path")
    require(
        prefix["prompt_length"] == [447] * 4
        and prefix["cached_tokens"] == [432] * 4
        and prefix["chunk"] == 32,
        "Prefix reuse",
    )
    expected = ["Paris", "Tokyo", "Paris", "Rome"]
    require(
        [answer.strip().rstrip(".") for answer in prefix["answers"]] == expected, "Prefix answers"
    )
    tokens = prefix["cold"]
    require(
        tokens == prefix["warm"]
        and len(tokens) == 4
        and tokens[0] == tokens[2]
        and len({tuple(seq) for seq in tokens}) == 3
        and all(
            0 < len(seq) <= 8 and all(type(i) is int and 0 <= i < 151936 for i in seq)
            for seq in tokens
        ),
        "Cold/warm token disagreement",
    )
    require(
        http["stream"] == [False, True, True, False]
        and [a.strip().rstrip(".") for a in http["answers"]] == ["Paris"] * 4
        and http["prefix_cache"] is True
        and http["eager"] is False,
        "Concurrent chat and streaming",
    )
    traces = ["paged_prefill executed", f"paged_{decode} executed"]
    if gguf:
        traces.append("GGUF projection executed")
    require(http["traces"] == traces, "Worker trace")
    formats = [[5], [5, 5, 8], [8], [42], [62]] if gguf else []
    require(prefix["projections"] == http["projections"] == formats, "Projection paths")


def matrix():
    for kind in KINDS:
        rows = []
        for tool in ("kvcc", "nvcc"):
            row = read(DATA / "ada-serving" / f"{kind}-{tool}.json")
            require(row["case"] == kind and row["compiler"] == tool, "Mislabelled report")
            verify(row, read(DATA / f"{tool}.json"))
            rows.append(row)
        for key in ("prefix", "http"):
            require(rows[0][key] == rows[1][key], f"{kind} {key} differs across compilers")
        print(kind, "matched across both compilers, shared prefix and concurrent HTTP")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--capture", type=Path, help="New output JSON file")
    p.add_argument(
        "--model", type=Path, help="Pinned Qwen2.5-0.5B-Instruct directory or Q4_K_M file"
    )
    p.add_argument("--tokenizer", type=Path, help="Qwen2.5-0.5B-Instruct directory for GGUF only")
    p.add_argument("--images", type=Path, help="Output of verify_arch.py for this compiler")
    p.add_argument("--memory", type=float, default=0.43)
    p.add_argument("--fa3", action="store_true", help="Capture the FA3 paged path")
    a = p.parse_args()
    if a.capture:
        if not a.model or not a.images or a.capture.exists() or not 0 < a.memory < 1:
            p.error("Supply --model, --images, a valid memory fraction and a fresh --capture file")
        row = collect(a.model, a.tokenizer, a.memory, fa3=a.fa3)
        verify(row, read(a.images), fa3=a.fa3)
        write_record(a.capture, row)
    else:
        if a.model or a.tokenizer or a.images or a.fa3:
            p.error("Model and image options require --capture")
        matrix()


if __name__ == "__main__":
    main()
