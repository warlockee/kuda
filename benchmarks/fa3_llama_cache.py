"""Pinned llama.cpp controls for fixed KV replay and the two-document test.

The subprocess loads libllama with its own GPU sampler. Only token IDs pass
through the pipes. Synchronization and thermal checks stay outside the timed
64-step decode. The controller does not run KUDA inference.
"""

import argparse
import json
import os
import re
import select
import subprocess
import tempfile
from pathlib import Path
from statistics import median

import torch
from tokenizers import Tokenizer

if __package__:
    from . import fa3_baseline as baseline
    from . import fa3_context as context
    from . import fa3_models as models
    from ._records import write_record
    from .fixture import make
else:
    import fa3_baseline as baseline
    import fa3_context as context
    import fa3_models as models
    from _records import write_record
    from fixture import make

CHUNK = 512
STEPS = 64


def environment(args, libraries, root):
    env = {
        k: os.environ[k] for k in ("CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER") if k in os.environ
    }
    env.update(PATH="/usr/bin:/bin", LANG="C.UTF-8", HOME=root, TMPDIR=root)
    if args.library_dir:
        env["LD_LIBRARY_PATH"] = os.pathsep.join(str(p.resolve()) for p in args.library_dir)
    info = subprocess.check_output(["ldd", args.runner.resolve()], env=env, text=True)
    linked = re.findall(r"(lib(?:llama|ggml)[^ ]*) => (.+?) \(0x[0-9a-f]+\)", info)
    if (
        any(k in info for k in ("not found", "libtorch", "libpython", "libkuda"))
        or {lib: models.digest(Path(p)) for lib, p in linked} != libraries
    ):
        raise ValueError("Unexpected llama.cpp libraries")
    return env


def attest(log, capacity, mode):
    kind = "q8_0" if mode == "q8_0" else "f16"
    patterns = (
        r"offloaded 37/37 layers to GPU",
        r"using device CUDA0 \(NVIDIA TITAN V\)",
        r"flash_attn\s*= enabled",
        r"setting backend sampler for seq_id 0",
        rf"\b{capacity} cells,\s+36 layers,.*K \({kind}\):.*V \({kind}\):",
    )
    if any(not re.search(pattern, log) for pattern in patterns):
        raise ValueError("Check device, offload, cache format and backend sampler")
    sizes = re.findall(r"CUDA0\s+(model|KV|compute) buffer size =\s*([0-9.]+) MiB", log)
    if {item[0] for item in sizes} != {"model", "KV", "compute"}:
        raise ValueError("Missing device buffer sizes")
    return {name: float(size) for name, size in sizes}


def command(proc, *args, length=None):
    if args:
        print(*args, file=proc.stdin, flush=True)
    if not select.select([proc.stdout], [], [], 180)[0]:
        raise TimeoutError("llama.cpp did not reply")
    line = proc.stdout.readline()
    if not line:
        raise RuntimeError("llama.cpp stopped")
    result = json.loads(line)
    if length is not None and result["length"] != length:
        raise ValueError("Unexpected cache position")
    return result


def begin(proc, prefix, smi):
    command(proc, "clear", length=0)
    temps = []
    for start in range(0, len(prefix), CHUNK):
        part = prefix[start : start + CHUNK]
        temps.append(models.temperature(smi))
        result = command(proc, "extend", start, len(part), *part, length=start + len(part))
        if len(temps) % 16 == 0:
            print("cached", result["length"], "start C", temps[-1], flush=True)
    return temps, result["id"]


def fixed(proc, ids, smi):
    prefix = len(ids) - STEPS
    temps, first = begin(proc, ids[:prefix], smi)
    timing, reference = [], None
    for i in range(-2, 6):
        temps.append(models.temperature(smi))
        row = command(proc, "replay", prefix, STEPS, *ids[prefix:], length=len(ids))
        if reference is None:
            reference = row["top1"]
        if reference != row["top1"] or len(reference) != STEPS or not row["ms"] > 0:
            raise ValueError("Unstable replay")
        if i >= 0:
            timing.append(row["ms"])
    print("fixed", prefix, round(STEPS * 1000 / median(timing), 2), "tok/s", flush=True)
    return {
        "prompt": prefix,
        "input_sha256": context.digest(ids),
        "start_c": temps,
        "first": first,
        "top1": reference,
        "ms": timing,
    }


def retrieve(proc, tok, doc, idx, expected, suffix, stop, smi):
    temps, _ = begin(proc, doc, smi)
    length = len(doc)
    temps.append(models.temperature(smi))
    for start in range(0, len(suffix), 4):
        part = suffix[start : start + 4]
        result = command(proc, "extend", length, len(part), *part, length=length + len(part))
        length += len(part)
    ids = [result["id"]]
    while len(ids) < context.LIMIT and ids[-1] not in stop:
        ids.append(command(proc, "extend", length, 1, ids[-1], length=length + 1)["id"])
        length += 1
    text = tok.decode(ids[:-1] if ids[-1] in stop else ids, skip_special_tokens=False)
    print(expected, repr(text), "length", length, flush=True)
    return {
        "document_sha256": context.digest(doc),
        "without_city_sha256": context.digest(doc[:idx] + doc[idx + 1 :]),
        "city_index": idx,
        "city_id": doc[idx],
        "expected": expected,
        "answer_ids": ids,
        "text": text,
        "correct": text.strip() == expected,
        "tokens_in_cache": length,
        "start_c": temps,
    }


def trial(args, path, libraries, mode, prompts, docs, tok, idx, suffix, stop):
    smi = args.smi_index
    print(args.workload, args.capacity, mode, flush=True)
    row = {"mode": mode, "start_c": baseline.cool(smi), "replay": [], "retrieval": []}
    need = args.capacity * 36 * 2 * 8 * 128 * (34 if mode == "q8_0" else 64) // 32
    if torch.cuda.mem_get_info()[0] < path.stat().st_size + need + 1024 * 2**20:
        raise ValueError("Insufficient room for model, cache and workspace")
    with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryFile(mode="w+") as log:
        env = environment(args, libraries, tmp)
        cmd = [args.runner.resolve(), path.resolve(), str(args.capacity), mode]
        with subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, env=env, text=True
        ) as proc:
            try:
                if command(proc) != {"ready": args.capacity}:
                    raise ValueError("Unexpected capacity")
                for prompt in prompts:
                    row["replay"].append(fixed(proc, prompt, smi))
                for doc, label in zip(docs, context.CITIES if docs else (), strict=True):
                    row["retrieval"].append(retrieve(proc, tok, doc, idx, label, suffix, stop, smi))
                proc.stdin.close()
                if proc.wait(timeout=60) or proc.stdout.read():
                    raise RuntimeError("Unexpected shutdown")
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=30)
                if proc.returncode:
                    log.seek(0)
                    print(log.read()[-1500:])
        log.seek(0)
        row["buffers_mib"] = attest(log.read(), args.capacity, mode)
        if row["buffers_mib"]["KV"] * 2**20 != need:
            raise ValueError("Unexpected KV size")
    return row


def main(args):
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name() != "NVIDIA TITAN V":
        raise ValueError("Select only TITAN V")
    root = args.root / "models"
    path = root / "Qwen3-8B-GGUF" / models.FILES[args.workload]
    tokenizer = root / "Qwen3-8B/tokenizer.json"
    tok = Tokenizer.from_file(str(tokenizer))
    docs, idx, suffix = context.make_documents(tok, args.capacity - context.RESERVE)
    stop = [tok.token_to_id(s) for s in ("<|im_end|>", "<|endoftext|>")]
    record = {
        **baseline.provenance(args.llama_source, args.runner),
        "source_sha256": models.digest(Path(__file__).with_name("llama_cache.cpp")),
        "suite_sha256": models.digest(Path(__file__)),
        "context_sha256": models.digest(Path(context.__file__)),
        "device": torch.cuda.get_device_name(),
        "sm": 70,
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "weights_sha256": models.digest(path),
        "tokenizer_sha256": models.digest(tokenizer),
        "workload": args.workload,
        "capacity": args.capacity,
        "chunk_size": CHUNK,
        "question_ids": suffix,
        "stop": stop,
        "results": [],
    }
    modes = ["q8_0"]
    prompts = []
    if args.capacity == 8192:
        modes = ["fp16", "q8_0", "q8_0", "fp16"]
        ids = make(tokenizer, 4096) * 2
        prompts = [ids[: n + STEPS] for n in (2048, 8128)]
    for i, mode in enumerate(modes):
        row = trial(
            args,
            path,
            record["libraries"],
            mode,
            prompts if i < 2 else prompts[::-1],
            docs if i < 2 else (),
            tok,
            idx,
            suffix,
            stop,
        )
        record["results"].append(row)
    write_record(args.output, record)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("workload", choices=tuple(models.FILES))
    p.add_argument("llama_source", type=Path)
    p.add_argument("runner", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--capacity", type=int, choices=(8192, 40960), required=True)
    p.add_argument("--smi-index", type=int, required=True)
    p.add_argument("--library-dir", type=Path, action="append", default=[])
    main(p.parse_args())
