"""Alternate fresh FP16-cache decode sessions on one TITAN V.

Four launch pairs per GGUF. Each engine goes first twice. Choose the
partition count before the crossover, using the independent NVCC read sweep.
Each worker owns exactly one model, then exits to release its CUDA state.
"""

import argparse
import json
import multiprocessing
import time
from pathlib import Path
from statistics import median

import torch

if __package__:
    from . import fa3_baseline as baseline
    from . import fa3_context as context
    from . import fa3_llama_cache as control
    from . import fa3_models as models
    from . import fa3_partitions as partitions
    from . import fa3_replay as replay
    from ._records import write_record
    from .fixture import make
else:
    import fa3_baseline as baseline
    import fa3_context as context
    import fa3_llama_cache as control
    import fa3_models as models
    import fa3_partitions as partitions
    import fa3_replay as replay
    from _records import write_record
    from fixture import make


HERE = Path(__file__).resolve().parent
PROMPT, STEPS = 8128, 64
ORDER = ("kuda", "llama", "llama", "kuda", "llama", "kuda", "kuda", "llama")


def cache_identity():
    from kuda._paths import SRC, bridge_path, target

    modules = {}
    for unit in sorted(SRC.glob("*.cu")):
        image = target(unit.stem, 70)
        stamp = json.loads(image.with_suffix(".json").read_bytes())
        digest = models.digest(image)
        if stamp["compiler"] != "nvcc" or stamp["sha256"] != digest:
            raise ValueError(f"Unexpected {unit.stem} binary")
        modules[unit.stem] = digest
    return {"modules": modules, "bridge": models.digest(bridge_path())}


@torch.inference_mode()
def kuda(path, ids, splits, smi):
    from kuda.model import Decoder

    start = baseline.cool(smi)
    sequence = torch.tensor(ids, device="cuda")
    model = Decoder.load(path, device="cuda:0")
    session, logits, prefix_temps = partitions.prepare(
        model, "fp16", splits, sequence[:PROMPT][None], smi
    )
    continuation = sequence[PROMPT:].split(1)
    timed, temps = [], []
    reference = None
    for iteration in range(-2, 6):
        temps.append(models.temperature(smi))
        session.rewind(PROMPT)
        torch.cuda.synchronize()
        tick = time.perf_counter_ns()
        decisions = [session.step(x, copy=False).argmax(-1).item() for x in continuation]
        elapsed = (time.perf_counter_ns() - tick) / 1e6
        if reference is None:
            reference = decisions
        if (
            reference != decisions
            or session.length != len(ids)
            or session.graph is None
            or elapsed <= 0
        ):
            raise ValueError("Inconsistent KUDA replay")
        if iteration >= 0:
            timed.append(round(elapsed, 5))
    return {
        "start_c": start,
        "prefill_c": prefix_temps,
        "trial_c": temps,
        "first": logits.argmax(-1).item(),
        "top1": reference,
        "ms": timed,
        "cache_bytes": session.cache.nbytes,
    }


def llama(args, path, ids, libraries):
    # Reuse the clean subprocess, linkage checks, GPU greedy sampler and timers.
    trial = control.trial(args, path, libraries, "fp16", [ids], [], None, None, None, None)
    (row,) = trial["replay"]
    temps = row["start_c"]
    return {
        "start_c": trial["start_c"],
        "prefill_c": temps[:-8],
        "trial_c": temps[-8:],
        "first": row["first"],
        "top1": row["top1"],
        "ms": row["ms"],
        "cache_bytes": int(trial["buffers_mib"]["KV"] * 2**20),
    }


def worker(args, path, tokenizer, engine, meta, target):
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name() != "NVIDIA TITAN V":
        raise ValueError("Expose only TITAN V")
    ids = make(tokenizer, 4096) * 2
    if len(ids) != args.capacity:
        raise ValueError("Expected 8,192 input IDs")
    if engine == "llama":
        row = llama(args, path, ids, meta["libraries"])
    else:
        if replay.images() != meta["images"] or cache_identity() != meta["cache"]:
            raise ValueError("Changed KUDA images")
        row = kuda(path, ids, meta["splits"], args.smi_index)
    if context.digest(ids) != meta["input_sha256"]:
        raise ValueError("Changed input")
    write_record(target, {"engine": engine, **row})


def main(args):
    if args.output.exists():
        raise ValueError("Use a new output file")
    args.capacity = PROMPT + STEPS
    root = args.root / "models"
    path = root / "Qwen3-8B-GGUF" / models.FILES[args.workload]
    tokenizer = root / "Qwen3-8B/tokenizer.json"
    images = replay.images()
    if images["compiler"] != "nvcc":
        raise ValueError("Use the NVCC cache")
    splits = partitions.choose(args.sweep, "fp16", images)
    meta = {
        **baseline.provenance(args.llama_source, args.runner),
        "source_sha256": models.digest(HERE / "llama_cache.cpp"),
        "suite_sha256": models.digest(Path(__file__)),
        "helpers": {
            name: models.digest(HERE / name)
            for name in ("fa3_llama_cache.py", "fa3_partitions.py", "fa3_models.py", "fixture.py")
        },
        "device": torch.cuda.get_device_name(),
        "sm": 70,
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "images": images,
        "cache": cache_identity(),
        "workload": args.workload,
        "weights_sha256": models.digest(path),
        "tokenizer_sha256": models.digest(tokenizer),
        "input_sha256": context.digest(make(tokenizer, 4096) * 2),
        "sweep_sha256": models.digest(args.sweep),
        "mode": "fp16",
        "splits": splits,
        "capacity": args.capacity,
        "prompt": PROMPT,
        "chunks": {"kuda": context.CHUNK, "llama": control.CHUNK},
        "warmups": 2,
        "trials": 6,
    }
    # Keep each launch for diagnostics if a later measurement fails.
    scratch = args.output.with_name(args.output.name + ".sessions")
    scratch.mkdir()
    ctx = multiprocessing.get_context("spawn")
    plan = ORDER if args.workload == "q4" else ORDER[4:] + ORDER[:4]
    results = []
    for index, engine in enumerate(plan):
        target = scratch / f"{index}-{engine}.json"
        print(args.workload, index + 1, engine, flush=True)
        process = ctx.Process(target=worker, args=(args, path, tokenizer, engine, meta, target))
        process.start()
        process.join()
        if process.exitcode:
            raise RuntimeError(f"Launch {index} failed with code {process.exitcode}")
        row = json.loads(target.read_bytes())
        print(engine, "tok/s", round(STEPS * 1000 / median(row["ms"]), 2), flush=True)
        results.append(row)
    if meta["weights_sha256"] != models.digest(path) or meta["tokenizer_sha256"] != models.digest(
        tokenizer
    ):
        raise ValueError("Inputs changed during crossover")
    write_record(args.output, {**meta, "results": results})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("workload", choices=("q4", "q6"))
    parser.add_argument("llama_source", type=Path)
    parser.add_argument("runner", type=Path)
    parser.add_argument("sweep", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--smi-index", type=int, required=True)
    parser.add_argument("--library-dir", type=Path, action="append", default=[])
    main(parser.parse_args())
