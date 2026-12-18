"""Paired Qwen3-8B decode with automatic and fixed cache splits.

Choose one alternative from an independent synthetic read benchmark at
8,128 slots. Keep it fixed at both prompt lengths. Retain negative results.
"""

import argparse
import json
import random
import time
from pathlib import Path
from statistics import median

import torch

from kuda._fa3_decode import DecodeStep
from kuda.model import Decoder

if __package__:
    from . import fa3_context as context
    from . import fa3_kv, fa3_splits
    from . import fa3_models as models
    from . import fa3_replay as replay
    from ._records import write_record
    from .fixture import make
else:
    import fa3_context as context
    import fa3_kv
    import fa3_models as models
    import fa3_replay as replay
    import fa3_splits
    from _records import write_record
    from fixture import make

PROMPT = 8128
STEPS = 64
CAPACITY = PROMPT + STEPS
REPS = 12


def choose(path, mode, images):
    data = json.loads(path.read_bytes())
    if (
        data["device"] != torch.cuda.get_device_name()
        or data["images"] != images
        or data["suite_sha256"] != models.digest(Path(fa3_splits.__file__))
    ):
        raise ValueError("Wrong device, compiler or sweep")
    row = next(x for x in data["results"] if x["length"] == PROMPT and x["mode"] == mode)
    options = row["measurements"]
    if [x["splits"] for x in options] != list(fa3_splits.SPLITS):
        raise ValueError("Incomplete sweep")
    return min(options[1:], key=lambda x: median(x["us"]))["splits"]


def prepare(model, mode, count, prompt, smi):
    session = model.session(
        CAPACITY,
        graph=True,
        fa3_kv=mode,
        fa3_kv_splits=count,
        prefill_chunk_size=context.CHUNK,
    )
    if DecodeStep(session, 1, False).plan[0] != (count or 16):
        raise ValueError("Unexpected decode plan")
    original = model.blocks
    monitor = context.Monitored(original, smi)
    model.blocks = monitor
    try:
        first = session.prefill(prompt)
    finally:
        model.blocks = original
    if not first.isfinite().all() or session.length != PROMPT:
        raise ValueError("Incomplete prefill")
    return session, first, monitor.temps


def measure(sessions, cpu_ids, n, smi):
    tokens = torch.tensor(cpu_ids[n : n + STEPS], device="cuda").split(1)
    first = [0, 1] * (REPS // 2)
    random.Random(725).shuffle(first)
    baseline = [None, None]
    times, temps = [[], []], []
    for i, start in enumerate([0, 1] + first):
        temps.append(models.temperature(smi))
        for index in (start, 1 - start):
            session = sessions[index]
            session.rewind(n)
            torch.cuda.synchronize()
            a = time.perf_counter_ns()
            decisions = [session.step(token, copy=False).argmax(-1).item() for token in tokens]
            ms = (time.perf_counter_ns() - a) / 1e6
            if i >= 2:
                times[index].append(round(ms, 5))
            if baseline[index] is None:
                baseline[index] = decisions
            if (
                decisions != baseline[index]
                or session.length != n + STEPS
                or session.graph is None
                or ms <= 0
            ):
                raise ValueError("Unstable decisions, missing graph or timer error")
    scores = []
    for session, ids in zip(sessions, baseline, strict=True):
        models.temperature(smi)
        session.rewind(n)
        logits = torch.cat([session.step(x, copy=False).float().cpu() for x in tokens])
        if not logits.isfinite().all() or logits.argmax(1).tolist() != ids:
            raise ValueError("Nonfinite logits or inconsistent readback")
        scores.append(logits)
    row = {
        "prompt": n,
        "input_sha256": context.digest(cpu_ids[: n + STEPS]),
        "start_c": temps,
        "first": first,
        "top1": baseline,
        "ms": times,
    }
    fa3_kv.compare(row, scores[1], scores[0])
    print(
        n,
        "tok/s",
        [round(1000 * STEPS / median(ts), 2) for ts in times],
        "agreement",
        row["top1_equal"],
        "KL",
        row["mean_kl_nats"],
        flush=True,
    )
    return row


@torch.inference_mode()
def main(args):
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name() != "NVIDIA TITAN V":
        raise ValueError("Expose only TITAN V")
    root = args.root / "models"
    path = root / "Qwen3-8B-GGUF" / models.FILES[args.workload]
    tokenizer = root / "Qwen3-8B/tokenizer.json"
    images = replay.images()
    count = choose(args.sweep, args.mode, images)
    print(args.workload, args.mode, "auto vs", count, flush=True)
    data = {
        "sm": 70,
        "device": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "images": images,
        "suite_sha256": models.digest(Path(__file__)),
        "sweep_sha256": models.digest(args.sweep),
        "weights_sha256": models.digest(path),
        "tokenizer_sha256": models.digest(tokenizer),
        "workload": args.workload,
        "mode": args.mode,
        "capacity": CAPACITY,
        "prefill_chunk": context.CHUNK,
        "partitions": [16, count],
    }
    ids = make(tokenizer, 4096) * 2
    prompt = torch.tensor([ids[:PROMPT]], device="cuda")
    model = Decoder.load(path, device="cuda:0")
    a, first, ac = prepare(model, args.mode, 0, prompt, args.smi_index)
    b, other, bc = prepare(model, args.mode, count, prompt, args.smi_index)
    one, two = (s.cache[..., :PROMPT, :].view(torch.uint8) for s in (a, b))
    if not torch.equal(first, other) or not torch.equal(one, two):
        raise ValueError("The prompt logits or prefix cache changed")
    data["prefill_c"] = [ac, bc]
    data["identical_prompt"] = True
    data["cache_bytes"] = a.cache.nbytes
    # Complete the longer trial before rewinding into the common prefix.
    data["results"] = [measure((a, b), ids, n, args.smi_index) for n in (PROMPT, 2048)]
    write_record(args.output, data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("workload", choices=tuple(models.FILES))
    p.add_argument("mode", choices=("fp16", "fp8"))
    p.add_argument("sweep", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--smi-index", required=True, type=int)
    main(p.parse_args())
