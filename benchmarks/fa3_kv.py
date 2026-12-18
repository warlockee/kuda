"""Measure resident KV storage, PyTorch peak allocation and cached Qwen3 decoding.

All paths use KUDA FA3 prefill on a fresh session. Decode sees the same
teacher-forced continuation each time. Prefix replay is excluded. A second
pass reverses mode order. Compare full-vocabulary logits on the CPU only
after collecting peak memory and wall time.
"""

import argparse
import gc
import time
from pathlib import Path
from statistics import median

import torch

from kuda.model import Decoder

if __package__:
    from . import fa3_models as models
    from . import fa3_replay as reference
    from ._records import write_record
    from .fixture import make
else:
    import fa3_models as models
    import fa3_replay as reference
    from _records import write_record
    from fixture import make

MODES = ("legacy", "fp16", "fp8")
CAPACITY = 8192
STEPS = 64


def run(model, method, inputs, index):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    resident = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    session = model.session(
        CAPACITY, graph=True, fa3=True, fa3_kv=None if method == "legacy" else method
    )
    delta = torch.cuda.memory_allocated() - resident
    length = inputs.numel() - STEPS
    steps = inputs[length:].split(1)
    temp = [models.temperature(index)]
    torch.cuda.synchronize()
    first = session.prefill(inputs[:length][None])
    if not torch.isfinite(first).all():
        raise ValueError("Nonfinite prefill")
    anchor = first.float().cpu()
    del first
    prefill_peak = torch.cuda.max_memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    decisions = None
    ms = []
    for i in range(-2, 6):
        temp.append(models.temperature(index))
        session.rewind(length)
        torch.cuda.synchronize()
        a = time.perf_counter_ns()
        chosen = []
        for token in steps:
            logits = session.step(token, copy=False)
            chosen.append(logits.argmax(-1).item())
        b = time.perf_counter_ns()
        if i >= 0:
            ms.append(round((b - a) / 1e6, 5))
        if decisions is None:
            decisions = chosen
        if decisions != chosen or session.length != length + STEPS:
            raise ValueError("Unstable cache replay")
    decode_peak = torch.cuda.max_memory_allocated()
    if session.graph is None or session.prefill_graph.captures:
        raise ValueError("Expected captured decode and eager prefill")
    session.rewind(length)
    scores = torch.cat([session.step(t, copy=False).float().cpu() for t in steps])
    if not scores.isfinite().all() or scores.argmax(1).tolist() != decisions:
        raise ValueError("Unstable or nonfinite logits")
    row = {
        "mode": method,
        "start_c": temp,
        "cache_bytes": session.cache.nbytes,
        "session_bytes": delta,
        "model_and_inputs_bytes": resident,
        "prefill_peak_bytes": prefill_peak,
        "decode_peak_bytes": decode_peak,
        "ms": ms,
        "top1": decisions,
        "first": anchor.argmax().item(),
    }
    print(
        method,
        length,
        "cache MiB",
        row["cache_bytes"] // 2**20,
        "prefill/decode peak MiB",
        prefill_peak // 2**20,
        decode_peak // 2**20,
        "tok/s",
        round(STEPS * 1000 / median(ms), 2),
        flush=True,
    )
    return row, anchor, scores


def compare(row, outputs, ref):
    delta = (outputs.double() - ref.double()).abs()
    a, b = ref.double().log_softmax(1), outputs.double().log_softmax(1)
    row["max_logit_abs"] = delta.amax().item()
    row["mean_logit_abs"] = delta.mean().item()
    row["top1_equal"] = int((outputs.argmax(1) == ref.argmax(1)).sum())
    # KL(P_legacy || P_mode), averaged across the 64 decode positions.
    row["mean_kl_nats"] = float((a.exp() * (a - b)).sum(1).mean())


@torch.inference_mode()
def main(args):
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name() != "NVIDIA TITAN V":
        raise ValueError("Expose the TITAN V alone")
    root = args.root / "models"
    path = root / "Qwen3-8B-GGUF" / models.FILES[args.workload]
    tokenizer = root / "Qwen3-8B/tokenizer.json"
    # Repeat a 4096-token fixture for the full-capacity stress case.
    ids = (make(tokenizer, 4096) * 2)[: args.prompt + STEPS]
    data = {
        "sm": 70,
        "device": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "images": reference.images(),
        "suite_sha256": models.digest(Path(__file__)),
        "weights_sha256": models.digest(path),
        "tokenizer_sha256": models.digest(tokenizer),
        "workload": args.workload,
        "capacity": CAPACITY,
        "prompt": args.prompt,
        "steps": STEPS,
        "results": [],
    }
    inputs = torch.tensor(ids, device="cuda", dtype=torch.long)
    data["input_sha256"] = reference.sha(reference.raw(inputs))
    model = Decoder.load(path, device="cuda:0")
    data["geometry"] = [model.cfg.layers, model.cfg.kv_heads, model.cfg.dim]
    anchor, ref = None, None
    seen = {}
    for method in (*MODES, *reversed(MODES)):
        row, first, outputs = run(model, method, inputs, args.smi_index)
        if ref is None:
            ref, anchor = outputs, first
        if not torch.equal(first, anchor):
            raise ValueError("Cache mode changed prompt logits")
        if seen.setdefault(method, row["top1"]) != row["top1"]:
            raise ValueError("Decision drift in reversed session")
        row["identical_prompt_logits"] = True
        compare(row, outputs, ref)
        print("top-1", row["top1_equal"], "KL", row["mean_kl_nats"], flush=True)
        data["results"].append(row)
    write_record(args.output, data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("workload", choices=tuple(models.FILES))
    p.add_argument("output", type=Path)
    p.add_argument("--smi-index", required=True, type=int)
    p.add_argument("--prompt", type=int, choices=(2048, 8128), default=2048)
    main(p.parse_args())
