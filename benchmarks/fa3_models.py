"""Paired resident Qwen3-8B and Whisper-small checks with local weights.

Use one visible GPU and one process per model. The two paths share weights
and have independent, equally sized caches and CUDA graphs. Startup, file
reads, graph capture and tokenization are excluded from the timings.
"""

import argparse
import gc
import hashlib
import random
import statistics
import subprocess
import time
from pathlib import Path

import torch

if __package__:
    from . import fa3_replay
    from ._records import write_record
else:
    import fa3_replay
    from _records import write_record

MODES = ("previous", "fa3")
FILES = {"q4": "Qwen3-8B-Q4_K_M.gguf", "q6": "Qwen3-8B-Q6_K.gguf"}
DECODE = 64


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def temperature(index):
    # Sample outside timed pairs. Bound the wait if the GPU cannot cool.
    if index is None:
        return None
    start, stop = time.monotonic(), 77
    while True:
        row = subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                str(index),
                "--query-gpu=name,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            timeout=10,
            text=True,
        )
        name, temp = row.strip().rsplit(", ", 1)
        if name != torch.cuda.get_device_name():
            raise ValueError("Check the physical nvidia-smi index")
        if int(temp) < stop:
            return int(temp)
        if time.monotonic() - start > 90:
            raise TimeoutError("GPU cooldown timed out")
        stop = 71
        time.sleep(2)


def paired(once, args):
    rounds = args.rounds
    # Half the pairs run FA3 first. No path has a systematic warm-cache lead.
    order = [0, 1] * (rounds // 2)
    random.Random(908).shuffle(order)
    samples = {name: [] for name in MODES}
    expected, temperatures = {}, []
    for i, first in enumerate([0, 1] + order):
        temperatures.append(temperature(args.smi_index))
        for j in (first, 1 - first):
            key = MODES[j]
            torch.cuda.synchronize()
            times, output = once(j)
            if expected.setdefault(key, output) != output or not all(t > 0 for t in times):
                raise ValueError(f"Unstable output or invalid latency for {key}")
            if i >= 2:
                samples[key].append([round(t, 5) for t in times])
    return {"first": order, "ms": samples, "start_c": temperatures}, expected


def elapsed(t):
    torch.cuda.synchronize()
    return (time.perf_counter_ns() - t) / 1e6


def summarize(row):
    for key in MODES:
        vals = [round(statistics.median(col), 3) for col in zip(*row["ms"][key])]
        print(row["case"], key, dict(zip(row["metrics"], vals)), flush=True)
    return row


def decoder(model, tokenizer, length, args):
    if __package__:
        from .fixture import make
    else:
        from fixture import make

    tokens = make(tokenizer, length + DECODE)
    all_ids = torch.tensor(tokens, device="cuda", dtype=torch.long)
    prompt, steps = all_ids[:length][None], all_ids[length:].split(1)
    contexts = [
        model.session(length + DECODE, graph=True, prefill_graph=True, fa3=use)
        for use in (False, True)
    ]

    def once(j):
        ctx = contexts[j]
        a = time.perf_counter_ns()
        x = ctx.prefill(prompt)
        outputs = [x.argmax(-1).item()]
        b = time.perf_counter_ns()
        for token in steps:
            logits = ctx.step(token, copy=False)
            outputs.append(logits.argmax(-1).item())
        c = time.perf_counter_ns()
        if not torch.isfinite(logits).all() or not torch.isfinite(x).all():
            raise ValueError("Nonfinite logits")
        return [(b - a) / 1e6, (c - b) / 1e6, (c - a) / 1e6], outputs

    timing, outputs = paired(once, args)
    a, b = [ctx.prefill(prompt).float() for ctx in contexts]
    return summarize(
        {
            "case": length,
            "input_sha256": fa3_replay.sha(fa3_replay.raw(all_ids)),
            "decode_steps": DECODE,
            "metrics": ["first", "decode", "total"],
            "top1_equal": sum(x == y for x, y in zip(*outputs.values())),
            "top1": outputs,
            "max_logit_abs_first": (a - b).abs().max().item(),
            "prefill_graphs": [ctx.prefill_graph.captures for ctx in contexts],
            **timing,
        }
    )


def speech(pipe, language, args):
    from kuda.media import read_audio
    from kuda.whisper import WhisperSession

    if __package__:
        from .media import REFERENCE, errors
    else:
        from media import REFERENCE, errors

    clip, reference = (
        ("aishell.wav", "甚至出现交易几乎停滞的情况")
        if language == "zh"
        else ("jfk.flac", REFERENCE)
    )
    path = args.root / "data" / clip
    audio = read_audio(path)
    mel, _ = pipe.prepare(audio)
    contexts = [WhisperSession(pipe.model, language, graph=True, fa3=use) for use in (False, True)]

    def once(j):
        ctx = contexts[j]
        a = time.perf_counter_ns()
        ctx.encoder_graph(ctx._encode, mel)
        encoder = elapsed(a)
        a = time.perf_counter_ns()
        ids = ctx.generate(mel)
        model = elapsed(a)
        a = time.perf_counter_ns()
        full = ctx.generate(pipe.prepare(audio)[0])
        text = pipe.decode(full)
        e2e = elapsed(a)
        if not torch.equal(ids, full):
            raise ValueError("Audio preprocessing changed tokens")
        return [encoder, model, e2e], (ids.tolist()[0], text)

    timing, results = paired(once, args)
    quality = {k: errors(reference, text, language) for k, (_, text) in results.items()}
    if results["previous"] != results["fa3"] or any(q["errors"] for q in quality.values()):
        raise AssertionError(quality)
    return summarize(
        {
            "case": language,
            "input_sha256": digest(path),
            "sample_count": len(audio),
            "metrics": ["encoder_and_cross_kv", "model", "waveform_to_text"],
            "ids": {k: ids for k, (ids, _) in results.items()},
            "quality": quality,
            "encoder_calls": [ctx.encoder_calls for ctx in contexts],
            "encoder_graphs": [ctx.encoder_graph.captures for ctx in contexts],
            **timing,
        }
    )


@torch.inference_mode()
def main(args):
    if torch.cuda.device_count() != 1 or args.rounds < 2 or args.rounds % 2:
        raise ValueError("Use one visible GPU and an even number of rounds")
    models = args.root / "models"
    record = {
        "sm": int("".join(map(str, torch.cuda.get_device_capability()))),
        "device": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "images": fa3_replay.images(),
        "suite_sha256": digest(Path(__file__)),
        "workload": args.workload,
        "rounds": args.rounds,
        "results": [],
    }
    if args.workload == "whisper":
        import transformers

        from kuda.media import SpeechToText

        folder = models / "whisper-small"
        record["weights_sha256"] = digest(folder / "model.safetensors")
        record["transformers"] = transformers.__version__
        pipe = SpeechToText(folder)
        for lang in ("en", "zh"):
            record["results"].append(speech(pipe, lang, args))
    else:
        from kuda.model import Decoder

        path = models / "Qwen3-8B-GGUF" / FILES[args.workload]
        tokenizer = models / "Qwen3-8B/tokenizer.json"
        record["weights_sha256"] = digest(path)
        record["tokenizer_sha256"] = digest(tokenizer)
        model = Decoder.load(path, device="cuda:0")
        cfg = model.cfg
        if (cfg.family, cfg.layers, cfg.heads, cfg.kv_heads, cfg.dim) != ("qwen3", 36, 32, 8, 128):
            raise ValueError("Expected Qwen3-8B")
        for length in (128, 1024, 2048):
            record["results"].append(decoder(model, tokenizer, length, args))
            gc.collect()
            torch.cuda.empty_cache()
    write_record(args.output, record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Folder containing local models/ and data/")
    parser.add_argument("workload", choices=(*FILES, "whisper"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--smi-index", type=int, help="Physical index for optional cooldowns")
    parser.add_argument("--rounds", type=int, default=12)
    main(parser.parse_args())
