"""Check long-context capacity with two documents differing by exactly one token.

Ask the question *after* prefill so its answer must use the resident KV.
The harness synchronizes and checks thermals every other layer during prefill.
This measures capacity and retrieval on a tiny synthetic fixture, not throughput.
"""

import argparse
import gc
from pathlib import Path

import torch
from tokenizers import Tokenizer

from kuda.model import Decoder

if __package__:
    from . import fa3_models as models
    from . import fa3_replay as replay
    from ._records import write_record
else:
    import fa3_models as models
    import fa3_replay as replay
    from _records import write_record

RESERVE = 64
CHUNK = 1024
CITIES = ("Oslo", "Rome")
LIMIT = 12
QUESTION = (
    "\nAccording to the approved register, what is the launch city for Project Lark? "
    "Reply with the city name alone.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
)


def make_documents(tokenizer, n):
    def ids(s):
        return tokenizer.encode(s, add_special_tokens=False).ids

    header = ids(
        "<|im_start|>system\nAnswer from the supplied archive.<|im_end|>\n"
        "<|im_start|>user\nRead the following archive before answering the question.\n"
    )
    records = (
        ids(f"Record {i:05d} lists a box of {i % 37 + 1} receipts in the storage annex.\n")
        for i in range(n)
    )
    prefix = header
    while len(prefix) < n // 3:
        prefix.extend(next(records))
    prefix += ids("Approved register entry. The launch city for Project Lark is")
    label = [ids(" " + city) for city in CITIES]
    if any(len(item) != 1 for item in label):
        raise ValueError("Expected single-token city labels")
    size = n - len(prefix) - 1
    rest = ids(".\n")
    for line in records:
        if len(rest) + len(line) > size:
            break
        rest.extend(line)
    rest.extend(ids("\n") * (size - len(rest)))
    docs = [prefix + item + rest for item in label]
    changes = [i for i, (a, b) in enumerate(zip(*docs, strict=True)) if a != b]
    if any(len(d) != n for d in docs) or changes != [len(prefix)]:
        raise ValueError("Expected one changed token in full-length documents")
    suffix = ids(QUESTION)
    if len(suffix) + LIMIT > RESERVE:
        raise ValueError("Question and answer do not fit")
    return docs, changes[0], suffix


def digest(ids):
    return replay.sha(replay.raw(torch.tensor(ids, dtype=torch.long)))


class Monitored(list):
    """Preserve layer order and bound the work submitted between thermal checks."""

    def __init__(self, blocks, index):
        super().__init__(blocks)
        self.index = index
        self.temps = []

    def __iter__(self):
        for i, layer in enumerate(super().__iter__()):
            if i % 2 == 0:
                torch.cuda.synchronize()
                self.temps.append(models.temperature(self.index))
                print(
                    "layer",
                    i,
                    "at",
                    self.temps[-1],
                    "C, reserved MiB",
                    torch.cuda.memory_reserved() // 2**20,
                    flush=True,
                )
            yield layer


def ask(session, tok, doc, idx, suffix, expected, smi):
    model = session.model
    orig = model.blocks
    monitor = Monitored(orig, smi)
    data = torch.tensor([doc], device=model.device)
    question = torch.tensor([suffix], device=model.device)
    torch.cuda.reset_peak_memory_stats()
    model.blocks = monitor
    try:
        anchor = session.prefill(data)
    finally:
        model.blocks = orig
    torch.cuda.synchronize()
    if not anchor.isfinite().all() or session.length != len(doc):
        raise ValueError("Invalid prefill")
    prefill_peak = torch.cuda.max_memory_allocated()
    prefill_reserved = torch.cuda.max_memory_reserved()
    del anchor
    models.temperature(smi)
    torch.cuda.reset_peak_memory_stats()
    # These tokens were absent from the uncompressed prompt. Extend reads
    # the prior document via the same FA3 cache as the generated answer.
    for part in question.split(4, dim=1):
        logits = session.extend(part)[:, -1]
    if session.length != len(doc) + len(suffix):
        raise ValueError("Question offsets did not advance")
    stop = [tok.token_to_id(s) for s in ("<|im_end|>", "<|endoftext|>")]
    answer = []
    for i in range(LIMIT):
        if not logits.isfinite().all():
            raise ValueError("Nonfinite prediction")
        token = logits.argmax(-1)
        answer.append(token.item())
        if answer[-1] in stop or i == LIMIT - 1:
            break
        logits = session.step(token, copy=False)
    text = tok.decode(answer[:-1] if answer[-1] in stop else answer, skip_special_tokens=False)
    correct = text.strip() == expected
    print(expected, repr(text), "exact", correct, "prefill MiB", prefill_peak // 2**20, flush=True)
    return {
        "document_sha256": digest(doc),
        "without_city_sha256": digest(doc[:idx] + doc[idx + 1 :]),
        "city_index": idx,
        "city_id": doc[idx],
        "expected": expected,
        "answer_ids": answer,
        "text": text,
        "correct": correct,
        "start_c": monitor.temps,
        "prefill_peak_bytes": prefill_peak,
        "prefill_reserved_bytes": prefill_reserved,
        "decode_peak_bytes": torch.cuda.max_memory_allocated(),
        "decode_reserved_bytes": torch.cuda.max_memory_reserved(),
        "tokens_in_cache": session.length,
    }


@torch.inference_mode()
def main(args):
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name() != "NVIDIA TITAN V":
        raise ValueError("Select the TITAN V alone")
    root = args.root / "models"
    path = root / "Qwen3-8B-GGUF" / models.FILES[args.workload]
    tokenizer = root / "Qwen3-8B/tokenizer.json"
    tok = Tokenizer.from_file(str(tokenizer))
    n = args.capacity - RESERVE
    documents, index, suffix = make_documents(tok, n)
    model = Decoder.load(path, device="cuda:0")
    cfg = model.cfg
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    resident = torch.cuda.memory_allocated()
    # This implementation materializes the entire embedding buffer. Avoid
    # launching an intentionally oversized FP16 control to prove a bound.
    hidden = cfg.width * n * 2
    entries = cfg.layers * 2 * cfg.kv_heads * args.capacity * cfg.dim
    need = entries * (2 if args.mode == "fp16" else 1) + hidden
    free, total = torch.cuda.mem_get_info()
    if need + 1024 * 2**20 > free:
        raise ValueError("Insufficient free GPU memory for these settings")
    session = model.session(args.capacity, graph=True, fa3_kv=args.mode, prefill_chunk_size=CHUNK)
    data = {
        "sm": 70,
        "device": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "images": replay.images(),
        "suite_sha256": models.digest(Path(__file__)),
        "weights_sha256": models.digest(path),
        "tokenizer_sha256": models.digest(tokenizer),
        "workload": args.workload,
        "mode": args.mode,
        "capacity": args.capacity,
        "document_tokens": n,
        "chunk_size": CHUNK,
        "max_length": cfg.max_length,
        "question_ids": suffix,
        "stop": [tok.token_to_id(s) for s in ("<|im_end|>", "<|endoftext|>")],
        "gpu_bytes": total,
        "weights_resident_bytes": resident,
        "hidden_bytes": hidden,
        "fp16_floor_bytes": resident + entries * 2 + hidden,
        "cache_bytes": session.cache.nbytes,
        "session_bytes": torch.cuda.memory_allocated() - resident,
        "results": [],
    }
    for doc, city in zip(documents, CITIES, strict=True):
        data["results"].append(ask(session, tok, doc, index, suffix, city, args.smi_index))
    write_record(args.output, data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("workload", choices=tuple(models.FILES))
    p.add_argument("output", type=Path)
    p.add_argument("--capacity", type=int, choices=(8192, 40960), required=True)
    p.add_argument("--mode", choices=("fp16", "fp8"), required=True)
    p.add_argument("--smi-index", type=int, required=True)
    main(p.parse_args())
