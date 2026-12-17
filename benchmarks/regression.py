"""Replay published token decisions against one or more local GGUF checkpoints."""

import argparse
import gc
import hashlib
import json
from pathlib import Path

import torch

from kuda import Decoder


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check(output, expected, label):
    if output != expected:
        pos = next(
            (i for i, (a, b) in enumerate(zip(output, expected)) if a != b),
            min(len(output), len(expected)),
        )
        raise ValueError(f"{label} diverged at position {pos}")
    return {
        "case": label,
        "matched": len(output),
        "sha256": hashlib.sha256(json.dumps(output, separators=(",", ":")).encode()).hexdigest(),
    }


@torch.inference_mode()
def replay(model_path, root):
    name = model_path.name
    manifest = load(root / "manifest.json")
    entry = manifest["checkpoints"][name]
    if model_path.stat().st_size != entry["bytes"]:
        raise ValueError(f"File size differs for {name}. Verify the model digest first.")
    model = Decoder.load(model_path)
    cases = []
    for sub, size, fixture in [("sampler", 128, entry["fixture"]), ("long", 1024, "qwen-1024")]:
        log = root / sub / "runs" / (model_path.stem + "-kuda.jsonl")
        if not log.is_file() and sub == "long":
            continue
        measured = [json.loads(s) for s in log.read_text().splitlines()]
        reference = next(x["top1"] for x in measured if x["iteration"] == 0)
        ids = [int(t) for t in (root / "fixtures" / (fixture + ".ids")).read_text().split()]
        if len(ids) != size + 64 or min(ids) < 0 or max(ids) >= model.vocab:
            raise ValueError("Invalid fixture or vocabulary mismatch")
        session = model.session(256 if size == 128 else 1280, prefill_graph=True)
        tokens = torch.tensor(ids, device=session.device)
        output = [session.prefill(tokens[None, :size]).argmax(-1).item()]
        for item in tokens[size:].split(1):
            output.append(session.step(item, copy=False).argmax(-1).item())
        cases.append(check(output, reference, sub))
        del session
    for f in sorted((root / "generation").glob("*.json")):
        d = load(f)
        if d["model"] != name:
            continue
        expected = next(x["top1"] for x in d["kuda"]["runs"] if x["iteration"] == 0)
        session = model.session(256)
        token = session.prefill(torch.tensor([d["prompt_ids"]], device=session.device)).argmax(-1)
        actual = [token.item()]
        while actual[-1] not in d["stop"] and len(actual) < d["limit"]:
            token = session.step(token, copy=False).argmax(-1)
            actual.append(token.item())
        cases.append(check(actual, expected, "generate-" + d["task"]))
        del session
    return {"model": name, "checks": cases}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("files", nargs="+", type=Path)
    p.add_argument("--results", type=Path, default=Path(__file__).parent / "results/titan-v")
    args = p.parse_args()
    reports = []
    for model in args.files:
        reports.append(replay(model, args.results))
        gc.collect()
        torch.cuda.empty_cache()
    print(json.dumps(reports, indent=2))


if __name__ == "__main__":
    main()
