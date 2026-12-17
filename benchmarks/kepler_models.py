"""Compare top-1 IDs on fixed GGUF inputs using the Kepler PTX replay path."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import tempfile
from hashlib import sha256
from pathlib import Path

if __package__:
    from ._records import write_record
    from .kepler_replay import LABEL, ReplayDevice, prepare
    from .verify_kepler import require
    from .verify_replay import RECORD, check
else:
    from _records import write_record
    from kepler_replay import LABEL, ReplayDevice, prepare
    from verify_kepler import require
    from verify_replay import RECORD, check

TITAN = Path(__file__).resolve().parent / "results/titan-v"
OUT = RECORD.parent / "kepler-models"
PROMPT = 128


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def inputs(name):
    manifest = load(TITAN / "manifest.json")
    info = manifest["checkpoints"][name]
    fixture = info["fixture"]
    raw = (TITAN / "fixtures" / f"{fixture}.ids").read_bytes()
    digest = sha256(raw).hexdigest()
    require(digest == manifest["fixtures"][fixture]["sha256"], "Prompt changed")
    ids = list(map(int, raw.split()))
    require(len(ids) == 192, "Expected 128 input and 64 fixed continuation tokens")
    return info, ids, digest


def run(toolkit, weights, folder):
    import numpy as np

    from kuda.kepler.model import Model

    info, ids, prompt_sha = inputs(weights.name)
    require(weights.stat().st_size == info["bytes"], "Weight size mismatch")
    digest = sha256()
    with weights.open("rb") as stream:
        while block := stream.read(8 << 20):
            digest.update(block)
    require(digest.hexdigest() == info["sha256"], "Weight hash mismatch")
    meta = prepare(toolkit, 30, 70, folder)
    model = Model(weights)
    predictions = []
    losses = []
    with ReplayDevice(0, folder) as device:
        session = model.session(device, len(ids))
        for i, t in enumerate(ids):
            scores = session.step(t, logits=i >= PROMPT - 1)
            if scores is None:
                continue
            predictions.append(int(scores.argmax()))
            if i + 1 < len(ids):
                logits = scores.astype(np.float64)
                peak = logits.max()
                loss = peak - logits[ids[i + 1]] + math.log(np.exp(logits - peak).sum())
                require(math.isfinite(loss), "Nonfinite loss")
                losses.append(float(loss))
    return {
        **meta,
        "model": weights.name,
        "sha256": digest.hexdigest(),
        "fixture_sha256": prompt_sha,
        "top1": predictions,
        "nll": losses,
    }


def compare(row, meta):
    name = row["model"]
    require(row["evidence"] == LABEL, "Replay label missing")
    for key in (
        "compute",
        "toolkit",
        "ptx_sha256",
        "executed_sha256",
        "executed_sm",
        "gpu",
        "cuda_driver_api",
        "native_targets_sharing_ptx",
    ):
        require(row[key] == meta[key], f"Replay metadata mismatch: {key}")
    require(row["source_sha256"] == load(RECORD)["source_sha256"], "Wrong source")
    info, _, prompt_sha = inputs(name)
    require(
        row["sha256"] == info["sha256"] and row["fixture_sha256"] == prompt_sha, "Mismatched input"
    )
    ids = row["top1"]
    require(len(ids) == 65 and all(type(t) is int and t >= 0 for t in ids), "Invalid token stream")
    require(
        len(row["nll"]) == 64 and all(math.isfinite(x) and x >= 0 for x in row["nll"]),
        "Invalid losses",
    )
    quality = load(TITAN / "quality" / (Path(name).stem + ".json"))
    result = {"model": name, "mean_nll": round(statistics.mean(row["nll"]), 6)}
    for backend in ("llama", "kuda"):
        path = TITAN / "runs" / f"{Path(name).stem}-{backend}.jsonl"
        reference = [json.loads(x) for x in path.read_text().splitlines()]
        observed = [r["top1"] for r in reference if r["iteration"] >= 0]
        require(
            len(observed) == 9 and all(a == observed[0] and len(a) == 65 for a in observed),
            "Unstable baseline",
        )
        result[backend + "_differences"] = [
            i for i, (x, y) in enumerate(zip(ids, observed[0])) if x != y
        ]
        result[backend + "_mean_nll"] = quality[backend]["mean_nll"]
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--toolkit", type=Path, help="CUDA 10.2 root for measurement on a TITAN V")
    p.add_argument("--model", type=Path, help="Unmodified local GGUF from the TITAN V manifest")
    p.add_argument("--directory", type=Path, default=OUT)
    args = p.parse_args()
    evidence = load(RECORD)
    check(evidence)
    (meta,) = [r for r in evidence["runs"] if (r["compute"], r["executed_sm"]) == (30, 70)]
    if bool(args.model) != bool(args.toolkit):
        p.error("Use --toolkit and --model together to collect, or neither to verify")
    if args.model:
        args.directory.mkdir(parents=True, exist_ok=True)
        dest = args.directory / (args.model.stem + ".json")
        if dest.exists():
            p.error("Choose a directory without an existing result for this model")
        with tempfile.TemporaryDirectory() as tmp:
            record = run(args.toolkit, args.model, Path(tmp))
            result = compare(record, meta)
            write_record(dest, record)
            print(json.dumps(result))
        return
    files = sorted(args.directory.glob("*.json"))
    expected = set(load(TITAN / "manifest.json")["checkpoints"])
    require({f.stem + ".gguf" for f in files} == expected, "Incomplete model set")
    summary = []
    for path in files:
        row = load(path)
        require(row["model"] == path.stem + ".gguf", "Unexpected filename")
        result = compare(row, meta)
        summary.append(result)
        print(json.dumps(result))
    for engine in ("llama", "kuda"):
        n = 65 * len(summary)
        matches = n - sum(len(r[engine + "_differences"]) for r in summary)
        print(f"Matched {engine} top-1 at {matches}/{n} teacher-forced positions")


if __name__ == "__main__":
    main()
