"""Untimed follow-up for differences in the 65 fixed Qwen3 predictions."""

import argparse
import itertools
import json
import math
import subprocess
import tempfile
from pathlib import Path

if __package__:
    from . import rocm_qwen as suite
    from ._records import write_record
else:
    import rocm_qwen as suite
    from _records import write_record

need = suite.need


def validate(data, kuda, llama):
    need(len(kuda) == len(llama) == 65, "Expected 65 top-1 decisions")
    indices = [i for i, (a, b) in enumerate(zip(kuda, llama)) if a != b]
    need([row["index"] for row in data] == indices, "Mismatched diagnostic positions")
    for row in data:
        for name, top in (("kuda", kuda), ("llama", llama)):
            pairs = row[name]
            need(
                len(pairs) == 5
                and len({i for i, _ in pairs}) == 5
                and pairs[0][0] == top[row["index"]]
                and all(
                    type(i) is int and 0 <= i < 151936 and math.isfinite(score)
                    for i, score in pairs
                )
                and all(a[1] >= b[1] for a, b in itertools.pairwise(pairs)),
                "Invalid top-five scores",
            )


def run(model, runner, directory, tag):
    import torch

    from kuda import Decoder, _hip

    need(
        suite.digest(model) == suite.MODELS[tag]
        and suite.digest(suite.FIXTURE) == suite.FIXTURE_ID,
        "Weight or fixture mismatch",
    )
    baseline = json.loads((directory / f"{tag}-llama-a.json").read_bytes())
    gpu = json.loads((directory / f"{tag}-graph-a.json").read_bytes())
    need(
        baseline["runner"] == suite.digest(runner)
        and gpu["images"] == {name: _hip._digest(_hip._image(name)) for name in _hip.MODULES},
        "Binary mismatch",
    )
    with tempfile.TemporaryDirectory() as td:
        scores = Path(td) / "scores.jsonl"
        # The score pass copies logits to the CPU. Verify all top-1 choices
        # against the independently timed run that used the backend sampler.
        call = subprocess.run(
            [runner.resolve(), model, suite.FIXTURE, "128", "1", "0", scores],
            capture_output=True,
            text=True,
            timeout=240,
            check=True,
        )
        need(
            "offloaded 37/37 layers to GPU" in call.stderr
            and "using device ROCm0 (AMD Radeon RX 7600 XT)" in call.stderr,
            "Wrong llama.cpp target",
        )
        rows = [json.loads(line) for line in scores.read_text().splitlines()]
        b = json.loads(call.stdout)["top1"]
    need(
        [d["index"] for d in rows] == list(range(65)) and b == baseline["rows"][-1]["top1"],
        "Changed llama.cpp winners",
    )
    with torch.inference_mode():
        decoder = Decoder.load(model)
        ctx = decoder.session(256, graph=True, prefill_graph=True)
        ids = torch.tensor(list(map(int, suite.FIXTURE.read_text().split())), device="cuda")
        logits = [ctx.prefill(ids[None, :128])]
        logits.extend(ctx.step(token, copy=True) for token in ids[128:].split(1))
        full = torch.cat(logits).float()
        a = full.argmax(-1).tolist()
        need(
            a == gpu["rows"][-1]["top1"] and torch.isfinite(full).all().item(),
            "Changed KUDA winners or nonfinite logits",
        )
        differences = []
        for i in range(65):
            if a[i] != b[i]:
                values, toks = full[i].topk(5)
                differences.append(
                    {
                        "index": i,
                        "llama": rows[i]["top"],
                        "kuda": [[k, v] for k, v in zip(toks.tolist(), values.tolist())],
                    }
                )
    validate(differences, a, b)
    write_record(directory / f"{tag}-margin.json", differences)
    print(differences)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("runner", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--tag", choices=("q4", "q6"), required=True)
    args = parser.parse_args()
    run(args.model, args.runner, args.directory, args.tag)
