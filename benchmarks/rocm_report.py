"""Render a self-contained bilingual RX 7600 XT measurement report after offline checks."""

import argparse
import json
import sys
from pathlib import Path

from . import fa3_quality
from . import verify_rocm as core
from . import verify_rocm_serving as service


def data():
    published = service.ARCHIVE
    summary = service.collect(published)
    check = service.read(published / "check.json")
    _, _, history = core.collect(core.ARCHIVE)
    cases = []
    for flag, key in ((False, "attention"), (True, "attention-experimental")):
        runs = service.verify_attention(service.read(published / f"{key}.json"), check, flag)
        for (dtype, heads, kv, dim, length), times in runs.items():
            cases.append(
                {
                    "exp": int(flag),
                    "dtype": dtype,
                    "heads": heads,
                    "kv": kv,
                    "dim": dim,
                    "n": length,
                    **times,
                }
            )
    decoder = {
        tag: {method: history[tag, method]["rate"] for method in ("llama", "graph")}
        for tag in ("q4", "q6")
    }
    structured = service.read(published / "q4-structured.json")
    tasks = {key: (prompt, target) for key, prompt, target in fa3_quality.CASES}
    examples = {}
    for free, constrained in zip(structured["free"], structured["constrained"], strict=True):
        key = free["case"]
        prompt, target = tasks[key]
        examples[key] = {
            "prompt": prompt,
            "target": target,
            "free": free["text"],
            "constrained": constrained["text"],
        }
    return {
        "examples": examples,
        "summary": summary,
        "cases": cases,
        "decoder": decoder,
        "runtime": service.hardware(check),
    }


def render(output, lang="en"):
    values = json.dumps(data(), separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    template = Path(__file__).with_suffix(".html.in").read_text(encoding="utf-8")
    if (
        template.count("@@RUNS@@") != 1
        or template.count("@@LANG@@") != 1
        or lang not in ("en", "zh")
    ):
        raise ValueError("Invalid report template or language")
    text = template.replace("@@RUNS@@", values.replace("<", "\\u003c")).replace("@@LANG@@", lang)
    with output.open("x", encoding="utf-8", newline="\n") as file:
        file.write(text)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--lang", choices=("en", "zh"), default="en")
    args = p.parse_args()
    render(args.output, args.lang)
