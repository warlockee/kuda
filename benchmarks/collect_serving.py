"""Run the TITAN V resident-engine comparison in alternating process order.

Use two isolated Python environments, each with an installed KUDA wheel. Pass
one already normalized Qwen2.5-7B Q4_K_M file to all GGUF configurations.
"""

import argparse
import os
import re
import subprocess
from pathlib import Path

if __package__:
    from ._records import write_record
else:
    from _records import write_record

SCRIPT = Path(__file__).resolve().with_name("vllm_decode.py")
# This refusal occurs before the V1 scheduler can run. Record only the reason,
# since an exception log may also include local paths and configuration.
CAPABILITY = re.compile(
    r"The quantization method (\w+) is not supported for the current GPU\. "
    r"Minimum capability: (\d+)\. Current capability: (\d+)\."
)


def schedule():
    # Reverse order on the second pass, including which engine goes first.
    forward = []
    for engine in ("official", "cat"):
        forward.extend((engine, "q4", variant) for variant in ("default", "attention", "full"))
        for method in ("awq", "gptq"):
            forward.extend((engine, method, variant) for variant in ("default", "full"))
    # The follow-up isolates attention on engines that provide INT4 methods.
    ablation = [(e, m, "attention") for e in ("official", "cat") for m in ("awq", "gptq")]
    for suite in (forward, ablation):
        for tag, work in (("a", suite), ("b", reversed(suite))):
            for engine, checkpoint, variant in work:
                yield f"{engine}-{checkpoint}-{variant}-{tag}", engine, checkpoint, variant


def run(python, path, checkpoint, variant, weights, tokenizer):
    cmd = [
        str(python),
        str(SCRIPT),
        str(weights),
        str(path),
        "--graph",
        "--warmup",
        "2",
        "--reps",
        "5",
        "--backend",
        "default" if variant == "default" else "kuda",
    ]
    if checkpoint == "q4":
        cmd.extend(["--tokenizer", str(tokenizer)])
        if variant == "full":
            cmd.append("--gguf-projections")
    else:
        cmd.extend(["--int4", checkpoint])
        if variant == "attention":
            cmd.append("--engine-projections")
    proc = subprocess.run(
        cmd,
        check=False,
        env={**os.environ, "VLLM_HOST_IP": "127.0.0.1"},
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if proc.returncode:
        error = CAPABILITY.search(proc.stdout)
        if (
            error
            and variant in ("default", "attention")
            and checkpoint == error[1]
            and not path.exists()
        ):
            reason = {"unsupported": checkpoint, "minimum_sm": int(error[2]), "sm": int(error[3])}
            write_record(path, reason)
            print(reason, flush=True)
            return
        raise RuntimeError(proc.stdout[-4000:])
    if not path.is_file():
        raise FileNotFoundError(path)
    for line in proc.stdout.splitlines():
        if "median ms" in line:
            print(line, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for option in ("official", "cat", "q4", "tokenizer", "awq", "gptq"):
        p.add_argument("--" + option, required=True, type=Path)
    p.add_argument("--select", help="Only session names matching this regular expression")
    p.add_argument("directory", type=Path)
    args = p.parse_args()
    args.directory.mkdir(exist_ok=True, parents=True)
    sessions = [s for s in schedule() if not args.select or re.fullmatch(args.select, s[0])]
    if not sessions:
        p.error("No matching sessions")
    for name, *_ in sessions:
        if (args.directory / (name + ".json")).exists():
            p.error(f"Refusing to overwrite {name}. Use --select to restrict the sessions.")
    for name, engine, checkpoint, variant in sessions:
        print(name, flush=True)
        run(
            getattr(args, engine),
            args.directory / (name + ".json"),
            checkpoint,
            variant,
            getattr(args, checkpoint),
            args.tokenizer,
        )


if __name__ == "__main__":
    main()
