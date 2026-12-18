"""Record untimed top-5 logits and per-token losses for both Qwen3.5 projection policies."""

import argparse
import os
import sys
import tempfile
from pathlib import Path

from baseline_manifest import checksum, inventory
from fixture import make
from run_hybrid import HERE, gated, select_gpu
from verify_hybrid import FIXTURES, MODELS, TOK, read, require


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", type=Path)
    p.add_argument("baseline", type=Path)
    p.add_argument(
        "output", type=Path, help="Existing run directory without a quality/ subdirectory"
    )
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--library-dir", type=Path, action="append", default=[])
    args = p.parse_args()
    args.start_c, args.stop_c, args.timeout = 62, 85, 480
    base = args.baseline.resolve(strict=True)
    manifest = read(base / "baseline.json")
    require(
        all(manifest.get(k) == v for k, v in inventory(base).items()),
        "The reference build has changed",
    )
    select_gpu(args.gpu)
    os.umask(0o077)
    target = args.output / "quality"
    target.mkdir()
    libs = [str(base / "build/bin"), *(str(d.resolve()) for d in args.library_dir)]
    with tempfile.TemporaryDirectory() as temp:
        isolated = [
            "/usr/bin/env",
            "-i",
            "PATH=/usr/bin:/bin",
            f"HOME={temp}",
            f"TMPDIR={temp}",
            "LANG=C.UTF-8",
            "CUDA_DEVICE_ORDER=PCI_BUS_ID",
            "CUDA_VISIBLE_DEVICES=" + os.environ["CUDA_VISIBLE_DEVICES"],
            "LD_LIBRARY_PATH=" + os.pathsep.join(libs),
        ]
        for case in ("fixed", "long", "tiny"):
            variant = "0.8B" if case == "tiny" else "9B"
            filename, _, expected = MODELS[variant]
            directory = args.models / f"Qwen3.5-{variant}-GGUF"
            tok = directory / "tokenizer.json"
            model = directory / filename
            require(checksum(tok) == TOK and checksum(model) == expected, "Check the input digests")
            pp, steps, digest = FIXTURES[case]
            fixture = Path(temp) / (case + ".fixture")
            fixture.write_text(" ".join(map(str, make(tok, pp + steps))) + "\n")
            require(checksum(fixture) == digest, "Fixture changed")
            scores = Path(temp) / (case + ".scores")
            cmd = [
                *isolated,
                str(base / "runner"),
                str(model),
                str(fixture),
                str(pp),
                "1",
                "0",
                str(scores),
            ]
            gated(cmd, scores, args)
            for policy in ("adaptive", "packed"):
                path = target / f"{policy}-{case}.json"
                cmd = [
                    sys.executable,
                    str(HERE / "quality.py"),
                    str(model),
                    str(fixture),
                    str(scores),
                    "--prompt",
                    str(pp),
                    "--qwen35",
                    "--details",
                    "--output",
                    str(path),
                ]
                if policy == "adaptive":
                    cmd.append("--adaptive")
                gated(cmd, path, args)


if __name__ == "__main__":
    main()
