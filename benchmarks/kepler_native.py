"""Collect or verify a native Kepler smoke test. This route has no replay device."""

from __future__ import annotations

import argparse
import importlib.metadata
import tempfile
from hashlib import sha256
from pathlib import Path

if __package__:
    from ._records import write_record
    from .kepler_models import inputs, load
    from .kepler_vllm import (
        CAPACITY,
        CHAT,
        LENGTH,
        SAMPLES,
        configuration,
        digest,
        requests,
        server,
        verify_requests,
    )
    from .kepler_vllm import DEFAULT as REPLAYS
    from .verify_kepler import DEFAULT, require
else:
    from _records import write_record
    from kepler_models import inputs, load
    from kepler_vllm import (
        CAPACITY,
        CHAT,
        LENGTH,
        SAMPLES,
        configuration,
        digest,
        requests,
        server,
        verify_requests,
    )
    from kepler_vllm import DEFAULT as REPLAYS
    from verify_kepler import DEFAULT, require

from kuda.kepler import TARGETS, build
from kuda.kepler.device import Device

LABEL = "Native Kepler driver and vLLM CPU host"


def check_image(sm, digest):
    require(
        any(img["sm"] == sm and img["sha256"] == digest for img in load(DEFAULT)["images"]),
        "Unrecognized native cubin",
    )


def native_info(device):
    require(type(device) is Device and device.sm in TARGETS, "A physical Kepler device is required")
    digest = sha256(build.load_image(device.sm)).hexdigest()
    check_image(device.sm, digest)
    return {
        **device.identify(),
        "sm": device.sm,
        "cubin_sha256": digest,
        "source_sha256": sha256(build.source_bytes()).hexdigest(),
    }


def collect(weights, config, ordinal):
    from kuda.kepler.model import Model

    info, ids, input_hash = inputs(weights.name)
    with Device(ordinal) as device:
        hardware = native_info(device)
        require(
            weights.stat().st_size == info["bytes"] and digest(weights) == info["sha256"],
            "Use the original pinned GGUF",
        )
        configs = configuration(config)
        baseline = load(REPLAYS / (weights.stem + ".json"))
        require(configs == baseline["config"], "Use the pinned configuration and tokenizer")
        model = Model(weights)
        require(
            device.free_memory() >= model.required_bytes(CAPACITY), "Not enough free GPU memory"
        )
    with (
        tempfile.TemporaryDirectory() as tmp,
        server(Path(tmp), config, weights, replay=False, ordinal=ordinal) as client,
    ):
        prompts, tokens, chunks = requests(client, ids)
    with Device(ordinal) as device:
        require(native_info(device) == hardware, "Device or image changed")
        session = model.session(device, CAPACITY)
        direct = [session.generate(prompt, LENGTH) for prompt in prompts]
    return {
        "evidence": LABEL,
        **hardware,
        "model": weights.name,
        "sha256": info["sha256"],
        "fixture_sha256": input_hash,
        "stream_chunks": chunks,
        "config": configs,
        "chat": CHAT,
        "vocab": model.vocab,
        "vllm": importlib.metadata.version("vllm"),
        "torch": importlib.metadata.version("torch"),
        "requests": [
            {"type": kind, "prompt": q, "server": a, "direct": b}
            for kind, q, a, b in zip(SAMPLES, prompts, tokens, direct, strict=True)
        ],
    }


def verify(row):
    info, ids, input_hash = inputs(row["model"])
    require(
        row["evidence"] == LABEL
        and type(row["sm"]) is int
        and row["sm"] in TARGETS
        and not {"executed_sm", "executed_sha256", "native_targets_sharing_ptx", "worker"}
        & row.keys(),
        "Wrong hardware evidence",
    )
    require(
        isinstance(row["gpu"], str)
        and row["gpu"].strip()
        and type(row["cuda_driver_api"]) is int
        and row["cuda_driver_api"] > 0,
        "Missing device information",
    )
    require(row["vllm"].endswith("+cpu") and row["torch"].endswith("+cpu"), "Expected CPU wheels")
    require(row["source_sha256"] == sha256(build.source_bytes()).hexdigest(), "Source changed")
    check_image(row["sm"], row["cubin_sha256"])
    require(
        row["sha256"] == info["sha256"] and row["fixture_sha256"] == input_hash, "Incorrect input"
    )
    baseline = load(REPLAYS / (Path(row["model"]).stem + ".json"))
    require(
        all(row[k] == baseline[k] for k in ("vocab", "config"))
        and [r["prompt"] for r in row["requests"]] == [r["prompt"] for r in baseline["requests"]],
        "Tokenizer or prompt mismatch",
    )
    return verify_requests(row, ids)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("record", type=Path)
    p.add_argument("--model", type=Path)
    p.add_argument("--config", type=Path)
    p.add_argument("--device", type=int, default=0)
    args = p.parse_args()
    if args.config or args.model:
        if not (args.config and args.model) or args.record.exists():
            p.error("Supply the model, its config directory and an unused record path")
        result = collect(args.model, args.config, args.device)
        verify(result)
        write_record(args.record, result)
    row = load(args.record)
    verify(row)
    print(
        f"Verified {len(SAMPLES) * LENGTH} native token matches in the record for {row['gpu']} sm_{row['sm']}."
    )


if __name__ == "__main__":
    main()
