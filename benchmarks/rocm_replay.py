"""Use the original FA3 replay inputs and tolerances on gfx1102 without the CUDA extension."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

from . import fa3_replay as suite
from . import verify_fa3
from ._records import write_record
from .rocm_attention import environment
from .rocm_qwen import need

REFERENCE = verify_fa3.DATA / "reference.json"


def reference():
    info = json.loads(REFERENCE.read_bytes())
    verify_fa3.upstream(info)
    verify_fa3.check_accuracy(info, info)
    need(info["device"] == "NVIDIA GeForce RTX 4090" and info["sm"] == 89, "Wrong source device")
    code = Path(suite.__file__).read_bytes().replace(b"\r\n", b"\n")
    need(info["suite_sha256"] == suite.sha(code), "FA3 suite changed")
    return info


def verify(data):
    info = reference()
    need(data["suite_sha256"] == info["suite_sha256"], "Wrong FA3 suite")
    replay = data["action"] == "replay"
    verify_fa3.check_accuracy(data, info, fp64_only=not replay)
    peaks = {
        name: max(pair[1] for case in data["results"].values() for pair in case[name].values())
        for name in (("fp64", "upstream") if replay else ("fp64",))
    }
    return {"cases": len(data["results"]), "fraction_of_tolerance": peaks}


def run(binary):
    import torch

    from kuda import flash_attn_3 as api

    need(sys.byteorder == "little", "Expected little-endian host")
    info = reference()
    payload = None
    data = {"device": environment(), "suite_sha256": info["suite_sha256"], "results": {}}
    data["action"] = "check" if binary is None else "replay"
    if binary is not None:
        need(binary.stat().st_size == info["bytes"], "Wrong reference size")
        payload = bytearray(binary.read_bytes())
        data["reference_sha256"] = suite.sha(payload)
        need(data["reference_sha256"] == info["outputs_sha256"], "Wrong reference payload")
    inputs, outputs = hashlib.sha256(), hashlib.sha256()
    pos = 0
    for case in suite.cases():
        label = case[0]
        actual, expected = suite.evaluate(api, case, inputs)
        entry = {"fp64": suite.measure(label, actual, expected)}
        compared = []
        for tensor in actual:
            raw = suite.raw(tensor)
            outputs.update(raw)
            if payload is not None:
                compared.append(
                    torch.frombuffer(
                        payload, dtype=tensor.dtype, count=tensor.numel(), offset=pos
                    ).view_as(tensor)
                )
            pos += len(raw)
        if payload is not None:
            entry["upstream"] = suite.measure(label, actual, compared)
        data["results"][label] = entry
        print(label, "ok", flush=True)
    data.update(inputs_sha256=inputs.hexdigest(), outputs_sha256=outputs.hexdigest(), bytes=pos)
    print(verify(data))
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--reference", type=Path, help="Pinned synthetic reference.bin from capture"
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output")
    write_record(args.output, run(args.reference))
