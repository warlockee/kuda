"""Run the pinned upstream capability checks and KUDA on identical tensors.

Unsupported upstream inputs must be rejected by the host guard before any
kernel launch. Unexpected errors propagate. The automatic router never uses
these failures to choose a backend.
"""

import argparse
import hashlib
import math
from pathlib import Path

import torch

from kuda import flash_attn_3, flash_attn_auto

if __package__:
    from . import fa3_replay as reference
    from ._records import write_record
else:
    import fa3_replay as reference
    from _records import write_record


def expected_guard(sm, case):
    if sm < 80:
        return "FlashAttention only supports Ampere GPUs or newer."
    if case == "qv":
        return "Only Hopper supports different V headdim"
    if case == "e4m3":
        return "FlashAttention on Ampere/Ada cards only supports fp16 and bf16 data type"
    return None


def tensors(case):
    m, n, h, g, d = 128, 157, 4, 2, 64
    dv = 256 if case == "qv" else d
    dtype = {"bfloat16": torch.bfloat16, "e4m3": torch.float8_e4m3fn}.get(case, torch.float16)
    shapes = [(1, m, h, d), (1, n, g, d), (1, n, g, dv)]
    if case == "qv":
        shapes.append((1, m, h, dv))
    values = [
        reference.tensor(f"fa3-probe-v1/{case}/{i}", shape, dtype) for i, shape in enumerate(shapes)
    ]
    stamp = hashlib.sha256(b"".join(reference.raw(x) for x in values)).hexdigest()
    q, k, v, *qv = (x.float().double().transpose(1, 2) for x in values)
    k, v = [t.repeat_interleave(h // g, 1) for t in (k, v)]
    scores = q @ k.mT
    if qv:
        scores += qv[0] @ v.mT
    scores /= math.sqrt(d + dv if qv else d)
    scores.masked_fill_(torch.ones((m, n), dtype=torch.bool).triu(1 + n - m), -torch.inf)
    answer = (scores.softmax(-1) @ v).transpose(1, 2), scores.logsumexp(-1)
    return stamp, [x.cuda() for x in values], answer


@torch.inference_mode()
def main(path):
    api, meta = reference.upstream()
    sm = int("".join(map(str, torch.cuda.get_device_capability())))
    if sm not in (70, 75, 80, 86, 87, 89):
        raise ValueError("Select a KUDA Volta, Turing, Ampere or Ada GPU")
    data = {
        "device": torch.cuda.get_device_name(),
        "sm": sm,
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "images": reference.images(),
        "suite_sha256": reference.sha(Path(__file__).read_bytes()),
        **meta,
        "results": {},
    }
    for case in ("float16", "bfloat16", "qv", "e4m3"):
        stamp, values, ref = tensors(case)
        q, k, v, *rest = values
        opts = {"causal": True, "return_attn_probs": True}
        if rest:
            opts["qv"] = rest[0]
        guard = expected_guard(sm, case)
        route = flash_attn_auto.backend_for(q, k, v, **opts)
        if route != ("kuda" if guard else "upstream"):
            raise RuntimeError("Unexpected auto backend")
        local = flash_attn_3.flash_attn_func(q, k, v, **opts)
        if local[0].dtype != (torch.bfloat16 if case == "e4m3" else q.dtype):
            raise ValueError("Incorrect storage")
        item = {
            "input_sha256": stamp,
            "auto": route,
            "kuda_fp64": reference.measure(case, [x.cpu() for x in local], ref),
        }
        try:
            upstream = api.flash_attn_func(q, k, v, **opts)
        except RuntimeError as e:
            if not guard or guard not in str(e):
                raise
            item["guard"] = guard
            chosen = local
        else:
            if guard:
                raise RuntimeError("Upstream capability changed")
            item["upstream_fp64"] = reference.measure(case, [x.cpu() for x in upstream], ref)
            chosen = upstream
        selected = flash_attn_auto.flash_attn_func(q, k, v, **opts)
        torch.testing.assert_close(selected, chosen, rtol=0, atol=0)
        data["results"][case] = item
        print(case, "auto", route, "upstream", item.get("guard", "passed"), flush=True)
    write_record(path, data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    main(parser.parse_args().output)
