"""BF16 range checks and frozen projection costs. No BF16 hardware required."""

import argparse
import json
from pathlib import Path

import torch
from kernels import timed
from torch.nn import functional as F

from kuda.bf16 import bf16_linear
from kuda.scaled import ScaledBF16Linear

B = torch.bfloat16


def evaluate(label, x, w, reps):
    frozen = ScaledBF16Linear(w, out_dtype=torch.float32)
    ref = F.linear(x.float(), w.float())
    projected, counts = frozen(x, return_stats=True)
    if not projected.isfinite().all():
        raise RuntimeError("Non-finite frozen result")
    torch.testing.assert_close(projected, ref, atol=0.0003, rtol=0.0003)
    # This intentionally lossy comparison casts before computing in FP32.
    naive = F.linear(x.half().float(), w.half().float())
    timing = {}
    for name, func in [
        ("fp32_with_input_casts", lambda: F.linear(x.float(), w.float())),
        ("checked_tiles", lambda: bf16_linear(x, w, out_dtype=torch.float32)),
        ("frozen_rows", lambda: frozen(x)),
    ]:
        timing[name], z = timed(func, repeats=reps, loops=5)
        torch.testing.assert_close(z, ref, atol=0.0003, rtol=0.0003)
        timing[name]["max_abs_error"] = (z - ref).abs().max().item()
    _, tiles = bf16_linear(x, w, out_dtype=torch.float32, return_stats=True)
    return {
        "input": label,
        "mnk": [x.shape[0], w.shape[0], w.shape[1]],
        "unscaled_fp16_nonfinite_outputs": (~naive.isfinite()).sum().item(),
        "frozen_nonfinite_outputs": (~projected.isfinite()).sum().item(),
        "checked_tiles_wmma_fp32": tiles.tolist(),
        "frozen_inputs_scaled_fp32": counts.tolist(),
        "frozen_weight_exception_rows": len(frozen.exceptions),
        "frozen_weight_bytes": sum(a.nbytes for a in frozen.buffers()),
        "timing": timing,
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", type=Path, help="Optional local Qwen2.5-0.5B-Instruct folder"
    )
    parser.add_argument("--reps", type=int, default=11)
    args = parser.parse_args()
    torch.manual_seed(181)
    x = torch.randn(128, 896, device="cuda").to(B)
    w = (torch.randn(1024, 896, device="cuda") * 0.03).to(B)
    rows = [evaluate("normal", x, w, args.reps)]
    rows.append(
        evaluate(
            "opposite_exponents",
            (x.float() * 2.0**65).to(B),
            (w.float() * 2.0**-65).to(B),
            args.reps,
        )
    )
    y = x.clone()
    v = w.clone()
    y[0, 0] = 2.0**-90
    v[2, 1] = 2.0**-90
    rows.append(evaluate("two_exception_rows", y, v, args.reps))
    if args.checkpoint:
        from safetensors import safe_open

        with safe_open(args.checkpoint / "model.safetensors", framework="pt", device="cpu") as f:
            w = f.get_tensor("model.layers.0.mlp.gate_proj.weight").cuda()
        for m in (1, 128):
            rows.append(evaluate("qwen2.5-0.5b-layer0-gate-random-input", x[:m], w, args.reps))
    print(
        json.dumps(
            {
                "device": torch.cuda.get_device_name(0),
                "reps": args.reps,
                "projections": rows,
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
