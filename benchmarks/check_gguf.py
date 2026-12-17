"""Cross-check a deterministic row sample of every packed matrix in a GGUF."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import gguf
import numpy as np
import torch

from kuda.gguf import BLOCKS, _chunks, repack


@torch.inference_mode()
def verify(path, samples):
    reader = gguf.GGUFReader(str(path))
    counts = defaultdict(lambda: {"tensors": 0, "rows": 0, "values": 0, "different_zero_sign": 0})
    for t in reader.tensors:
        kind = t.tensor_type.name
        if kind in ("F16", "BF16", "F32"):
            continue
        if kind not in BLOCKS:
            raise ValueError(f"Unsupported packed format for {t.name}")
        # GGUF writers may pad matrices with two trailing singleton axes.
        n, k = _chunks(t)
        rows = np.linspace(0, n - 1, min(samples, n), dtype=np.int64)
        raw = np.ascontiguousarray(t.data.reshape(n, -1)[rows])
        data = torch.from_numpy(raw).to("cuda")
        packed = repack(data, kind, len(rows), k)
        if packed.nbytes != raw.nbytes:
            raise ValueError(f"Storage size mismatch in {t.name}")
        decoded = packed.dequantize().cpu()
        expected = gguf.quants.dequantize(raw, t.tensor_type)
        ref = torch.from_numpy(expected).view_as(decoded).half()
        if not torch.isfinite(ref).all():
            raise ValueError(f"Nonfinite reference in {t.name}")
        torch.testing.assert_close(
            decoded,
            ref,
            atol=0,
            rtol=0,
            msg=lambda text, name=t.name: f"GGUF disagreement in {name}\n{text}",
        )
        entry = counts[kind]
        entry["tensors"] += 1
        entry["rows"] += len(rows)
        entry["values"] += decoded.numel()
        entry["different_zero_sign"] += (
            (decoded.view(torch.int16) != ref.view(torch.int16)).sum().item()
        )
    if not counts:
        raise ValueError("No packed matrices")
    return {
        "model": path.name,
        "formats": dict(counts),
        "values": sum(x["values"] for x in counts.values()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+")
    parser.add_argument("--rows", type=int, default=19)
    args = parser.parse_args()
    if args.rows <= 0:
        parser.error("Choose a positive number of rows")
    print(
        json.dumps(
            {
                "rows_per_matrix": args.rows,
                "checkpoints": [verify(f, args.rows) for f in args.files],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
