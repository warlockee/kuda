"""Check offline Kepler evidence or regenerate it from two local CUDA toolkits."""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from collections import Counter
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from kuda.kepler import SIGNATURES, WARP_ROWS, build

DEFAULT = ROOT / "benchmarks/results/targets/kepler.json"
LABEL = "Offline cubin and instruction inspection only"


def require(value, why):
    if not value:
        raise ValueError(why)


def disassemble(root, path, sm):
    tools = root.resolve() / "bin"
    env = dict(os.environ, PATH=str(tools) + os.pathsep + os.environ.get("PATH", ""))
    require((tools / "nvdisasm").is_file(), "Supply the matching nvdisasm")
    text = subprocess.check_output([tools / "cuobjdump", "--dump-sass", path], env=env, text=True)
    require(f"code for sm_{sm}" in text, f"cuobjdump target mismatch {sm}")
    parts = re.split(r"Function\s*:\s*(\w+)", text)
    by_name = dict(zip(parts[1::2], parts[2::2]))
    require(by_name.keys() == SIGNATURES.keys(), "Unexpected disassembly entry points")
    counts = {}
    for name, body in by_name.items():
        require(
            not re.search(r"\b(?:HMMA|IMMA|BMMA|LDGSTS|CPASYNC)\b", body),
            f"Unexpected instruction in {name}",
        )
        if name in WARP_ROWS:
            counts[name] = {
                "FFMA": len(re.findall(r"\bFFMA\b", body)),
                "SHFL.BFLY": len(re.findall(r"\bSHFL\.BFLY\b", body)),
            }
    return counts


def regenerate(toolkits):
    doc = {
        "evidence": LABEL,
        "source_sha256": sha256(build.source_bytes()).hexdigest(),
        "abi": SIGNATURES,
        "images": [],
    }
    with tempfile.TemporaryDirectory() as d:
        for version, root in toolkits.items():
            cache = Path(d) / version
            for meta in build.build(root, folder=cache):
                require(meta["toolkit"] == version, "Check the selected toolkit paths")
                row = {
                    k: meta[k]
                    for k in ("sm", "compute", "toolkit", "bytes", "sha256", "ptx_sha256")
                }
                row["instructions"] = disassemble(root, cache / f"sm_{row['sm']}.cubin", row["sm"])
                doc["images"].append(row)
    return doc


def verify(doc):
    require(doc.get("evidence") == LABEL, "Incorrect evidence type")
    require(
        doc.get("source_sha256") == sha256(build.source_bytes()).hexdigest(), "CUDA source changed"
    )
    require(doc.get("abi") == SIGNATURES, "Kernel ABI changed")
    expected = Counter(
        (version, sm) for version, targets in build.SUPPORTED.items() for sm in targets
    )
    got = Counter((r["toolkit"], r["sm"]) for r in doc["images"])
    require(got == expected, "Incomplete toolkit and SM matrix")
    for row in doc["images"]:
        require(row["compute"] == (30 if row["sm"] == 32 else row["sm"]), "Unexpected PTX target")
        require(
            re.fullmatch("[0-9a-f]{64}", row["sha256"]) and row["bytes"] > 64, "Bad fingerprint"
        )
        require(re.fullmatch("[0-9a-f]{64}", row["ptx_sha256"]), "Bad PTX fingerprint")
        require(row["instructions"].keys() == WARP_ROWS, "Missing warp reductions")
        for counts in row["instructions"].values():
            require(counts["FFMA"] > 0 and counts["SHFL.BFLY"] >= 5, "Incomplete warp body")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rebuild", nargs=2, type=Path, metavar=("CUDA_10_2", "CUDA_11_8"))
    p.add_argument("--record", type=Path, default=DEFAULT)
    args = p.parse_args()
    if args.rebuild:
        doc = regenerate(dict(zip(("10.2", "11.8"), args.rebuild)))
        verify(doc)
        args.record.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")
    verify(json.loads(args.record.read_text()))
    print(
        "Kepler source and offline evidence match across six images. Kepler hardware remains untested."
    )


if __name__ == "__main__":
    main()
