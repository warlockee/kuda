"""Validate the full PTX replay matrix and recorded tests without starting CUDA."""

import argparse
import json
import re
from hashlib import sha256
from pathlib import Path

if __package__:
    from ._records import write_record
    from .kepler_replay import LABEL, REPLAY_TARGETS, TEST
    from .verify_kepler import DEFAULT, require, verify
else:
    from _records import write_record
    from kepler_replay import LABEL, REPLAY_TARGETS, TEST
    from verify_kepler import DEFAULT, require, verify


RECORD = DEFAULT.with_name("kepler-replay.json")


def collect(directory):
    rows = [json.loads(p.read_text()) for p in sorted(directory.glob("*.json"))]
    require(rows, "Missing replay records")
    shared = {k: rows[0][k] for k in ("source_sha256", "test_sha256", "evidence", "cases")}
    for row in rows:
        for k, v in shared.items():
            require(row.pop(k) == v, f"Inconsistent replay {k}")
        row["passed"] = len(shared["cases"])
    return {**shared, "runs": rows}


def check(doc):
    native = json.loads(DEFAULT.read_text())
    verify(native)
    require(doc["evidence"] == LABEL, "Incorrect hardware label")
    require(
        doc["source_sha256"] == native["source_sha256"], "Regenerate replay with this CUDA source"
    )
    require(
        doc["test_sha256"] == sha256(TEST.read_bytes()).hexdigest(), "Replay test source changed"
    )
    cases = doc["cases"]
    require(
        len(cases) == len(set(cases)) == 18 and all("[replay" in name for name in cases),
        "Expected 18 distinct GPU checks",
    )
    index = {}
    for row in native["images"]:
        index.setdefault((row["toolkit"], row["compute"]), []).append(row)
    expected = {(v, c, sm) for v, c in index for sm in REPLAY_TARGETS}
    for row in doc["runs"]:
        key = (row["toolkit"], row["compute"], row["executed_sm"])
        require(key in expected, "Duplicate or unexpected replay")
        expected.remove(key)
        group = index[key[:2]]
        require(
            row["native_targets_sharing_ptx"] == sorted(t["sm"] for t in group), "Invalid SM list"
        )
        require(all(row["ptx_sha256"] == t["ptx_sha256"] for t in group), "PTX mismatch")
        require(
            row["gpu"] and row["cuda_driver_api"] > 0 and row["passed"] == len(cases), "GPU checks"
        )
        require(
            re.fullmatch("[a-f0-9]{64}", row["executed_sha256"]), "Invalid assembled image hash"
        )
    require(not expected, "Missing replay runs")
    print(
        f"Verified {len(doc['runs'])} PTX replays, {len(cases)} checks each on sm_70 and sm_75. "
        "Kepler hardware remains untested."
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--merge", type=Path, help="Directory of individual kepler_replay.py records")
    p.add_argument("--record", type=Path, default=RECORD)
    args = p.parse_args()
    if args.merge:
        result = collect(args.merge)
        check(result)
        write_record(args.record, result)
    else:
        check(json.loads(args.record.read_text()))


if __name__ == "__main__":
    main()
