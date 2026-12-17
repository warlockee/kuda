"""Summarize repetitions, keep warmup separate, and check teacher-forced top-1."""

import argparse
import json
import statistics
from pathlib import Path


def stats(xs):
    q1, mid, q3 = statistics.quantiles(xs, n=4, method="inclusive")
    return {"median": round(mid, 3), "p25": round(q1, 3), "p75": round(q3, 3)}


def read(path):
    rows = [json.loads(s) for s in path.read_text().splitlines()]
    runs = [x for x in rows if x["iteration"] >= 0]
    if len(runs) < 2 or [x["iteration"] for x in runs] != list(range(len(runs))):
        raise ValueError(f"Incomplete experiment {path}")
    predictions = runs[0]["top1"]
    if any(len(x["top1"]) != len(predictions) for x in runs):
        raise ValueError("Inconsistent step counts")
    return rows, runs, predictions


def summarize(path, reverse=None):
    name, backend = path.stem.rsplit("-", 1)
    rows, runs, predictions = read(path)
    sessions = [runs]
    if reverse is not None and backend in ("kuda", "llama"):
        second, other_runs, _ = read(reverse / path.name)
        if len(runs) != len(other_runs) or any(
            len(x["top1"]) != len(predictions) for x in other_runs
        ):
            raise ValueError("Inconsistent second session")
        sessions.append(other_runs)
        rows = rows + second
        runs = runs + other_runs
    count = len(predictions) - 1
    item = {
        "model": name,
        "backend": backend,
        "reps": len(runs),
        "sessions": [
            {
                "first_ms": stats([r["first_ms"] for r in session])["median"],
                "decode_tps": stats([1000 * count / r["decode_ms"] for r in session])["median"],
            }
            for session in sessions
        ],
        "warmup": len(rows) - len(runs),
        "first_call_ms": round(rows[0]["first_ms"], 3),
        "first_ms": stats([r["first_ms"] for r in runs]),
        "decode_tps": stats([1000 * count / r["decode_ms"] for r in runs]),
        "decode_ms": stats([r["decode_ms"] for r in runs]),
        "stable_top1": all(x["top1"] == predictions for x in runs),
        "comparisons": count + 1,
    }
    if "peak_mib" in runs[0]:
        item["torch_peak_mib"] = round(max(x["peak_mib"] for x in runs), 2)
    for other in ["llama", "unfused", "transformers"]:
        ref = path.with_name(f"{name}-{other}.jsonl")
        if ref.is_file() and backend != other:
            _, _, ids = read(ref)
            if len(ids) != len(predictions):
                raise ValueError("Inconsistent fixtures")
            item["matched_" + other] = sum(a == b for a, b in zip(predictions, ids))
    return item


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--json", action="store_true")
    p.add_argument("--reverse", type=Path, help="Second sessions for kuda and llama")
    args = p.parse_args()
    result = [summarize(f, args.reverse) for f in sorted(args.directory.glob("*.jsonl"))]
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        for item in result:
            print(
                item["model"],
                item["backend"],
                item["first_ms"]["median"],
                item["decode_tps"]["median"],
                item.get("matched_llama", "-"),
                item.get("torch_peak_mib", "-"),
            )
