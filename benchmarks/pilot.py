"""Compare resident 3-way support routers against a predeclared quality and P95 target.

--recorded recomputes an example without a GPU or third-party dependencies.
--live requires local models, a trusted baseline build, one CUDA GPU and nvidia-smi.
Only aggregate reports leave the private temporary directory. No uploads.
"""

import argparse
import math
import os
import re
import sys
import tempfile
from pathlib import Path

if __package__:
    from . import baseline_manifest, run_hybrid
    from . import verify_hybrid as evidence
    from ._records import write_record
    from ._tickets import LABELS, load
    from .pilot_html import render
else:
    import baseline_manifest
    import run_hybrid
    import verify_hybrid as evidence
    from _records import write_record
    from _tickets import LABELS, load
    from pilot_html import render

ENGINES = ("llama.cpp", "kuda")
require = evidence.require


def thresholds(accuracy, p95):
    require(
        0 <= accuracy <= 100 and 0 < p95 < math.inf,
        "Specify a finite positive P95 limit and accuracy in [0, 100]",
    )


def compute(records, targets, accuracy, p95):
    measured, per_process, choices = [], [], []
    n = len(targets)
    for record in records:
        require((record["warmup"], record["reps"]) == (1, 3), "Unexpected trial counts")
        rows = record["scores"]["runs"]
        require(len(rows) == 4 * n, "Incomplete trial")
        latency = []
        for i, row in enumerate(rows):
            it, j = divmod(i, n)
            require(row["iteration"] == it - 1 and row["query"] == j, "Shuffled results")
            label = row["label"]
            require(type(label) is int and 0 <= label < 3, "Unknown class")
            require(0 < row["ms"] < 60000, "Invalid timing")
            if it:
                if not j:
                    choices.append([])
                choices[-1].append(label)
                latency.append(row["ms"])
        per_process.append(evidence.stats(latency)["p95"])
        measured.extend(latency)
    stable = all(item == choices[0] for item in choices)
    # Count unique tickets once. Mark varying predictions as misses and
    # reject the configuration even when the accuracy threshold is met.
    hits = [int(all(item[i] == t for item in choices)) for i, t in enumerate(targets)]
    score = 100 * sum(hits) / n
    by_class = {
        label: {
            "total": targets.count(i),
            "correct": sum(ok for ok, t in zip(hits, targets, strict=True) if t == i),
        }
        for i, label in enumerate(LABELS)
    }
    # Fixed bands let callers identify a change in the mix of requests.
    # Avoid exposing isolated per-ticket latencies in small subgroups.
    source = records[0]
    lengths = [t - source["prefix"] for t in source["tokens"]]
    bands = []
    for lower, upper in ((1, 32), (33, 48), (49, 64), (65, 512)):
        group = [j for j, length in enumerate(lengths) if lower <= length <= upper]
        if len(group) >= 4:
            values = [v for j in group for v in measured[j::n]]
            bands.append(
                {
                    "suffix": f"{lower}-{upper}" if upper != 512 else "65+",
                    "tickets": len(group),
                    **evidence.stats(values),
                }
            )
    return {
        "correct": sum(hits),
        "accuracy_pct": score,
        "stable": stable,
        "by_label": by_class,
        "timings": len(measured),
        **evidence.stats(measured),
        "process_p95_ms": per_process,
        "by_suffix": bands,
        "meets": stable and score >= accuracy and max(per_process) <= p95,
    }, choices[0]


def assess(pairs, variant, accuracy, p95, *, private=False, tiled=False, example=None):
    """Validate inputs and recompute decisions from raw rows, never reported medians."""
    thresholds(accuracy, p95)
    require(
        set(pairs) == set(ENGINES) and all(len(v) == 2 for v in pairs.values()),
        "Require two new processes per engine",
    )
    first = pairs["llama.cpp"][0]
    require(not tiled or variant == "9B", "Tiled graphs require the 9B fixture")
    require(not example or (not private and variant == "9B"), "Use a single 9B example")
    prefix = 133 if tiled else 130
    buckets = [32, 48, 64] if tiled else [32]
    targets = first["targets"]
    require(
        3 <= len(targets) <= 256
        and all(type(k) is int for k in targets)
        and set(targets) == {0, 1, 2},
        "Need examples of all three classes",
    )
    require(
        first["prefix"] == prefix
        and len(first["tokens"]) == len(targets)
        and all(type(t) is int and prefix < t <= 512 for t in first["tokens"]),
        "Bad shared instruction prefix or request length",
    )
    require(re.fullmatch("[0-9a-f]{64}", first["fixture_sha256"]), "Missing fixture hash")
    if not private:
        fixture, labels = (
            evidence.example_inputs(example) if example else (evidence.ROUTES, evidence.TARGETS)
        )
        require(
            first["fixture_sha256"] == fixture and targets == labels,
            "Public reference tickets do not match",
        )
    gpu, sm = first["engine"]["device"], first["engine"]["sm"]
    require(
        type(sm) is int
        and sm in (70, 75, 80, 86, 87, 89)
        and re.fullmatch(r"[A-Za-z0-9 ()_.+/-]{1,96}", gpu),
        "Invalid device",
    )
    filename, layers, sha = evidence.MODELS[variant]
    results, predicted = {}, {}
    runner = first["engine"]["runner_sha256"]
    require(re.fullmatch("[a-f0-9]{64}", runner), "Invalid runner digest")
    torch = pairs["kuda"][0]["engine"]["torch"]
    require(re.fullmatch(r"[A-Za-z0-9_.+-]{1,64}", torch), "Invalid PyTorch release")
    for name, records in pairs.items():
        for record in records:
            require(
                all(
                    record[key] == first[key]
                    for key in ("targets", "tokens", "fixture_sha256", "prefix")
                ),
                "Unpaired requests",
            )
            require(
                (record["model"], record["model_sha256"], record["tokenizer_sha256"])
                == (filename, sha, evidence.TOK),
                "Wrong checkpoint",
            )
            require(
                record["labels"] == list(LABELS)
                and record["set"] == ("private" if private else example or "held-out"),
                "Mixed label sets or ticket sources",
            )
            e = record["engine"]
            require((e["name"], e["device"], e["sm"]) == (name, gpu, sm), "Device or engine drift")
            if name == "llama.cpp":
                require(
                    e["build"] == run_hybrid.PIN
                    and e["offloaded"] == layers
                    and e["runner_sha256"] == runner
                    and record["graph_tokens"] == 0
                    and record.get("buckets", []) == [],
                    "Reference build or offload changed",
                )
            else:
                require(
                    e["torch"] == torch
                    and record["graph_tokens"] == buckets[-1]
                    and record.get("buckets", [32]) == buckets
                    and type(e["peak_torch_bytes"]) is int
                    and e["peak_torch_bytes"] > 0,
                    "Runtime drift",
                )
        results[name], predicted[name] = compute(records, targets, accuracy, p95)
    baseline, kuda = (results[name] for name in ENGINES)
    decision = (
        "retain_baseline"
        if baseline["meets"]
        else "shadow_kuda"
        if kuda["meets"]
        else "manual_review"
    )
    return {
        "schema": "kuda.router-pilot.v1",
        "data": "local" if private else "synthetic",
        "example": None if private else example or "short",
        "gpu": gpu,
        "sm": sm,
        "torch": torch,
        "model": filename,
        "model_sha256": sha,
        "tokenizer_sha256": evidence.TOK,
        "llama_commit": run_hybrid.PIN,
        "runner_sha256": runner,
        "tickets": len(targets),
        "prefix_tokens": prefix,
        "buckets": buckets,
        "kuda_peak_torch_mib": round(
            max(r["engine"]["peak_torch_bytes"] for r in pairs["kuda"]) / 2**20
        ),
        "suffixes_in_bucket": sum(t <= prefix + buckets[-1] for t in first["tokens"]),
        "min_accuracy_pct": accuracy,
        "max_p95_ms": p95,
        "engines": results,
        "first_pass_agreement": sum(a == b for a, b in zip(*predicted.values(), strict=True)),
        "decision": decision,
    }


def recorded(variant, *, example=None, tiled=False):
    if example:
        require(variant == "9B", "Extended examples require 9B")
        return evidence.example_records(evidence.ROOT, example, tiled)
    require(not tiled, "Select an extended recorded example")
    stem = "main" if variant == "9B" else "tiny"
    pairs, peaks = {}, []
    for engine, mode in zip(ENGINES, ("lrs", "kgraph"), strict=True):
        pairs[engine] = []
        for idx in (1, 2):
            path = evidence.ROOT / "routes" / f"{stem}-{mode}{idx}.json"
            peaks.append(evidence.timing(path))
            record = evidence.read(path)
            evidence.check_engine(record, variant, engine, route=True)
            evidence.check_route(record, mode)
            pairs[engine].append(record)
    return pairs, max(peaks)


def live(args):
    require(sys.platform == "linux", "Live trials require a compatible Linux NVIDIA host")
    require(args.gpu >= 0, "Choose a physical GPU index")
    if args.tickets:
        load(args.tickets)  # fail before running either engine
    base = args.baseline.resolve(strict=True)
    manifest = evidence.read(base / "baseline.json")
    snap = baseline_manifest.inventory(base)
    require(
        all(manifest.get(k) == v for k, v in snap.items())
        and manifest.get("source_files_checked", 0) > 0,
        "Rebuild the trusted reference",
    )
    os.environ.update(HF_HUB_OFFLINE="1", DO_NOT_TRACK="1", TOKENIZERS_PARALLELISM="false")
    run_hybrid.select_gpu(args.gpu)
    filename, _, expected = evidence.MODELS[args.variant]
    folder = args.models / f"Qwen3.5-{args.variant}-GGUF"
    model, tok = folder / filename, folder / "tokenizer.json"
    require(
        baseline_manifest.checksum(model) == expected
        and baseline_manifest.checksum(tok) == evidence.TOK,
        "Verify pinned weights and tokenizer first",
    )
    pairs = {name: [] for name in ENGINES}
    peaks = []
    # Capture no raw customer text in the final report. Temporary runner input
    # contains reconstructible token IDs. Keep it on a local, private filesystem.
    with tempfile.TemporaryDirectory(dir="/dev/shm", prefix="kuda-pilot-") as tmp:
        directory = Path(tmp)
        os.environ["TMPDIR"] = tmp
        for i, name in enumerate(("llama.cpp", "kuda", "kuda", "llama.cpp")):
            target = directory / f"run-{i}.json"
            cmd = [
                sys.executable,
                str(run_hybrid.HERE / "hybrid_routes.py"),
                str(model),
                str(tok),
                str(target),
                "--reuse",
            ]
            if args.tickets:
                cmd.extend(["--private-tickets", str(args.tickets)])
            if args.example:
                cmd.extend(["--example", args.example])
            if args.tiled:
                cmd.append("--tiled")
            if name == "llama.cpp":
                cmd.extend(
                    [
                        "--llama-runner",
                        str(base / "router"),
                        "--llama-commit",
                        run_hybrid.PIN,
                        "--library-dir",
                        str(base / "build/bin"),
                    ]
                )
                for lib in args.library_dir:
                    cmd.extend(["--library-dir", str(lib)])
            elif not args.tiled:
                cmd.extend(["--graph-tokens", "32"])
            samples = run_hybrid.gated(cmd, target, args)
            peaks.append(max(sample["celsius"] for sample in samples))
            data = evidence.read(target)
            require(
                f"{data['engine']['sm']}-real" == snap["architecture"],
                "Reference architecture differs from tested GPU",
            )
            if name == "llama.cpp":
                require(
                    data["engine"]["runner_sha256"] == snap["files"]["router"],
                    "Unexpected runner executable",
                )
            pairs[name].append(data)
    return pairs, max(peaks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--live", action="store_true")
    mode.add_argument("--recorded", action="store_true")
    parser.add_argument("--variant", choices=evidence.MODELS, required=True)
    parser.add_argument("--min-accuracy", type=float, required=True, help="Minimum correct %%")
    parser.add_argument("--p95-ms", type=float, required=True, help="Maximum P95 in each process")
    parser.add_argument("--out", type=Path, required=True, help="New private output directory")
    parser.add_argument("--models", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--library-dir", type=Path, action="append", default=[])
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--example", choices=evidence.EXAMPLES, help="Additional public 9B workload"
    )
    source.add_argument(
        "--tickets", type=Path, help="Optional UTF-8 local JSONL with label and text"
    )
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument(
        "--tiled",
        action="store_true",
        help="Extra 9B Q4_K copies, 32/48/64 graphs and a longer shared prefix on both engines",
    )
    args = parser.parse_args()
    if (args.example or args.tiled) and args.variant != "9B":
        parser.error("Use --tiled and extended examples only with --variant 9B")
    if args.tiled and args.recorded and not args.example:
        parser.error("Recorded --tiled requires --example mixed or --example challenge")
    args.start_c, args.stop_c, args.timeout = 62, 85, 480
    thresholds(args.min_accuracy, args.p95_ms)
    if args.out.exists() or args.out.is_symlink():
        parser.error("Choose an unused private output directory")
    if args.recorded and (args.tickets or args.models or args.baseline or args.library_dir):
        parser.error("The recorded example accepts no local inputs")
    if args.live and (not args.models or not args.baseline):
        parser.error("Live comparisons require --models and --baseline")
    os.umask(0o077)
    pairs, peak = (
        live(args) if args.live else recorded(args.variant, example=args.example, tiled=args.tiled)
    )
    result = assess(
        pairs,
        args.variant,
        args.min_accuracy,
        args.p95_ms,
        private=bool(args.tickets),
        tiled=args.tiled,
        example=args.example,
    )
    result.update(origin="live" if args.live else "recorded", peak_c=peak)
    html = render(result)
    args.out.mkdir(parents=True, exist_ok=False)
    write_record(args.out / "summary.json", result)
    with (args.out / "report.html").open("x", encoding="utf8") as out:
        out.write(html)
    print(result["decision"], "Review report.html and summary.json locally.")


if __name__ == "__main__":
    main()
