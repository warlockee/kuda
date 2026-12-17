"""Render tables from verified resident Qwen2.5-7B runs. Python standard library only."""

import argparse
from pathlib import Path

if __package__:
    from .verify_serving import ROOT, combined, read, require
else:
    from verify_serving import ROOT, combined, read, require

ROUTES = {
    "default": "Engine",
    "attention": "KUDA attention",
    "full": "KUDA attention + projections",
}
ENGINES = {"official": "vLLM 0.19.1", "cat": "1Cat-vLLM 1.6.1+cu128"}


def ratio(run, baseline, case):
    if case not in baseline:
        return "—"
    return f"{run[case]['tokens_per_s'] / baseline[case]['tokens_per_s']:.3f}×"


def render(data):
    rows = data["results"]
    measured = [r for r in rows.values() if "single" in r]
    peak = max(r["max_temp_c"] for r in measured)
    flags = sum(r["thermal_flags"] for r in measured)
    require(data["unique_outputs"]["single"] == 1, "Unmatched 32-token responses")
    text = [
        "# Qwen2.5-7B-Instruct on TITAN V",
        "",
        "[Protocol and interpretation](../../../SERVING.md) · [Summary](summary.json) · [Raw engine records](raw)",
        "",
        (
            f"{data['sessions']} engine sessions covered {len(rows)} routes in both orders. "
            f"{len(measured)} routes generated tokens. The hottest sample was {peak} °C. "
            f"Thermal slowdown flags appeared in {flags} samples."
        ),
        "",
        (
            "Throughput counts generated tokens per second including first-token latency. "
            "TTFT is time to first token in milliseconds. Each throughput estimate uses the median duration of ten timed batches, five from each pass. "
            "The two ratio columns divide throughput by the engine default in the same format. A dash indicates an unavailable comparison."
        ),
        "",
        (
            f"All single requests generated the same 32 tokens. The four-request workload generated 78 tokens with {data['unique_outputs']['staggered']} distinct output sequences across routes. "
            "The last column shows the first eight digits of the SHA-256 digest of each four-request output. Different digests mean different generated tokens."
        ),
    ]
    for engine, label in ENGINES.items():
        text.extend(
            [
                "",
                f"## {label}",
                "",
                "| Format | Route | Single tok/s | Ratio | TTFT | Decode tok/s | Four tok/s | Ratio | Four TTFT | Output digest |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
            ]
        )
        for model, title in (("q4", "Q4_K_M"), ("awq", "AWQ"), ("gptq", "GPTQ")):
            base = f"{engine}-{model}-"
            baseline = rows[base + "default"]
            for mode, route in ROUTES.items():
                row = rows[base + mode]
                cells = [title, route]
                if "unsupported" in row:
                    cells.extend([f"Requires sm_{row['minimum_sm']}"] + ["—"] * 7)
                else:
                    one, four = row["single"], row["staggered"]
                    cells.extend(
                        [
                            f"{one['tokens_per_s']:.2f}",
                            ratio(row, baseline, "single"),
                            f"{one['first_ms']['median']:.2f}",
                            f"{one['decode_tps']['median']:.2f}",
                            f"{four['tokens_per_s']:.2f}",
                            ratio(row, baseline, "staggered"),
                            f"{four['first_ms']['median']:.2f}",
                            ", ".join(h[:8] for h in four["output_sha256"]),
                        ]
                    )
                text.append("| " + " | ".join(cells) + " |")
    text.extend(
        [
            "",
            "## Standalone GGUF",
            "",
            "This separate measurement runs without a server or request scheduler. Both engines generated the same 32 tokens as the single-request serving test.",
            "",
            "| Engine | End-to-end tok/s | TTFT | Decode tok/s | Duration (ms) |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for name, label in (("llama", "llama.cpp"), ("kuda", "KUDA")):
        r = data["standalone"][name]
        text.append(
            f"| {label} | {r['tokens_per_s']:.2f} | {r['first_ms']['median']:.2f} | "
            f"{r['decode_tps']['median']:.2f} | {r['total_ms']['median']:.2f} |"
        )
    text.extend(
        [
            "",
            "## One paged attention layer",
            "",
            (
                "CUDA graph replay over a populated KV cache. Times are medians in microseconds, measured with CUDA events. "
                "The ratio divides the fixed schedule time by the automatic schedule time. Values below one indicate a slower automatic schedule."
            ),
            "",
            "| GPU | Batch | Cached tokens | Fixed (µs) | Auto (µs) | Ratio | Max abs. error |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for sm, label in (("70", "TITAN V"), ("75", "RTX 2080")):
        for key, r in data["paged"][sm].items():
            b, n = key[1:].split("_n")
            text.append(
                f"| {label} | {b} | {n} | {r['single_us']['median']:.3f} | "
                f"{r['auto_us']['median']:.3f} | {r['ratio']:.3f}× | {r['max_abs_error']:.3g} |"
            )
    return "\n".join(text) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path, nargs="?", default=ROOT / "titan-v/serving")
    p.add_argument(
        "--write", action="store_true", help="Create a new tables.md next to summary.json"
    )
    args = p.parse_args()
    data = combined(args.directory)
    require(read(args.directory / "summary.json") == data, "Recompute summary.json from raw runs")
    path = args.directory / "tables.md"
    actual = render(data)
    if args.write:
        with path.open("x", encoding="utf-8", newline="\n") as out:
            out.write(actual)
    require(path.read_text(encoding="utf-8") == actual, "Table drift")
    print(
        "Verified serving tables, including both orders, refusals, standalone runs and paged attention."
    )


if __name__ == "__main__":
    main()
