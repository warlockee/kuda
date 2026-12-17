"""Make a portable, offline English or Chinese report from the published results."""

import argparse
import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def pooled_media(root):
    """Pool independent warm measurements. Never average process medians."""
    sessions = [
        read(root / p)
        for p in ("media.json", "media-2.json", "media-3.json")
        if (root / p).is_file()
    ]
    result = {"reps": sum(s["reps"] for s in sessions)}
    for task in ("asr", "asr_zh", "tts", "vision"):
        timing = {}
        for method in sessions[0][task]["timing"]:
            times = [ms for s in sessions for ms in s[task]["timing"][method]["warm_ms"]]
            if len(times) != result["reps"]:
                raise ValueError(f"Incomplete {task} timings for {method}")
            quartiles = statistics.quantiles(times, n=4, method="inclusive")
            timing[method] = dict(zip(("p25_ms", "median_ms", "p75_ms"), quartiles))
        result[task] = {"timing": timing}
    return result


def collect(root):
    data = {}
    for name, folder in (("cpu", root), ("gpu", root / "sampler"), ("long", root / "long")):
        table = {}
        for item in read(folder / "summary.json"):
            table.setdefault(item["model"], {})[item["backend"]] = item
        data[name] = table
    data["list"], data["code"] = {}, {}
    for f in sorted((root / "generation").glob("*.json")):
        d = read(f)
        pair = {}
        for engine in ("kuda", "llama"):
            v = d[engine]
            pair[engine] = {key: v[key] for key in ("first_ms", "decode_tps", "total_ms")}
            pair[engine]["comparisons"] = v["first_sequence"]["tokens"]
        pair["kuda"].update({"prompt": len(d["prompt_ids"]), "matched_llama": d["shared_prefix"]})
        data[d["task"]][Path(d["model"]).stem] = pair
    data["bf_models"] = []
    for f in sorted((root / "bf16").glob("*.json")):
        d = read(f)
        for mode in ("torch_fp32", "torch_bf16", "frozen"):
            v = d[mode]
            data["bf_models"].append(
                {
                    "name": d["checkpoint"],
                    "mode": mode,
                    "ms": v["median_ms"],
                    "graph": v["graph_median_ms"],
                    "matched": v["matched_top1_of_128"],
                }
            )
    data["quality"] = {f.stem: read(f) for f in sorted((root / "quality").glob("*.json"))}
    data["routes"] = []
    for f in sorted((root / "routes").glob("*.json")):
        record = read(f)
        for key in ("kuda", "llama", "transformers"):
            if key in record:
                record[key].pop("runs")
        data["routes"].append(record)
    data["media"] = pooled_media(root)
    data["bfloat"] = read(root / "bfloat.json")["projections"]
    data["thermal"] = {}
    for f in sorted((root / "thermal").glob("*.json")):
        record = read(f)
        data["thermal"].setdefault(Path(record["model"]).stem, {})[record["engine"]] = {
            "start": record["initial"]["temp_c"],
            "end": record["max_c"],
            "samples": len(record["observations"]),
            **{k: record[k] for k in ("first_ms", "decode_tps", "hw_samples", "sw_samples")},
        }
    data["kernels"] = read(root / "kernels.json")
    return data


def render(data, lang="en"):
    source = (HERE / "dashboard.html.in").read_text(encoding="utf-8")
    safe = json.dumps(data, allow_nan=False, ensure_ascii=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    return source.replace("@@LANG@@", lang).replace("@@RESULTS@@", safe)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--input", type=Path, default=HERE / "results/titan-v")
    parser.add_argument("--lang", choices=("zh-CN", "en"), default="en")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".html":
        parser.error("Use an HTML output path")
    html = render(collect(args.input), args.lang)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(html, encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
