"""Offline consistency checks for the published observations. Requires only Python."""

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path

from report import read, stats, summarize


def require(flag, message):
    if not flag:
        raise ValueError(message)


def check_digest(path, expected):
    with path.open("rb") as f:
        h = hashlib.sha256()
        while data := f.read(8 * 1024 * 1024):
            h.update(data)
    require(h.hexdigest() == expected, f"SHA-256 mismatch for {path.name}")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def language(directory, manifest, prompt, controls):
    root = directory / "runs"
    other = directory / "reverse"
    files = sorted(root.glob("*.jsonl"))
    expected = load(directory / "summary.json")
    observed = [summarize(f, other) for f in files]
    require(observed and observed == expected, f"Regenerate {directory}/summary.json")
    models = sorted({x["model"] for x in observed})
    engine_names = {"kuda", "llama"}
    candidates = {f"{m}-{b}.jsonl" for m in models for b in engine_names}
    require({p.name for p in other.glob("*.jsonl")} == candidates, "Missing reverse sessions")
    require(candidates <= {p.name for p in files}, "Missing initial sessions")
    for p in [*files, *other.glob("*.jsonl")]:
        runs, _, ids = read(p)
        require([r["iteration"] for r in runs] == list(range(-3, 9)), f"Missing runs in {p}")
        require(
            len(ids) == 65 and all(type(t) is int and t >= 0 for t in ids), f"Token count in {p}"
        )
        for row in runs:
            require(
                all(math.isfinite(row[k]) and row[k] > 0 for k in ["first_ms", "decode_ms"]), str(p)
            )
    for item in observed:
        require(item["stable_top1"], "Top-1 changed across measured repetitions")
    for m in models:
        key = m + ".gguf"
        f = manifest["checkpoints"][key]["fixture"]
        if prompt != 128:
            f = "qwen-1024"
        path = manifest["fixtures"][f]
        require(path["tokens"] == prompt + 64, f"Wrong fixture length for {m}")
        if not controls:
            continue
        ref = load(directory / "quality" / (m + ".json"))
        k = read(root / (m + "-kuda.jsonl"))[-1]
        l = read(root / (m + "-llama.jsonl"))[-1]
        diff = [i for i, pair in enumerate(zip(k, l)) if pair[0] != pair[1]]
        require(ref["model"] == key and ref["positions"] == len(k), m)
        require(ref["scored_continuation"] == 64, m)
        require(diff == [d["index"] for d in ref["disagreements"]], m + " quality IDs")
        for row in ref["disagreements"]:
            for b, ids in (("kuda", k), ("llama", l)):
                first, second = row[b + "_top2"]
                require(first[0] == ids[row["index"]], m + " first ID")
                require(abs(first[1] - second[1] - row[b + "_margin"]) < 0.000011, m + " margin")
        for b in ("kuda", "llama"):
            require(
                math.isclose(math.exp(ref[b]["mean_nll"]), ref[b]["perplexity"], rel_tol=2e-6),
                m + " NLL",
            )
        standard = load(root / (m + "-standard.json"))
        require([(row["n_prompt"], row["n_gen"]) for row in standard] == [(128, 0), (0, 64)], m)
        for row in standard:
            require(row["flash_attn"] and row["n_gpu_layers"] == 99, m + " GPU settings")
            require(
                len(row["samples_ts"]) == 7 and row["model_filename"] == key,
                m + " upstream benchmark",
            )
            require(
                math.isclose(statistics.mean(row["samples_ts"]), row["avg_ts"], rel_tol=0.0001),
                m + " upstream mean",
            )
    print(f"{directory.name}  {len(models)} models, {len(files) + len(candidates)} process runs")
    return models


def media(path):
    data = load(path)
    for task in ("asr", "asr_zh", "tts", "vision"):
        for label, vals in data[task]["timing"].items():
            times = vals["warm_ms"]
            require(len(times) == data["reps"], f"{task} {label} repetitions")
            q = statistics.quantiles(times, n=4, method="inclusive")
            for v, key in zip(q, ["p25_ms", "median_ms", "p75_ms"]):
                require(abs(v - vals[key]) <= 0.0001, f"{task} {label} {key}")
    for task in ("asr", "asr_zh"):
        checks = data[task]["quality"]
        require(
            checks["equal_ids"]
            and all(checks[k]["errors"] == 0 for k in ("hf", "kuda", "faster_whisper")),
            task,
        )
    require(data["vision"]["cosine"] > 0.999, "Vision check")
    require(all(r["errors"] == 0 for r in data["tts"]["round_trip"]), "TTS round trip")


def router(path):
    d = load(path)
    for name in ("kuda", "llama", "transformers"):
        if name not in d:
            continue
        result = d[name]
        n = len(d["targets"])
        require(n == 24 and len(result["runs"]) == n * (d["reps"] + d["warmup"]), str(path))
        warm = [r for r in result["runs"] if r["iteration"] >= 0]
        require([r["query"] for r in warm] == list(range(n)) * d["reps"], str(path))
        predicted = [r["label"] for r in warm[:n]]
        require(predicted == result["selected"], str(path))
        require(
            result["stable"] == all(r["label"] == predicted[r["query"]] for r in warm), str(path)
        )
        hits = [a == b for a, b in zip(predicted, d["targets"])]
        require(
            [sum(hits), sum(hits[:12]), sum(hits[12:])]
            == [result[k] for k in ("correct", "correct_en", "correct_zh")],
            str(path),
        )
        ms = [r["ms"] for r in warm]
        require(round(statistics.median(ms), 4) == result["median_ms"], str(path))
        require(
            round(statistics.quantiles(ms, n=20, method="inclusive")[-1], 4) == result["p95_ms"],
            str(path),
        )


def generation(path):
    d = load(path)
    engines = ("kuda", "llama")
    require(d["order"] == ["llama", "kuda", "kuda", "llama"], "Generation order")
    require(d["prompt_ids"] and d["task"] in ("list", "code"), str(path))
    sequences = []
    for engine in engines:
        run = d[engine]
        rows = run["runs"]
        require(
            [x["iteration"] for x in rows] == list(range(-d["warmup"], d["reps"])) * 2, str(path)
        )
        warm = [r for r in rows if r["iteration"] >= 0]
        tokens = warm[0]["top1"]
        sequences.append(tokens)
        require(len(tokens) == run["first_sequence"]["tokens"], str(path))
        require((tokens[-1] in d["stop"]) == run["first_sequence"]["stopped"], str(path))
        require(all(r["top1"] == tokens for r in warm) == run["stable"], str(path))
        for r in warm:
            predicted = r["top1"]
            require(not any(x in d["stop"] for x in predicted[:-1]), str(path))
            require(1 < len(predicted) <= d["limit"], str(path))
            require(len(predicted) == d["limit"] or predicted[-1] in d["stop"], str(path))
            require(r["first_ms"] > 0 and r["decode_ms"] > 0, str(path))
        require(stats([r["first_ms"] for r in warm]) == run["first_ms"], str(path))
        require(stats([r["first_ms"] + r["decode_ms"] for r in warm]) == run["total_ms"], str(path))
        require(
            stats([1000 * (len(r["top1"]) - 1) / r["decode_ms"] for r in warm])
            == run["decode_tps"],
            str(path),
        )
    a, b = sequences
    prefix = next((i for i, (p, q) in enumerate(zip(a, b)) if p != q), min(len(a), len(b)))
    require(d["first_sequences_equal"] == (a == b) and d["shared_prefix"] == prefix, str(path))


def controls(root):
    frames = list((root / "thermal").glob("*.json"))
    require(len(frames) == 4, "Missing cooldown controls")
    for path in frames:
        d = load(path)
        samples = d["observations"]
        require(d["initial"]["temp_c"] <= 65 and len(samples) >= 2, str(path))
        require(d["max_c"] == max(s["temp_c"] for s in samples), str(path))
        for kind in ("sw", "hw"):
            require(sum(s[kind + "_slowdown"] for s in samples) == d[kind + "_samples"], str(path))
        require([r["iteration"] for r in d["runs"]] == list(range(-3, 9)), str(path))
        warm = d["runs"][3:]
        require(stats([r["first_ms"] for r in warm]) == d["first_ms"], str(path))
        require(stats([64000 / r["decode_ms"] for r in warm]) == d["decode_tps"], str(path))
        name = Path(d["model"]).stem + "-" + d["engine"] + ".jsonl"
        ids = read(root / "long/runs" / name)[-1]
        require(all(r["top1"] == ids for r in warm), str(path))
    for row in load(root / "index.json"):
        for key in ("full", "model_only"):
            times = row[key + "_ms"]
            require(
                len(times) == 4
                and min(times) > 0
                and statistics.median(times) == row[key + "_median_ms"],
                str(row),
            )
    g = load(root / "gguf.json")
    require(len(g["checkpoints"]) == 6, "GGUF checkpoint coverage")
    for row in g["checkpoints"]:
        parts = list(row["formats"].values())
        require(row["values"] == sum(r["values"] for r in parts), row["model"])
        for r in parts:
            require(
                r["rows"] == r["tensors"] * g["rows_per_matrix"] and r["different_zero_sign"] == 0,
                row["model"],
            )
    b = load(root / "bfloat.json")["projections"]
    require(len(b) == 5 and all(x["frozen_nonfinite_outputs"] == 0 for x in b), "BF16 outputs")
    for v in b:
        m, n, k = v["mnk"]
        require(sum(v["frozen_inputs_scaled_fp32"]) == m and k > 0 and n > 0, "BF16 input counts")
        require(
            all(0 < r["p25_us"] <= r["us"] <= r["p75_us"] for r in v["timing"].values()),
            "BF16 quartiles",
        )
    for d in load(root / "draft.json"):
        require(len(d["runs"]) == 6, "Draft runs")
        for r in d["runs"]:
            require(r["target_ids"] == r["verified_ids"], "Draft output")
            require(
                0 <= r["accepted"] <= r["proposed"] == d["lookahead"] * r["verification_steps"],
                "Draft counts",
            )
    for model, row in load(root / "dual.json").items():
        require(row["answer"].strip().lower().startswith("paris"), model)
        for r in row["observations"]:
            if "graph_exact" in r:
                require(r["graph_exact"] and r["same_top1"] and r["cosine_min"] > 0.9999, model)
            else:
                require(r["decode_tps"] > 0 and len(r["peak_mib"]) == 2, model)
    checks = load(root / "models.json")
    require(len(checks["models"]) == 5, "Fused model checks")
    for row in checks["models"]:
        require(row["max_abs_fused_vs_split"] == 0 and len(row["answers"]) == 4, row["model"])
    for model, tests in checks["hf"].items():
        require(
            len(tests) == 3
            and all(x["min_cosine"] > 0.999 and x["same_top1"] == x["compared"] for x in tests),
            model,
        )
    outputs = sorted((root / "generation").glob("*.json"))
    require(len(outputs) == 4, "Generation prompts")
    for path in outputs:
        generation(path)
    print("Verified generation, GGUF, BF16, draft, dual GPU and thermal controls")


def adapters(root, manifest):
    bf = sorted((root / "bf16").glob("*.json"))
    require(len(bf) == 2, "Missing BF16 model sessions")
    for path in bf:
        d = load(path)
        require(not d["reports_native_bf16"], str(path))
        for k in ["torch_fp32", "torch_bf16", "bf16_with_fp32_sdpa", "frozen"]:
            state = d[k]
            require(0 <= state["matched_top1_of_128"] <= 128, str(path))
            require(state["answers"] == d["torch_fp32"]["answers"], str(path))
            require(
                math.isfinite(state["next_token_nll"]) and state["min_cosine"] > 0.98, str(path)
            )
            for prefix in ["", "graph_"]:
                ms = state[prefix + "warm_ms"]
                require(
                    len(ms) == d["reps"]
                    and min(ms) > 0
                    and statistics.median(ms) == state[prefix + "median_ms"],
                    str(path),
                )
        s = d["frozen"]
        require(0 <= s["exception_rows"] <= s["weight_rows"], str(path))
        require(s["linears"] == 7 * s["attention_paths_per_forward"]["bf16_fp32"] + 1, str(path))

    expected = {}
    for engine in ("sampler", "long"):
        for f in (root / engine / "runs").glob("*-kuda.jsonl"):
            key = f.name.removesuffix("-kuda.jsonl") + ".gguf"
            expected[key, engine] = read(f)[2]
    for f in (root / "generation").glob("*.json"):
        d = load(f)
        expected[d["model"], "generate-" + d["task"]] = next(
            x["top1"] for x in d["kuda"]["runs"] if x["iteration"] == 0
        )
    require({k[0] for k in expected} == set(manifest["checkpoints"]), "Replay model coverage")
    for label in ("kernels", "kvcc-cache"):
        records = load(root / "regression" / (label + ".json"))
        seen = set()
        for entry in records:
            for case in entry["checks"]:
                key = entry["model"], case["case"]
                require(key not in seen, "Duplicate replay case")
                seen.add(key)
                ids = expected[key]
                digest = hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()
                require(len(ids) == case["matched"] and digest == case["sha256"], str(key))
        require(seen == set(expected), "Missing regression cases")
    print(
        f"Verified {len(bf)} BF16 models and {sum(map(len, expected.values()))} token decisions per compiler"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory", nargs="?", type=Path, default=Path(__file__).parent / "results/titan-v"
    )
    parser.add_argument(
        "--weights", nargs="+", type=Path, help="Also verify local GGUF files by name"
    )
    args = parser.parse_args()
    root = args.directory
    manifest = load(root / "manifest.json")
    for label, item in manifest["fixtures"].items():
        path = root / "fixtures" / (label + ".ids")
        check_digest(path, item["sha256"])
        require(len(path.read_text().split()) == item["tokens"], str(path))
    for f in args.weights or []:
        check_digest(f, manifest["checkpoints"][f.name]["sha256"])
    matched = language(root, manifest, 128, True)
    sampled = language(root / "sampler", manifest, 128, False)
    require(matched == sampled, "Different model sets")
    language(root / "long", manifest, 1024, False)
    for m in matched:
        for b in ("llama", "kuda"):
            name = m + "-" + b + ".jsonl"
            require(
                read(root / "runs" / name)[-1] == read(root / "sampler/runs" / name)[-1],
                name + " decisions changed between protocols",
            )
    for f in ("media.json", "media-2.json", "media-3.json"):
        media(root / f)
    controls(root)
    adapters(root, manifest)
    routes = sorted((root / "routes").glob("*.json"))
    require(len(routes) == 9, "Missing routing records")
    for p in routes:
        router(p)
    for item in load(root / "kernels.json")["projection"]:
        if item["m"] == 1:
            require(
                round(item["packed_bytes"] / item["us"] / 1000, 2) == item["effective_gb_s"],
                str(item),
            )
    print(f"Verified {len(routes)} routing fixtures, media timings and GEMV byte rates")


if __name__ == "__main__":
    main()
