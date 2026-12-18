"""Collect native execution evidence or check a previously captured report offline."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import statistics
from pathlib import Path

if __package__:
    from ._records import write_record
    from .kepler_models import TITAN, inputs
    from .verify_targets import ARCHS, CURRENT, DATA, archived, fingerprints, read, require
else:
    from _records import write_record
    from kepler_models import TITAN, inputs
    from verify_targets import ARCHS, CURRENT, DATA, archived, fingerprints, read, require

LABEL = "Native KUDA GPU execution"
WIDTHS = (32, 64, 80, 96, 128)
CONTEXTS = (21, 1027)
ERRORS = {"dense", "dq", "dk", "dv", "paged_prefill", "paged_decode"}


def gguf_check(model_path, device):
    import torch

    from kuda.model import Decoder

    info, ids, fixture = inputs(model_path.name)
    require(model_path.stat().st_size == info["bytes"], "Wrong checkpoint size")
    digest = hashlib.sha256()
    with model_path.open("rb") as f:
        while block := f.read(8 << 20):
            digest.update(block)
    require(info["sha256"] == digest.hexdigest(), "Wrong checkpoint hash")
    with torch.inference_mode():
        tokens = torch.tensor(ids, device=device, dtype=torch.long)
        decoder = Decoder.load(model_path, device=device)
        session = decoder.session(256, graph=True, prefill_graph=True)
        prompt = tokens[:128].view(1, -1)
        logits = session.prefill(prompt)
        top, losses = [], []
        for end in range(128, len(ids) + 1):
            scores = logits.reshape(-1).float()
            require(bool(scores.isfinite().all()), "Invalid logits")
            top.append(scores.argmax().item())
            if end < len(ids):
                losses.append(-scores.log_softmax(-1)[ids[end]].item())
                logits = session.step(tokens[end : end + 1])
        generated = session.generate(prompt, 32)
        require(torch.equal(generated, session.generate(prompt, 32)), "Unstable graph replay")
        return {
            "name": model_path.name,
            "sha256": info["sha256"],
            "fixture_sha256": fixture,
            "top1": top,
            "nll": losses,
            "vocab": decoder.vocab,
            "greedy": generated[0].tolist(),
        }


def collect(index, model):
    import torch

    from kuda import _driver as drv
    from kuda._paths import target
    from kuda.doctor import check_device

    with torch.cuda.device(index):
        device = torch.device("cuda", index)
        sm = drv.capability(device)
        require(sm in ARCHS, "Unsupported GPU")
        modules, compilers = {}, set()
        for module in sorted(fingerprints()):
            path = target(module, sm)
            meta = read(path.with_suffix(".json"))
            data = path.read_bytes()
            require(
                data[:6] == b"\x7fELF\x02\x01" and data[48] == sm == meta["arch"], "Wrong native SM"
            )
            require(hashlib.sha256(data).hexdigest() == meta["sha256"], "Corrupt cubin")
            modules[module] = meta["sha256"]
            compilers.add((meta["compiler"], meta["version"]))
        require(len(compilers) == 1, "Mixed compiler cache")
        ((compiler, version),) = compilers
        # First use occurs here, after inspecting the images, in a fresh process.
        tested = check_device(index, full=True)
        generation = gguf_check(model, device) if model else None
        torch.cuda.synchronize(device)
        lib = drv._lib()
        driver = ctypes.c_int()
        drv._check(lib.kuDriverGetVersion(ctypes.byref(driver)), lib)
        functions = {}
        with drv._lock:
            for name in modules:
                _, symbols = drv._module(lib, sm, name)
                for func in symbols.values():
                    binary = ctypes.c_int()
                    drv._check(lib.kuFuncGetAttribute(ctypes.byref(binary), 6, func), lib)
                    require(binary.value == sm, "Driver selected a different SM")
                functions[name] = sorted(symbols)
        return {
            "evidence": LABEL,
            "compiler": compiler,
            "version": version,
            "cubin_sha256": modules,
            "driver_api": driver.value,
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
            "device": tested,
            "functions": functions,
            "model": generation,
        }


def compare(model):
    info, _, fixture = inputs(model["name"])
    require(
        model["sha256"] == info["sha256"] and model["fixture_sha256"] == fixture,
        "Wrong GGUF or input",
    )
    top, losses, generated = model["top1"], model["nll"], model["greedy"]
    require(
        len(top) == 65 and len(generated) == 32 and generated[0] == top[0], "Bad prediction count"
    )
    require(
        type(model["vocab"]) is int
        and 0 < model["vocab"] <= 1 << 24
        and all(type(i) is int and 0 <= i < model["vocab"] for i in top + generated),
        "Bad token",
    )
    require(
        len(losses) == 64 and all(type(v) is float and math.isfinite(v) and v >= 0 for v in losses),
        "Invalid loss",
    )
    summary = {"name": model["name"], "mean_nll": round(statistics.mean(losses), 6)}
    for label in ("kuda", "llama"):
        stem = Path(model["name"]).stem
        path = TITAN / "runs" / f"{stem}-{label}.jsonl"
        rows = [json.loads(x) for x in path.read_text().splitlines()]
        fixed = [row["top1"] for row in rows if row["iteration"] >= 0]
        require(
            len(fixed) == 9 and all(x == fixed[0] and len(x) == 65 for x in fixed),
            "Unstable baseline",
        )
        summary[label + "_differences"] = [
            i for i, (x, y) in enumerate(zip(top, fixed[0])) if x != y
        ]
    return summary


def verify(row, images=None):
    require(
        row["evidence"] == LABEL
        and type(row["driver_api"]) is int
        and row["driver_api"] > 0
        and row["torch"]
        and row["cuda"],
        "Missing runtime information",
    )
    device = row["device"]
    sm = device["sm"]
    require(type(sm) is int and sm in ARCHS and device["name"], "Wrong device")
    backend = row["compiler"]
    require(backend in ("kvcc", "nvcc", "nvcc-volta"), "Unknown compiler")
    if images is None and backend == "nvcc-volta":
        raise ValueError("Use --images with the corresponding nvcc-volta report")
    historic = images is None and "hybrid" not in row["cubin_sha256"]
    base = DATA if historic else CURRENT
    manifest = read(images or base / (backend + ".json"))
    require(
        manifest["compiler"] == backend
        and row["version"] == manifest["version"]
        and (archived(manifest) if historic else manifest["sources"] == fingerprints()),
        "Compiler or source mismatch",
    )
    require(f"sm_{sm}" in manifest["targets"], "Missing binary target")
    expected = manifest["targets"][f"sm_{sm}"]["modules"]
    require(
        row["cubin_sha256"] == {k: v["sha256"] for k, v in expected.items()}, "Wrong cubin hashes"
    )
    calls = row["functions"]
    require(
        calls.keys() == expected.keys()
        and all(
            symbols == sorted(set(symbols)) and len(symbols) <= expected[name]["entries"]
            for name, symbols in calls.items()
        ),
        "Invalid symbol list",
    )
    require(all(calls[k] for k in ("attention", "quant", "prefill")), "Missing native launches")
    require(
        {"pack_5", "mv_5_1", "unpack_5"} <= set(calls["quant"])
        and any(sym.startswith("mm_5_") for sym in calls["prefill"]),
        "Missing W5 launches",
    )
    dtypes = ["torch.float16", "torch.bfloat16"]
    require(set(device["attention"]) == set(dtypes), "Missing precision")
    for dtype in dtypes:
        cases = device["attention"][dtype]
        require(
            [(v["width"], v["kv_tokens"]) for v in cases]
            == [(w, n) for w in WIDTHS for n in CONTEXTS],
            "Incomplete attention sweep",
        )
        prefix = "attn" if dtype == "torch.float16" else "attn_bf16"
        tag = "f16" if dtype == "torch.float16" else "bf16"
        wide = dtype == "torch.bfloat16" and sm < 80
        if wide:
            prefix, tag = "attn_wide", "wide"
        expected_calls = {"cache_write", f"{prefix}_delta", f"paged_merge_{tag}"}
        if wide:
            prefix += "_local"
        for w in WIDTHS:
            expected_calls.update([f"{prefix}_{w}", f"{prefix}_dq_{w}", f"{prefix}_dkv_{w}"])
            if wide:
                expected_calls.update(
                    (f"paged_local_decode_wide_{w}", f"paged_local_split_wide_{w}")
                )
            else:
                for kind in ("decode", "prefill", "split"):
                    expected_calls.add(f"paged_{kind}_{tag}_{w}")
        require(expected_calls.issubset(calls["attention"]), "Missing attention kernels")
        for case in cases:
            values = case["max_abs_error"]
            require(
                values.keys() == ERRORS
                and all(type(x) is float and math.isfinite(x) and x >= 0 for x in values.values()),
                "Invalid error",
            )
    require(
        device["linear"] == {f"W{w}A16": "decode and prefill passed" for w in (4, 5, 6, 8)},
        "Missing quantization check",
    )
    if row["model"] is not None:
        require(calls["gguf"] and calls["fusion"], "Missing decoder kernels")
        return compare(row["model"])


def ada_matrix(directory=DATA / "ada"):
    """Cross-check published Ada captures against both compilers and TITAN V references."""
    reports = {}
    for file in sorted(directory.glob("*.json")):
        row = read(file)
        summary = verify(row)
        require(
            summary
            and row["device"]["sm"] == 89
            and row["device"]["name"] == "NVIDIA GeForce RTX 4090",
            "Wrong Ada hardware",
        )
        key = (summary["name"], row["compiler"])
        require(
            file.stem == f"{Path(key[0]).stem}-{key[1]}" and key not in reports,
            "Unexpected record name",
        )
        reports[key] = row
        print(row["compiler"], json.dumps(summary))
    models = ("Qwen3-8B-Q4_K_M.gguf", "Qwen3-8B-Q6_K.gguf")
    require(
        reports.keys() == {(m, c) for m in models for c in ("kvcc", "nvcc")},
        "Incomplete Ada matrix",
    )
    for name in models:
        a, b = (reports[name, c] for c in ("kvcc", "nvcc"))
        require(
            all(a[k] == b[k] for k in ("torch", "cuda", "driver_api", "functions")),
            "Mismatched Ada runtime or kernel coverage",
        )
        for field in ("top1", "greedy"):
            l, r = (v["model"][field] for v in (a, b))
            differences = [i for i, (x, y) in enumerate(zip(l, r, strict=True)) if x != y]
            print(name, field, "compiler differences", differences)
    return reports


def hybrid_matrix(ada, directory=DATA / "torch-models"):
    """Compare the source build on Volta with the same GGUFs on official Ada PyTorch."""
    files = {f"{Path(m).stem}-{c}.json" for m, c in ada}
    require({p.name for p in directory.glob("*.json")} == files, "Incomplete Volta matrix")
    results = {}
    for (name, compiler), baseline in ada.items():
        file = directory / f"{Path(name).stem}-{compiler}.json"
        row = read(file)
        require(
            row["device"]["sm"] == 70
            and row["device"]["name"] == "NVIDIA TITAN V"
            and row["compiler"] == compiler
            and row["cuda"] == "12.9"
            and row["torch"] == "2.16.0+ku129.multi.kv135"
            and baseline["torch"] == "2.16.0+cu132",
            f"Wrong paired environment in {file.name}",
        )
        result = verify(row)
        got, expected = row["model"], baseline["model"]
        require(
            result
            and all(
                got[key] == expected[key] for key in ("name", "sha256", "fixture_sha256", "vocab")
            ),
            "Different model or input",
        )
        for key in ("top1", "greedy"):
            result[f"ada_{key}_differences"] = [
                i for i, (a, b) in enumerate(zip(got[key], expected[key], strict=True)) if a != b
            ]
        results[name, compiler] = result
        print("TITAN V", compiler, json.dumps(result))
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("record", type=Path, nargs="?", help="Omit to check published Ada results")
    p.add_argument("--capture", action="store_true")
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--model", type=Path)
    p.add_argument("--images", type=Path, help="Matching local verify_arch.py output")
    a = p.parse_args()
    if a.record is None:
        if a.capture or a.model or a.images:
            p.error("Supply a record path for a single run")
        ada = ada_matrix()
        hybrid_matrix(ada)
        return
    if a.model and not a.capture:
        p.error("Supply --capture to evaluate a model")
    if a.capture:
        if a.record.exists():
            p.error("Use a new record path")
        row = collect(a.device, a.model)
        verify(row, a.images)
        write_record(a.record, row)
    row = read(a.record)
    summary = verify(row, a.images)
    print(
        row["device"]["name"],
        row["compiler"],
        sum(map(len, row["functions"].values())),
        "native symbols in record",
    )
    if summary:
        print(json.dumps(summary))


if __name__ == "__main__":
    main()
