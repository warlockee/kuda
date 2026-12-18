"""Offline checks of the Qwen2.5-0.5B GPU and engine captures."""

import math
from statistics import median

import pytest

from benchmarks import ada_serving as serving
from benchmarks.verify_targets import DATA, read

DEVICES = {
    70: "NVIDIA TITAN V",
    75: "NVIDIA GeForce RTX 2080",
    89: "NVIDIA GeForce RTX 4090",
}


@pytest.mark.parametrize("sm", DEVICES)
def test_decode_fusion_runs(sm):
    generations = []
    for compiler in ("kvcc", "nvcc"):
        row = read(DATA / f"mixed-qkv/sm_{sm}-{compiler}.json")
        assert row["gpu"] == DEVICES[sm]
        assert row["torch"] and row["repeats"] == 31
        assert set(row["batches"]) == {"1", "2", "3", "4"}
        for runs in row["batches"].values():
            assert set(runs) == {"separate", "grouped", "fused"}
            for run in runs.values():
                assert run["calls_per_graph"] == 64
                assert 0 < run["p25_us"] <= run["us"] <= run["p75_us"] < math.inf
                assert 0 < run["incremental_peak_mib"] < math.inf
        g = row["generation"]
        assert g["model_sha256"] == serving.WEIGHTS[serving.GGUF]
        assert g["tokenizer_sha256"] == serving.TOKENIZER
        assert (g["prompt_tokens"], g["mixed_layers"], g["total_layers"]) == (128, 12, 24)
        assert len(g["greedy"]) == 65
        assert all(type(i) is int and 0 <= i < 151936 for i in g["greedy"])
        assert set(g["samples"]) == {"on", "off"}
        for mode, samples in g["samples"].items():
            assert len(samples) == 10
            assert all(0 < s[k] < math.inf for s in samples for k in ("first_ms", "decode_ms"))
            assert g["median_decode_tokens_s"][mode] == round(
                64000 / median(s["decode_ms"] for s in samples), 3
            )
        generations.append(g["greedy"])
    assert generations[0] == generations[1]


def test_vllm_ada():
    serving.matrix()


@pytest.mark.parametrize("field", ["cache", "token", "projection", "http", "image"])
def test_detect_inconsistent_capture(field):
    row = read(DATA / "ada-serving/gguf-kvcc.json")
    if field == "cache":
        row["prefix"]["cached_tokens"][1] = 0
    elif field == "token":
        row["prefix"]["warm"][0][0] += 1
    elif field == "projection":
        row["prefix"]["projections"].remove([5, 5, 8])
    elif field == "http":
        row["http"]["traces"].pop()
    else:
        row["cubin_sha256"].pop("quant")
    with pytest.raises(ValueError):
        serving.verify(row, read(DATA / "kvcc.json"))
