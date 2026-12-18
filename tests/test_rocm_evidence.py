"""Exercise the RX 7600 XT evidence with no ROCm or model dependencies."""

import copy

import pytest

from benchmarks import verify_rocm as evidence


def test_rocm_evidence():
    probe, answers, stats = evidence.collect(evidence.ARCHIVE)
    assert len(probe["max_abs"]) == 107
    assert [len(answers[k]["rows"]) for k in ("small", "q4", "q6")] == [1, 16, 16]
    for tag in ("q4", "q6"):
        for mode in evidence.ROUTES:
            assert stats[tag, mode]["count"] == 10
            assert len(stats[tag, mode]["top1"]) == 65
            assert (
                stats[tag, mode]["min_rate"]
                <= stats[tag, mode]["rate"]
                <= stats[tag, mode]["max_rate"]
            )
            assert stats[tag, mode]["total"] > stats[tag, mode]["first"]


def test_corrupt_hip_images():
    sample = evidence.read(evidence.ARCHIVE / "check.json")
    sample["images"].pop("prefill")
    with pytest.raises(ValueError, match="Missing images"):
        evidence.check_device(sample)


def test_rocm_trace_requires_matrix_dispatch():
    trace = evidence.read(evidence.ARCHIVE / "trace.json")
    trace["counts"].pop("wmma_42_128")
    with pytest.raises(ValueError, match="Missing kernel dispatches"):
        evidence.rocm_trace.validate(trace, evidence.read(evidence.ARCHIVE / "check.json"))


def test_rocm_margin_needs_the_timed_winner():
    d = evidence.ARCHIVE
    kuda = evidence.read(d / "q4-graph-a.json")["rows"][-1]["top1"]
    llama = evidence.read(d / "q4-llama-a.json")["rows"][-1]["top1"]
    rows = evidence.read(d / "q4-margin.json")
    rows[0]["kuda"][0][0] = 0
    with pytest.raises(ValueError, match="Invalid top-five"):
        evidence.rocm_margin.validate(rows, kuda, llama)


@pytest.mark.parametrize("key", ["pack_6", "rope_v_64", "gguf_unpack_62"])
def test_corrupt_hip_math(key):
    sample = evidence.read(evidence.ARCHIVE / "check.json")
    sample["max_abs"][key] = 0.001
    with pytest.raises(ValueError, match="Lossless"):
        evidence.check_device(sample)


@pytest.mark.parametrize(
    "filename,mode,path,value",
    [
        ("answers", "answers", ("rows", 0, "ids", 0), 123),
        ("graph-a", "graph", ("images", "fusion"), "a" * 64),
        ("graph-b", "graph", ("rows", 2, "top1", 0), 117),
        ("wmma-b", "wmma", ("rows", 6, "decode_ms"), 0),
        ("block4-a", "block4", ("rows", 0, "iteration"), 0),
        ("llama-a", "llama", ("before", "status"), "THROTTLED"),
        ("llama-a", "llama", ("offload",), 0),
        ("llama-b", "llama", ("flash_attention",), True),
    ],
)
def test_reject_changed_record(filename, mode, path, value):
    probe = evidence.read(evidence.ARCHIVE / "check.json")
    record = evidence.read(evidence.ARCHIVE / f"q4-{filename}.json")
    altered = copy.deepcopy(record)
    parent = altered
    for field in path[:-1]:
        parent = parent[field]
    parent[path[-1]] = value
    assert altered != record
    with pytest.raises(ValueError):
        evidence.check_run(altered, probe, "q4", mode)
