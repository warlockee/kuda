"""Exercise the CPU-only verifier, including negative cases."""

import json

import pytest

from benchmarks import verify_volta_gqa7 as verify


def test_archived_gqa7_results():
    table = verify.collect(verify.ARCHIVE, published=True)
    assert len(table) == 12
    assert all(v["samples"] == 10 for v in table.values())


def test_no_mixed_source_inventories():
    record = json.loads((verify.ARCHIVE / "gqa7-b.json").read_bytes())
    before = record["sources"]
    assert verify.source_inventory(before) == verify.CUDA_GQA7
    now = verify.suite.sources()
    key = "src/kuda/_fa3.py"
    assert now[key] != before[key]
    record["sources"] = {**before, key: now[key]}
    with pytest.raises(ValueError, match="setup or source"):
        verify.validate(record, "gqa7", True)


def test_performance_conventions():
    rows = [
        {"first_ns": 100_000_000, "decode_ns": t, "wall_ns": t + 100_000_000}
        for t in (400_000_000, 750_000_000, 1_250_000_000, 2_100_000_000)
    ]
    t = verify.summarize(rows, 4)
    assert t["first_ms"] == 100
    assert t["wall_ms"] == 1100
    assert t["decode_tps"] == 31 * 4
    assert t["inclusive_tps"] == pytest.approx(32 * 4 / 1.1)


@pytest.mark.parametrize(
    "path,value",
    [
        (("mode",), "prior"),
        (("reverse",), False),
        (("prompt_sha256", "52"), "0" * 64),
        (("config", "enable_prefix_caching"), False),
        (("config", "max_model_len"), 4096),
        (("gqa7_symbols",), []),
        (("projections",), []),
        (("sources", "src/kuda/_fa3.py"), "f" * 64),
        (("images", "fa3_gqa7"), "unexpected"),
        (("cases", 0, "prime", "cached", 0), 16),
        (("cases", 0, "rows", 2, "cached", 1), 8111),
        (("cases", 0, "rows", 2, "ids", 1, 2), -1),
        (("cases", 0, "rows", 0, "decode_ns"), 1),
        (("cases", 1, "rows", 1, "iteration"), 4),
        (("cases", 2, "rows", 1, "gpu_before", "hw_slowdown"), True),
        (("cases", 3, "rows", 3, "gpu_before", "temp_c"), 78),
    ],
)
def test_reject_broken_record(path, value):
    record = json.loads((verify.ARCHIVE / "gqa7-b.json").read_bytes())
    current = record
    for k in path[:-1]:
        current = current[k]
    current[path[-1]] = value
    with pytest.raises(ValueError):
        verify.validate(record, "gqa7", True)
