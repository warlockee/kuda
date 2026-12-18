"""The archived reference and replay reports are verifiable without CUDA."""

import hashlib
import json

import pytest

from benchmarks import flash_replay as fr
from benchmarks.verify_targets import DATA, read, verify_flash, verify_flash_run


@pytest.fixture
def ref():
    return read(DATA / "flash-replay/reference.json")


@pytest.fixture
def report():
    return read(DATA / "flash-replay/kvcc-89-official.json")


def test_recorded_matrix():
    verify_flash(DATA)


def test_native_backend(ref):
    verify_flash_run(ref, None, DATA)
    ref["backward"] = "Math"
    with pytest.raises(ValueError, match="backend"):
        verify_flash_run(ref, None, DATA)


@pytest.mark.parametrize("key", ["attention_sha256", "inputs_sha256", "reference_sha256"])
def test_changed_digest(ref, report, key):
    verify_flash_run(report, ref, DATA)
    report[key] = "0" * 64
    with pytest.raises(ValueError):
        verify_flash_run(report, ref, DATA)


def test_cross_architecture_symbols(ref, report):
    report["symbols"] = fr.symbols(70)
    with pytest.raises(ValueError, match="symbols"):
        verify_flash_run(report, ref, DATA)


@pytest.mark.parametrize("group", ["vs_fp64", "vs_flash"])
@pytest.mark.parametrize("value", [1.1, -0.1, float("nan"), float("inf")])
def test_pointwise_budget(ref, report, group, value):
    report[group]["bfloat16"]["dk"]["max_fraction"] = value
    with pytest.raises(ValueError, match="comparison"):
        verify_flash_run(report, ref, DATA)


def test_missing_gradient(ref, report):
    del report["vs_flash"]["float16"]["dv"]
    with pytest.raises(ValueError, match="gradient"):
        verify_flash_run(report, ref, DATA)


def test_corrupt_capture(ref, tmp_path, monkeypatch):
    monkeypatch.setattr(fr, "SIZE", 4)
    path = tmp_path / "reference.bin"
    path.write_bytes(b"abcd")
    ref["outputs_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    (tmp_path / "reference.json").write_text(json.dumps(ref))
    assert fr.read_capture(tmp_path) == (ref, b"abcd")
    path.write_bytes(b"abce")
    with pytest.raises(ValueError, match="digest"):
        fr.read_capture(tmp_path)
    path.write_bytes(b"abc")
    with pytest.raises(ValueError, match="length"):
        fr.read_capture(tmp_path)
