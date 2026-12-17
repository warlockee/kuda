"""Failure-injection tests on private temporary directories, without model inference."""

import json
import os

import pytest

from benchmarks._records import write_record
from benchmarks.verify_serving import audit


def test_one_publish(tmp_path):
    path = tmp_path / "probe.json"
    write_record(path, {"v": [1, 2, 3]})
    with pytest.raises(FileExistsError):
        write_record(path, {"v": 4})
    assert json.loads(path.read_text()) == {"v": [1, 2, 3]}
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("where", ["serialize", "flush", "link"])
def test_interruption(tmp_path, monkeypatch, where):
    path = tmp_path / "partial.json"

    def interrupt(*_args, **_kwargs):
        assert not path.exists()
        raise OSError("injected failure")

    if where == "serialize":
        with pytest.raises(ValueError):
            write_record(path, {"v": float("nan")})
    else:
        monkeypatch.setattr(os, "fsync" if where == "flush" else "link", interrupt)
        with pytest.raises(OSError, match="injected failure"):
            write_record(path, {"v": 1})
    assert not list(tmp_path.iterdir())


def test_incomplete_audit(tmp_path):
    (tmp_path / "official-awq-full-b.json").write_bytes(b"")
    write_record(
        tmp_path / "official-awq-default-a.json", {"unsupported": "awq", "minimum_sm": 75, "sm": 70}
    )
    result = audit(tmp_path)
    assert list(result["invalid"]) == ["official-awq-full-b"]
    assert result["unsupported"] == ["official-awq-default-a"]
    assert not result["valid"]
    assert len(result["missing"]) == 34
    assert not (tmp_path / "summary.json").exists()
