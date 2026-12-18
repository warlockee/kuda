"""The decoder CLIs share validation before loading tokenizers, models or graphs."""

import argparse
import sys

import pytest

from kuda import console, generate


@pytest.mark.parametrize("program", [console, generate])
def test_help(program, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "tokenizers", None)
    monkeypatch.setattr(sys, "argv", ["decoder", "--help"])
    with pytest.raises(SystemExit) as result:
        program.main()
    assert result.value.code == 0
    text = capsys.readouterr().out
    for flag in ("--fa3-kv-splits", "--fa3-kv", "--prefill-chunk-size"):
        assert flag in text


@pytest.mark.parametrize("program", [console, generate])
@pytest.mark.parametrize(
    "options,notice",
    [
        (["--fa3-kv-splits", "1"], "--fa3-kv-splits"),
        (["--fa3-kv", "fp8", "--fa3-kv-splits", "-1"], "--fa3-kv-splits"),
        (["--fa3-kv", "fp16", "--fa3-kv-splits", "257"], "--fa3-kv-splits"),
        (["--prefill-chunk-size", "0"], "--prefill-chunk-size"),
    ],
)
def test_bad_cache_options(program, options, notice, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "tokenizers", None)
    monkeypatch.setattr(sys, "argv", ["decoder", "absent", *options])
    with pytest.raises(SystemExit) as result:
        program.main()
    assert result.value.code == 2
    assert notice in capsys.readouterr().err.split("error:")[-1]


@pytest.mark.parametrize("count", [0, 1, 20, 32, 256])
def test_decoder_options(count, monkeypatch):
    options = ["decoder", "--fa3-kv", "fp16", "--prefill-chunk-size", "1024"]
    if count:
        options.extend(["--fa3-kv-splits", str(count)])
    monkeypatch.setattr(sys, "argv", options)
    args = generate.parse_decoder_args(argparse.ArgumentParser())
    assert (args.prefill_chunk_size, args.fa3_kv, args.fa3_kv_splits) == (1024, "fp16", count)
