"""Check the published FA3 benchmark archive without CUDA or model weights."""

import json
from collections import Counter

import pytest

from benchmarks import build_fa3_reference, fa3_report
from benchmarks import verify_fa3 as checks


def test_reference_link_recipe():
    units = list(build_fa3_reference.sources())
    assert len({path for path, _ in units}) == 93
    assert Counter(rule for _, rule in units) == {"sm90": 54, "sm80": 36, "both": 2, "host": 1}
    # Object order, specialization and SM selection matter for reproducing the link.
    assert checks.replay.sha(json.dumps(units, separators=(",", ":")).encode()) == (
        "a7c911d9807994d049972989e76db4c78214dab5fca56e14247625cb700edce3"
    )


def test_reject_unpinned_upstream_before_extracting(tmp_path):
    archive = tmp_path / "flash.tar.gz"
    archive.write_bytes(b"unrelated")
    with pytest.raises(ValueError, match="Unexpected flash archive"):
        build_fa3_reference.extract(archive, "flash", tmp_path / "out", "fa/")
    assert not (tmp_path / "out").exists()


def test_archive():
    assert len(set(checks.expected_records())) == 54
    checks.verify(checks.DATA)


@pytest.mark.parametrize(
    ("stem", "path", "bad", "message"),
    [
        ("reference", ("signatures", 0), "other", "Python entry points"),
        ("replay-nvcc-70", ("sm",), 75, "Unexpected GPU"),
        ("replay-kvcc-75", ("images", "fa3"), "0" * 64, "Kernel mismatch"),
        ("replay-nvcc-89", ("inputs_sha256",), "0" * 64, "Different replay inputs"),
        (
            "replay-kvcc-70",
            ("results", "float16-causal-64", "upstream", "out", 1),
            1.01,
            "Tolerance",
        ),
        (
            "replay-nvcc-70",
            ("results", "float16-causal-64", "fp64", "out", 0),
            float("nan"),
            "Tolerance",
        ),
        ("probe-nvcc-75", ("results", "float16", "auto"), "upstream", "probe routing"),
        ("probe-kvcc-89", ("results", "qv", "guard"), None, "upstream response"),
        ("bench-kvcc-75", ("results", 0, "input_bytes"), 1, "Storage"),
        ("bench-nvcc-89", ("results", 0, "max_abs_vs_kuda", "upstream"), 10, "Numerical check"),
        ("bench-kvcc-70", ("results", 0, "eager_us", "kuda", 0), -1, "Bad timer"),
        ("inside-nvcc-89", ("results", 0, "inside_us", "kuda"), [], "Graph chain timing"),
        ("model-kvcc-q4", ("results", 1, "top1_equal"), 66, "Token comparison"),
        ("model-nvcc-whisper", ("results", 0, "encoder_calls", 0), 0, "Whisper graph"),
        ("llama-q4", ("weights_sha256",), "0" * 64, "Model or token mismatch"),
        ("sampler-q6", ("generation", "prompt_ids", 0), 999, "Prompt token hash"),
        ("sampler-q4", ("runner_sha256",), "0" * 64, "Sampler changed"),
        ("kv-q4-8128", ("results", 2, "cache_bytes"), 1, "KV allocation"),
        ("quality-q4", ("results", 0, "modes", "fp8", "kl_nats", 0), 1.0, "Quality scores"),
        ("quality-q6", ("results", 7, "modes", "legacy", "correct"), None, "Quality answer"),
        ("quality-q6", ("results", 2, "modes", "fp16", "top1", 0), -1, "Quality decisions"),
        ("answers-q4", ("runner_sha256",), "a" * 64, "Answer control"),
        ("answers-q4", ("fixture_sha256",), "b" * 64, "Answer fixture"),
        ("answers-q4", ("results", 5, "input", 0), 101, "Answer prompt"),
        ("answers-q6", ("results", 6, "llama", "ids"), [151643, 151645], "Answer generation"),
        ("answers-q6", ("results", 1, "previous", "correct"), None, "Answer scoring"),
        ("answers-q4", ("results", 0, "llama", "text"), "Rome", "Answer scoring"),
        ("kv-q6-2048", ("results", 2, "mean_kl_nats"), -0.5, "Logit quality"),
        ("context-q6-40960-fp8", ("results", 1, "city_index"), 0, "Changed city"),
        ("context-q4-8192-fp16", ("results", 0, "tokens_in_cache"), 128, "answer positions"),
        ("context-q4-40960-fp8", ("fp16_floor_bytes",), 0, "memory accounting"),
        ("context-q6-8192-fp8", ("results", 0, "prefill_peak_bytes"), 2**34, "Context peak"),
        ("vllm", ("ada_runs", "stock1", "attention"), ["CUSTOM"], "Baseline"),
        ("vllm", ("ada_runs", "engine1", "quantization"), "kuda_awq", "Wrong native loader"),
        ("vllm", ("ada_runs", "fa3b", "runs", "single", "rows", 2, "gpu"), None, "telemetry"),
        ("vllm", ("runs", "fa3a", "paths", 0), "decode", "backend inactive"),
        ("vllm", ("runs", "prior1", "config", "enable_prefix_caching"), True, "engine settings"),
        ("vllm", ("ada_http", "answers", 1), "London", "HTTP answers"),
        ("vllm", ("ada_stock_versions", 0, 0), "3", "FlashAttention version"),
        ("vllm", ("default", "sm"), 75, "AWQ rejection"),
        ("vllm", ("long", "prior", "changed"), 2744, "8K inputs"),
        ("vllm", ("ada_long", "fa3", "results", 2, "hits"), 8144, "invalidation"),
        (
            "vllm",
            ("ada_runs", "prior2", "runs", "single", "rows", 2, "outputs", 0, 0),
            999,
            "decisions",
        ),
    ],
)
def test_rejects_inconsistent_evidence(monkeypatch, stem, path, bad, message):
    original = checks.read

    def damaged(file):
        data = original(file)
        if file == checks.DATA / (stem + ".json"):
            node = data
            for key in path[:-1]:
                node = node[key]
            node[path[-1]] = bad
        return data

    # Preserve the file checksums to exercise the semantic checks individually.
    monkeypatch.setattr(checks, "read", damaged)
    with pytest.raises(ValueError, match=message):
        checks.verify(checks.DATA)


def test_reference_size(tmp_path):
    raw = tmp_path / "reference.bin"
    raw.write_bytes(b"truncated")
    with pytest.raises(ValueError, match="Reference bytes"):
        checks.verify(checks.DATA, raw)


def test_archive_manifest_and_inventory(tmp_path):
    for path in checks.DATA.glob("*.json"):
        (tmp_path / path.name).write_bytes(path.read_bytes())
    with pytest.raises(ValueError, match="checksums"):
        checks.verify(tmp_path)
    (tmp_path / "SHA256SUMS").write_bytes((checks.DATA / "SHA256SUMS").read_bytes())
    with (tmp_path / "reference.json").open("a", encoding="utf-8") as file:
        file.write(" ")
    with pytest.raises(ValueError, match="checksums"):
        checks.verify(tmp_path)
    (tmp_path / "unexpected.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="inventory"):
        checks.verify(tmp_path)


def test_report_embeds_checked_records_once(tmp_path):
    out = tmp_path / "report.html"
    fa3_report.render(checks.DATA, out)
    text = out.read_text(encoding="utf-8")
    assert "%%MEASUREMENTS%%" not in text
    assert checks.read(checks.DATA / "reference.json")["outputs_sha256"] in text
    assert json.dumps("context-q6-40960-fp8") in text
    with pytest.raises(FileExistsError):
        fa3_report.render(checks.DATA, out)
