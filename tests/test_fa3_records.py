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
    assert len(set(checks.expected_records())) == 74
    checks.verify(checks.DATA)


@pytest.mark.parametrize("compiler", checks.COMPILERS)
@pytest.mark.parametrize("sm", sorted(checks.DEVICES))
def test_independent_replay(compiler, sm):
    path = checks.DATA / f"replay-{compiler}-{sm}.json"
    summary = checks.independent_run(path)
    assert summary["scope"] == "independent_run"
    assert summary["run_sha256"] == checks.replay.sha(path.read_bytes())
    assert summary["matches_published_images"] is True
    assert (summary["compiler"], summary["sm"], summary["cases"]) == (compiler, sm, 40)
    assert set(summary["comparisons"]) == {"fp64", "upstream"}
    for group in summary["comparisons"].values():
        assert 0 < group["max_tolerance_fraction"] <= 1
        assert group["max_abs_output"] > 0


def independent_fixture():
    # Model a CPU-reference-only result. Never add synthetic data to the archive.
    record = checks.read(checks.DATA / "replay-nvcc-70.json")
    del record["reference_sha256"]
    record["action"] = "check"
    for item in record["results"].values():
        del item["upstream"]
    return record


@pytest.mark.parametrize("sm", [70, 75, 80, 86, 87, 89])
def test_independent_fp64_only(tmp_path, sm):
    data = independent_fixture()
    data.update(sm=sm, device="private-name", torch="2.12.3+private_suffix")
    data["images"]["attention"] = "a" * 64
    path = tmp_path / "private_path.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    summary = checks.independent_run(path)
    assert summary["sm"] == sm and summary["torch"] == "2.12.3"
    assert summary["matches_published_images"] is False
    assert set(summary["comparisons"]) == {"fp64"}
    assert "private" not in json.dumps(summary)
    with pytest.raises(ValueError, match="Wrong comparison type"):
        checks.check_accuracy(data, checks.read(checks.DATA / "reference.json"))


@pytest.mark.parametrize(
    ("field", "bad"),
    [
        ("action", "capture"),
        ("sm", 72),
        ("sm", 70.0),
        ("bytes", 1),
        ("torch", "user"),
        ("cuda", "local"),
        ("suite_sha256", "0" * 64),
        ("inputs_sha256", "a" * 64),
        ("device", " "),
        ("extra", "not allowed"),
    ],
)
def test_invalid_independent_run(tmp_path, field, bad):
    data = independent_fixture()
    data[field] = bad
    path = tmp_path / "check.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError):
        checks.independent_run(path)


def test_independent_input_guards(tmp_path):
    path = tmp_path / "check.json"
    path.write_text('{"sm": 70, "sm": 89}', encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate"):
        checks.independent_run(path)
    path.write_bytes(b" " * (256 * 1024 + 1))
    with pytest.raises(ValueError, match="size"):
        checks.independent_run(path)
    data = independent_fixture()
    data["results"]["bfloat16-grad-128"]["fp64"]["dk"][1] = 1.01
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="Tolerance"):
        checks.independent_run(path)
    data = independent_fixture()
    data["images"]["compiler"] = "other"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="compiler"):
        checks.independent_run(path)
    data["images"]["compiler"] = "nvcc-volta"
    path.write_text(json.dumps(data), encoding="utf-8")
    assert checks.independent_run(path)["matches_published_images"] is True


@pytest.mark.parametrize(
    ("stem", "path", "bad", "message"),
    [
        ("reference", ("signatures", 0), "other", "Python entry points"),
        ("crossover-q4", ("runner_sha256",), "0" * 64, "Crossover source"),
        ("crossover-q6", ("cache", "modules", "gguf"), "0" * 64, "Crossover modules"),
        ("crossover-q6", ("cache", "bridge"), "0" * 64, "Crossover bridge"),
        ("crossover-q4", ("input_sha256",), "0" * 64, "Crossover configuration"),
        ("crossover-q4", ("splits",), 16, "Crossover configuration"),
        ("crossover-q4", ("results", 0, "engine"), "llama", "Crossover order"),
        ("crossover-q6", ("results", 0, "cache_bytes"), 1, "Crossover cache"),
        ("crossover-q6", ("results", 1, "trial_c", 7), 90, "temperatures"),
        ("crossover-q6", ("results", 2, "top1", 43), -1, "continuation"),
        ("crossover-q6", ("results", 3, "first"), -1, "first token"),
        ("crossover-q6", ("results", 4, "ms", 5), float("nan"), "Crossover latency"),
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
        ("splits-nvcc-89", ("adapter_sha256",), "a" * 64, "Partition workload"),
        ("splits-nvcc-70", ("results", 1, "length"), 4096, "Partition inputs"),
        ("splits-kvcc-75", ("results", 2, "inputs_sha256"), "b" * 64, "Partition inputs"),
        ("splits-kvcc-89", ("results", 2, "measurements", 0, "splits"), 32, "Partition sweep"),
        ("splits-kvcc-70", ("results", 0, "measurements", 1, "us", 0), 0, "Partition timing"),
        ("splits-nvcc-75", ("results", 4, "measurements", 0, "scaled"), 1, "Partition accuracy"),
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
        ("cache-q4-8192", ("libraries",), {}, "cache control"),
        ("paired-kvcc-q4-fp16", ("partitions", 1), 16, "Paired split selection"),
        ("paired-nvcc-q6-fp8", ("identical_prompt",), False, "Paired cache inputs"),
        ("paired-kvcc-q6-fp16", ("prefill_c", 0, 1), 85, "Paired prefill"),
        ("paired-nvcc-q4-fp8", ("results", 1, "prompt"), 6000, "Paired lengths"),
        ("paired-kvcc-q4-fp8", ("results", 0, "first", 2), 2, "Paired crossover"),
        ("paired-nvcc-q6-fp16", ("results", 1, "ms", 0, 0), 0, "Paired latency"),
        ("paired-kvcc-q6-fp8", ("results", 0, "top1_equal"), 65, "Paired token comparison"),
        ("paired-nvcc-q4-fp16", ("results", 1, "mean_kl_nats"), -1, "Paired logits"),
        ("cache-q6-40960", ("runner_sha256",), "0" * 64, "cache executable"),
        ("cache-q4-8192", ("source_sha256",), "f" * 64, "cache sources"),
        ("cache-q6-8192", ("question_ids", 2), -1, "cache settings"),
        ("cache-q4-40960", ("results", 0, "mode"), "fp8", "cache order"),
        ("cache-q4-8192", ("results", 1, "buffers_mib", "KV"), 576, "device buffers"),
        ("cache-q6-8192", ("results", 2, "replay", 1, "prompt"), 8128, "replay order"),
        (
            "cache-q4-8192",
            ("results", 2, "replay", 0, "input_sha256"),
            "0" * 64,
            "replay conditions",
        ),
        (
            "cache-q4-8192",
            ("results", 2, "replay", 1, "top1", 0),
            -1,
            "replay decisions",
        ),
        ("cache-q6-40960", ("results", 0, "retrieval"), [], "retrieval coverage"),
        ("cache-q4-8192", ("results", 0, "retrieval", 1, "city_id"), 0, "retrieval input"),
        (
            "cache-q6-40960",
            ("results", 0, "retrieval", 1, "tokens_in_cache"),
            40960,
            "retrieval answer",
        ),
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
    assert json.dumps("cache-q6-40960") in text
    assert json.dumps("crossover-q4") in text
    with pytest.raises(FileExistsError):
        fa3_report.render(checks.DATA, out)
