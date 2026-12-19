"""Check the sanitized gfx1102 records on a CPU, including negative controls."""

import pytest

from benchmarks import verify_rocm_serving as suite

ROOT = suite.ARCHIVE


def test_fa3_ada_reference_is_the_original_capture():
    record = suite.read(ROOT / "fa3-replay.json")
    result = suite.rocm_replay.verify(record)
    assert result["cases"] == 40
    assert 0 < result["fraction_of_tolerance"]["upstream"] <= 1
    record["results"]["float16-grad-64"]["upstream"]["dq"][1] = 1.001
    with pytest.raises(ValueError):
        suite.rocm_replay.verify(record)


@pytest.mark.parametrize("fault", ["short", "groups", "qkv", "source", "mode"])
def test_worker_profiling_gates(fault):
    record = suite.read(ROOT / "q4-worker-trace.json")
    check = suite.read(ROOT / "check.json")
    images = suite.verified_extras(ROOT, check)
    if fault == "short":
        record["kernels"].pop("fa3_short_b16_128")
    elif fault == "groups":
        record["kernels"]["qbf_wmma_62"]["workgroups"] = [32]
    elif fault == "qkv":
        record["kernels"].pop("qbf_qkv_1")
    elif fault == "source":
        record["packed_source"] = suite.SHORT_SOURCE
    else:
        images.pop("packed")
    with pytest.raises(ValueError):
        suite.verify_trace(record, check, True, **images)


def test_source_guard(monkeypatch):
    from kuda import _hip

    suite.check_kernel_sources()
    original = _hip.short_sources
    monkeypatch.setattr(_hip, "short_sources", lambda: {**original(), "added": "x"})
    with pytest.raises(ValueError, match="Changed HIP sources"):
        suite.check_kernel_sources()


def test_offline_report(tmp_path):
    from benchmarks import rocm_report

    path = tmp_path / "output.html"
    rocm_report.render(path, "zh")
    text = path.read_text(encoding="utf-8")
    assert '<html lang="zh">' in text and "RDNA 3" in text
    assert "@@RUNS@@" not in text and "https://" not in text
    assert "<script src" not in text
    with pytest.raises(FileExistsError):
        rocm_report.render(path)


@pytest.mark.parametrize("tag", ["q4", "q6"])
@pytest.mark.parametrize("backend", ["AUTO", "CUSTOM"])
@pytest.mark.parametrize("override", [False, True])
def test_gguf_reference_uses_independent_plugin(monkeypatch, tmp_path, tag, backend, override):
    import os
    from argparse import Namespace

    # options() writes the worker environment. Keep it local to this test.
    monkeypatch.setattr(os, "environ", dict(os.environ))
    args = Namespace(
        model=tmp_path / "weights.gguf",
        tokenizer=tmp_path,
        backend=backend,
        short_decode=False,
        packed_bf16=False,
        graph=True,
    )
    custom = backend == "CUSTOM"
    packed = not custom if override else custom
    args.projections = ("kuda" if packed else "engine") if override else None
    config = suite.engine.options(args, tag)
    assert ("hf_overrides" in config) is packed
    assert ("attention_config" in config) is custom
    assert os.environ["VLLM_PLUGINS"] == ("kuda,gguf" if custom or packed else "gguf")
    assert os.environ["KUDA_VLLM"] == str(int(custom or packed))
    assert os.environ["KUDA_VLLM_GGUF"] == str(int(packed))
    assert os.environ["KUDA_VLLM_FA3"] == str(int(custom))
    assert config["dtype"] == "half" and config["kv_cache_memory_bytes"] == 512 << 20


@pytest.mark.parametrize("fault", ["kernel", "mode", "timing", "copy", "output", "image"])
def test_q6_failures_and_repeats_are_separate(monkeypatch, fault):
    check, _, _ = suite.load_operators(ROOT)
    extra = suite.verified_extras(ROOT, check)
    read = suite.read

    def corrupt(path):
        row = read(path)
        if path.name == "q6-bf16-warmup-error.json":
            if fault == "kernel":
                row["kernel_identified"] = True
            if fault == "mode":
                row["short_decode"] = True
        elif fault == "timing" and path.name == "q6-bf16-diagnostic.json":
            row["timings"] = read(ROOT / "q6-vllm-bf16.json")["timings"]
        elif path.name == "q6-vllm-bf16-repeat.json":
            if fault == "copy":
                row = read(ROOT / "q6-vllm-bf16.json")
            if fault == "output":
                row["replies"][0][0]["ids"][0] += 1
            if fault == "image":
                row["packed_image"] = row["short_image"]
        return row

    monkeypatch.setattr(suite, "read", corrupt)
    with pytest.raises(ValueError):
        suite.q6_packed_runs(ROOT, check, extra)


@pytest.mark.parametrize(
    "key,value",
    [
        ("attention", "ROCM_ATTN"),
        ("architecture", "Qwen3ForCausalLM"),
        ("projections", [[42]]),
        ("calls", ["prefill"]),
        ("model_load_gib", 16.1),
        ("model_load_s", -1.0),
        ("run_sha256", "0" * 64),
    ],
)
def test_reject_mixed_route_record(key, value):
    record = suite.read(ROOT / "q4-vllm-route.json")
    record[key] = value
    with pytest.raises(ValueError):
        suite.rocm_vllm_log.verify(record, (ROOT / "q4-vllm.json").read_bytes())


def test_log_summary_excludes_paths_and_can_reject_a_different_timing():
    raw = (ROOT / "q4-vllm-auto.json").read_bytes()
    data = suite.read(ROOT / "q4-vllm-auto.json")
    lines = """
    hidden/path/weights 0.35.0 FULL_DECODE_ONLY
    Resolved architecture: Qwen3ForCausalLM
    Overriding with ROCM_ATTN out of potential backends
    Model loading took 7.5 GiB memory and 86.063728 seconds
    End-to-end 128 + 64, median ms 4932.983533
    """
    import hashlib

    facts = suite.rocm_vllm_log.inspect(lines, data)
    assert "hidden" not in str(facts)
    facts["run_sha256"] = hashlib.sha256(raw).hexdigest()
    assert suite.rocm_vllm_log.verify(facts, raw) == 7.5
    with pytest.raises(ValueError):
        suite.rocm_vllm_log.inspect(lines.replace("4932.983533", "1122.0"), data)
    with pytest.raises(ValueError):
        suite.rocm_vllm_log.inspect(lines + lines, data)


@pytest.mark.parametrize(
    "fault", ["graph", "weights", "dtype", "kv", "images", "projections", "control"]
)
def test_gguf_pair_guards(fault):
    check = suite.read(ROOT / "check.json")
    full = suite.read(ROOT / "q4-vllm.json")
    base = suite.read(ROOT / "q4-vllm-auto.json")
    if fault == "graph":
        base["graph"] = False
    elif fault == "weights":
        base["weights"] = suite.read(ROOT / "q6-vllm.json")["weights"]
    elif fault == "dtype":
        base["dtype"] = "bfloat16"
    elif fault == "kv":
        base["kv_mib"] = 256
    elif fault == "images":
        base["fa3_image"] = full["fa3_image"]
    elif fault == "projections":
        base["projection_override"] = "kuda"
    else:
        full["projection_override"] = "engine"
    with pytest.raises(ValueError):
        suite.verify_pair(full, base, check, "q4")


@pytest.mark.parametrize("fault", ["prefix", "length", "order", "image", "token", "metadata"])
def test_long_prefix_guards(fault):
    raw = suite.read(ROOT / "q4-8k-context.json")
    check = suite.read(ROOT / "check.json")
    if fault == "prefix":
        raw["results"][2]["hits"] += 16
    elif fault == "length":
        raw["length"] -= 1
    elif fault == "order":
        raw["results"].reverse()
    elif fault == "image":
        raw["fa3_image"] = check["images"]["bf16"]
    elif fault == "token":
        for row in raw["results"]:
            row["output"][0] += 1
    else:
        raw["prompts"].reverse()
    with pytest.raises(ValueError):
        suite.rocm_context.verify(raw, check)


@pytest.mark.parametrize("fault", ["constraint", "sample", "cached", "image", "prompt", "limit"])
def test_json_request_guards(fault):
    data = suite.read(ROOT / "q4-structured.json")
    check = suite.read(ROOT / "check.json")
    imgs = suite.verified_extras(ROOT, check)
    first = data["constrained"][0]
    if fault == "constraint":
        data["schemas"]["zh-sort"]["enum"] = [[18, 11, 9, 6, 2]]
    elif fault == "sample":
        data["free"].pop()
    elif fault == "cached":
        first["cached"] = 16
    elif fault == "image":
        data["packed_image"] = data["short_image"]
    elif fault == "prompt":
        first["prompt"].pop()
    else:
        first["ids"] = [4] * 512
    with pytest.raises(ValueError):
        suite.rocm_schema.verify(data, check, **imgs)


def test_q4_bf16_uses_the_matched_control():
    full = suite.read(ROOT / "q4-vllm-bf16-short.json")
    stock = suite.read(ROOT / "q4-vllm-auto-bf16.json")
    check = suite.read(ROOT / "check.json")
    extra = suite.verified_extras(ROOT, check)
    _, match = suite.verify_pair(full, stock, check, "q4", **extra)
    assert match["matching_chats"] == 30 and match["code_common_prefix"] == 64
    assert match["ratio"] == pytest.approx(3.914, abs=0.001)
    with pytest.raises(ValueError):
        suite.verify_pair(full, stock, check, "q4")
    stock["warmup_worker"] = "kuda._rocm_worker.WarmupWorker"
    with pytest.raises(ValueError):
        suite.verify_pair(full, stock, check, "q4", **extra)


def test_extract_only_warmup_failure():
    log = """
        0.35.0) with config FULL_DECODE_ONLY Qwen3-8B-Q6_K.gguf bfloat16
        Resolved architecture: Qwen3ForCausalLM
        Overriding with ROCM_ATTN out of potential backends
        HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION code: 0x29 host: private kernel: <not identified>
        worker in _warmup_kernels
        an illegal memory access was encountered
    """
    assert suite.rocm_vllm_log.failed_warmup(log) == suite.read(
        ROOT / "q6-auto-bf16-warmup-error.json"
    )
    for changed in ("End-to-end", "WarmupWorker", "KUDA GGUF projection executed"):
        with pytest.raises(ValueError):
            suite.rocm_vllm_log.failed_warmup(log + changed)
    with pytest.raises(ValueError):
        suite.rocm_vllm_log.failed_warmup(log.replace("<not identified>", "gemm"))


def test_scoring_uses_decode_table_and_original_tasks(monkeypatch):
    scores = suite.rocm_answers.verify(ROOT)
    assert scores["q4-vllm-auto-bf16"] == [11, 11]
    assert scores["q4-vllm-bf16-short"] == scores["q4-vllm"] == [10, 10]
    assert scores["q6-vllm"] == scores["q6-vllm-bf16"] == [12, 12]
    read = suite.rocm_answers.read

    def changed(path):
        data = read(path)
        if path.name == "reply-text.json":
            data["extra"][0]["ids"].append(42)
        return data

    monkeypatch.setattr(suite.rocm_answers, "read", changed)
    with pytest.raises(ValueError):
        suite.rocm_answers.verify(ROOT)


def test_synchronized_warmup_record():
    key = "q6-short-sync"
    raw = (ROOT / f"{key}.json").read_bytes()
    row = suite.read(ROOT / f"{key}.json")
    log = suite.read(ROOT / f"{key}-route.json")
    check = suite.read(ROOT / "check.json")
    extra = suite.verified_extras(ROOT, check)
    control = suite.read(ROOT / "q6-vllm-bf16.json")
    assert row["replies"] == control["replies"]
    assert row["timings"][0]["ids"] == control["timings"][0]["ids"]
    assert suite.rocm_vllm_log.verify(log, raw) == 9.93
    with pytest.raises(ValueError):
        suite.verify_engine(row, check, None, "q6", "CUSTOM", True, **extra)
    for count in (0, 1, 3, 5):
        with pytest.raises(ValueError):
            suite.rocm_vllm_log.verify({**log, "warmup_steps": count}, raw)
    row["warmup_worker"] = "vllm.v1.worker.gpu_worker.Worker"
    with pytest.raises(ValueError):
        suite.verify_engine(row, check, None, "q6", "CUSTOM", True, **extra, sync_warmup=True)


def test_guarded_http_requires_worker_evidence():
    raw = suite.read(ROOT / "http-q6-guarded.json")
    with pytest.raises(ValueError):
        suite.verify_http(raw, "q6", packed=True, short=True)
    raw["traces"].remove("HIP warmup complete, synchronized steps=4")
    with pytest.raises(ValueError):
        suite.verify_http(raw, "q6", packed=True, short=True, sync_warmup=True)


@pytest.mark.parametrize(
    "fault",
    [
        "order",
        "digest",
        "weight",
        "usage",
        "total",
        "missing",
        "stream",
        "city",
        "preheat",
        "dtype",
        "projection",
        "cache",
        "steps",
        "status",
        "served",
    ],
)
def test_long_http_guards(fault):
    record = suite.read(ROOT / "http-q4-8k.json")
    error = suite.read(ROOT / "q4-8k-start-error.json")
    item = record["archive"]
    if fault == "order":
        item["order"][1] = 0
    elif fault == "digest":
        item["bodies"].reverse()
    elif fault == "weight":
        item["weights"] = suite.suite.MODELS["q6"]
    elif fault == "usage":
        for usage in item["usage"]:
            usage["prompt_tokens"] -= 1
            usage["total_tokens"] -= 1
    elif fault == "total":
        item["usage"][1]["total_tokens"] += 1
    elif fault == "missing":
        item["usage"].pop()
    elif fault == "stream":
        record["stream"][1] = False
    elif fault == "city":
        record["answers"][2] = "Rome"
    elif fault == "preheat":
        record["traces"].remove("HIP warmup complete, synchronized steps=4")
    elif fault == "dtype":
        record["dtype"] = "bfloat16"
    elif fault == "projection":
        record["projections"] = [[62]]
    elif fault == "cache":
        record["prefix_cache"] = False
    elif fault == "steps":
        error["sync_warmup"] = True
    elif fault == "status":
        error["queue_status"] = "HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION"
    else:
        error["served_requests"] = 1
    with pytest.raises(ValueError):
        suite.verify_long_http(record, error)


@pytest.mark.parametrize("records", [0, 1, 2])
def test_stream_usage_per_request(monkeypatch, records):
    import io
    import json

    from integration import check_server

    usage = {"prompt_tokens": 7894, "completion_tokens": 3, "total_tokens": 7897}
    part = {"choices": [{"delta": {"content": "Oslo"}}]}
    meter = {"choices": [], "usage": usage}
    events = [part] + [meter] * records

    def respond(port, path, payload):
        assert path == "chat/completions"
        assert payload["messages"] == [{"role": "user", "content": "archive"}]
        assert payload["stream"] and payload["stream_options"] == {"include_usage": True}
        assert payload["max_tokens"] == 192
        response = "".join("data: " + json.dumps(event) + "\n\n" for event in events)
        return io.BytesIO((response + "data: [DONE]\n\n").encode())

    monkeypatch.setattr(check_server, "request", respond)
    prior = [usage]
    if records != 1:
        with pytest.raises(ValueError, match="one usage record"):
            check_server.chat(0, True, prompt="archive", usage=prior)
    else:
        assert check_server.chat(0, True, prompt="archive", usage=prior) == "Oslo"
        assert prior == [usage, usage]


def test_real_vllm_runs():
    summary = suite.collect(ROOT)
    assert summary["eager-comparison"]["matching_chats"] == 10
    assert summary["graph-comparison"] == {"matching_chats": 9, "code_common_prefix": 62}
    for name in ("q4-attention", "q4-projection"):
        row = summary[name]
        assert row["matching_chats"] == 32 and row["code_common_prefix"] == 64
        assert row["exact"] == row["warm_exact"] == 16
    assert summary["q4-8k-context"] == {
        "tokens": 8161,
        "hits": [0, 0, 2736, 8160, 8160],
        "answers": ["Rome", "Oslo", "Rome", "Rome", "Oslo"],
    }
    stream = summary["q4-8k-streaming"]
    assert stream["body"] == 7882 and stream["prompt"] == 7894
    assert [x.strip().rstrip(".") for x in stream["answers"]] == ["Oslo", "Rome", "Oslo"]
    structured = summary["q4-structured"]
    assert len(structured["free"]) == 4
    assert set(structured["constrained"]) == set(structured["free"]) | {"zh-sort"}
    paired = summary["q6-guarded-comparison"]
    assert paired["matching_chats"] == 29 and paired["code_common_prefix"] == 51
    assert paired["ratio"] == pytest.approx(
        summary["q6-stock-sync"]["ms"] / summary["q6-short-sync"]["ms"]
    )
    split = summary["q6-split-sync"]
    assert split["exact"] == 16 and split["warm_exact"] == 14
    assert summary["q6-guarded-split-comparison"] == {
        "matching_chats": 30,
        "code_common_prefix": 51,
    }
    for guard in ("short", "split", "stock"):
        assert summary["task-scores"][f"q6-{guard}-sync"] == [12, 12]
    assert summary["http-total"] == 28 and summary["http-q6-guarded"] == 4
    assert summary["bf16-tiles"] == [765, 0]
    assert summary["worker-dispatches"] == 11640
    assert summary["short-dispatches"] == 6360
    assert summary["q4-dispatches"] == 30829
    assert (
        summary["short-comparison"]
        == summary["short-first-comparison"]
        == {"matching_chats": 10, "code_common_prefix": 64}
    )
    assert summary["diag-default"]["code"]["margin"] == 0
    assert summary["diag-kuda"]["prime-1"]["margin"] == 0
    for name in ("q4", "q6"):
        paired = summary[name + "-stock-comparison"]
        assert paired["matching_chats"] == 32 and paired["code_common_prefix"] == 64
        stock = summary[name + "-vllm-auto"]
        result = summary[name + "-vllm"]
        assert stock["exact"] == stock["warm_exact"] == stock["repeat"] == 16
        assert paired["ratio"] == pytest.approx(stock["ms"] / result["ms"])
        assert paired["latency_reduction"] == pytest.approx(1 - result["ms"] / stock["ms"])
        assert result["exact"] == result["warm_exact"] == result["repeat"] == 16
        assert result["cached"] == 656
    assert summary["q4-vllm-bf16"]["exact"] == summary["q4-vllm-bf16"]["warm_exact"] == 16
    for key in ("q6-bf16-diagnostic", "q6-vllm-bf16", "q6-vllm-bf16-repeat"):
        q6 = summary[key]
        assert q6["exact"] == q6["warm_exact"] == 15
        assert q6["repeat"] == 14 and q6["cached"] == 656
    assert "ms" not in summary["q6-bf16-diagnostic"]
    for mode in ("bf16", "bf16-short", "q4", "q4-bf16", "q6", "q6-bf16"):
        assert summary["http-" + mode] == 4


@pytest.mark.parametrize("fault", ["weight", "arch", "cache", "timing", "ids", "mixed", "warm"])
def test_reject_wrong_worker(fault):
    data = suite.read(ROOT / "q4-vllm.json")
    if fault == "weight":
        data["weights"] = "0" * 64
    elif fault == "arch":
        data["hardware"]["arch"] = "gfx1100"
    elif fault == "cache":
        data["replies"][0][0]["cached"] = 16
    elif fault == "timing":
        data["timings"][1]["ns"] = 0
    elif fault == "ids":
        data["timings"][2]["ids"][0] += 1
    elif fault == "mixed":
        data["packed_source"] = suite.PACKED_SOURCE
    else:
        data["replies"][1][0]["ids"][0] += 1
    with pytest.raises(ValueError):
        suite.verify_vllm_gguf(data, suite.read(ROOT / "check.json"), "q4")


@pytest.mark.parametrize("fault", ["winner", "prefix", "probs", "repeated", "nan"])
def test_reject_wrong_margin(fault):
    data = suite.read(ROOT / "diag-kuda.json")
    row = data["diagnostics"]["code"]
    if fault == "winner":
        row["winner"] = -1
    elif fault == "prefix":
        row["prefix"][0] += 1
    elif fault == "probs":
        row["top"][0][1] = 0.0
    elif fault == "repeated":
        row["top"][1][0] = row["top"][0][0]
    else:
        row["top"][-1][1] = float("nan")
    check, ref, _ = suite.load_operators(ROOT)
    with pytest.raises(ValueError):
        suite.verify_diagnostic(data, check, ref, suite.read(ROOT / "bf16-graph.json"))


@pytest.mark.parametrize("key", ["answers", "stream", "projections", "traces"])
def test_reject_wrong_http(key):
    data = suite.read(ROOT / "http-q4.json")
    data[key].pop()
    with pytest.raises(ValueError):
        suite.verify_http(data, "q4")


@pytest.mark.parametrize("mode", ["short", "packed"])
def test_reject_partial_probe(mode):
    data = suite.read(ROOT / f"{mode}-check.json")
    data["relative_l2"].pop(next(iter(data["relative_l2"])))
    with pytest.raises(ValueError):
        suite.verify_extra(data, suite.read(ROOT / "check.json"), mode)


def test_real_serving_inputs():
    check, ref, stats = suite.load_operators(ROOT)
    assert stats["dispatches"] == 41
    assert len(ref) == 5
    assert check["bf16"]["wmma_and_fallback"] == [765, 0]
    for key in ("attention", "attention-experimental"):
        assert stats[key]["total"] == 24


@pytest.mark.parametrize("fault", ["image", "missing", "wave", "calls"])
def test_trace_guards(fault):
    record = suite.read(ROOT / "trace.json")
    check = suite.read(ROOT / "check.json")
    kernels = record["kernels"]
    if fault == "image":
        record["fa3_image"] = "0" * 64
    elif fault == "missing":
        del kernels["fa3_rdna_b16_128"]
    elif fault == "wave":
        kernels["bf_linear_fp32"]["workgroups"] = [64]
    else:
        kernels["fa3_page_lengths"]["launches"] += 1
    with pytest.raises(ValueError):
        suite.verify_trace(record, check, False)


@pytest.mark.parametrize("fault", ["timing", "error", "backend", "isa", "duplicate", "truncated"])
def test_reject_bad_comparison(fault):
    record = suite.read(ROOT / "attention.json")
    if fault == "timing":
        record["cases"][0]["ns"]["sdpa"][3] = -1
    elif fault == "error":
        record["cases"][0]["relative_l2"]["wmma"] = float("nan")
    elif fault == "backend":
        record["experimental_aotriton"] = "1"
    elif fault == "isa":
        record["isa"]["fa3"]["bf16"] = 0
    elif fault == "duplicate":
        record["cases"][1] = record["cases"][0]
    else:
        record["cases"].pop()
    with pytest.raises(ValueError):
        suite.verify_attention(record, suite.read(ROOT / "check.json"), False)


@pytest.mark.parametrize("tag", ["q4", "q6"])
@pytest.mark.parametrize("cache", ["fp16", "fp8"])
def test_gguf_replay(tag, cache):
    record = suite.read(ROOT / f"{tag}-{cache}.json")
    check = suite.read(ROOT / "check.json")
    result = suite.verify_gguf(record, check, tag, cache)
    if cache == "fp16":
        assert result["fixed_top1"] == 65 and result["exact"] == 16
    elif tag == "q4":
        assert result["exact"] == 13
    row = record["answers"][0]
    row["exact"] = not row["exact"]
    with pytest.raises(ValueError, match="answer flags"):
        suite.verify_gguf(record, check, tag, cache)
