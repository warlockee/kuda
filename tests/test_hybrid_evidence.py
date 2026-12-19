"""Checks for the offline intake, local pilot, audit code and Docker context. No GPU."""

import hashlib
import io
import json
import subprocess
import sys
import tarfile
from copy import deepcopy

import pytest

from benchmarks import _tickets, awq_demo, pilot, replay_awq, run_hybrid
from benchmarks import verify_hybrid as verify
from benchmarks.pilot_html import render
from deploy import container
from kuda import probe


def test_recorded_container_checks():
    record = verify.read(verify.CURRENT / "containers.json")
    assert record["schema"] == 1
    assert len(bytes.fromhex(record["context_sha256"])) == 32
    assert len(bytes.fromhex(record["local_image"].removeprefix("sha256:"))) == 32
    assert set(record["test_modules"]) == set(container.TESTS)
    assert record["parallel"] == ["check", "tests"]
    assert [c["sm"] for c in record["cards"]] == [70, 75]
    for c in [*record["cards"], record["route"], record["route_tiled"], record["ask"]]:
        assert c["name"] == verify.DEVICES[c["sm"]]
        assert c["torch"] == verify.TORCH[c["sm"]]
        assert c["uuid_matches"] is True and c["visible_cuda_devices"] == 1
        assert set(c).isdisjoint({"uuid", "path", "hostname"})
        model = verify.MODELS["9B" if "smoke" in c or c.get("prefix") == 133 else "0.8B"]
        assert c["model"] == model[0] and c["sha256"] == model[2]
    for c in record["cards"]:
        assert c["passed"] == 474 and c["skipped"] == 0
        assert c["numerics"] == "passed" and c["smoke"] == ["Paris", "42", "Paris"]
    assert record["ask"]["answer"] == "Paris"
    assert [r["label"] for r in record["route"]["results"]] == ["TECH", "SALES", "BILLING"]
    assert record["route_tiled"]["lines"] == record["route"]["lines"]
    assert record["route_tiled"]["buckets"] == [32, 48, 64]
    assert [r["label"] for r in record["route_tiled"]["results"]] == ["TECH", "SALES", "BILLING"]


@pytest.mark.parametrize("fa3", [False, True])
def test_offline_awq_player_embeds_only_the_recorded_timeline(fa3):
    tape = replay_awq.read("timeline.json", fa3=fa3)
    html = replay_awq.page(tape)
    assert html.count("<script>") == html.count("</script>") == 1
    assert "<script src" not in html and "/* REPLAY */" not in html
    assert "/* DATA */ null" not in html and "worker-src blob:" in html
    raw = html.split("const data=", 1)[1]
    embedded, _ = json.JSONDecoder().raw_decode(raw)
    assert embedded == {key: tape[key] for key in ("events", "telemetry")}
    assert 'id="cut"' in html and 'id="real"' in html
    assert replay_awq.page(tape) == html


def test_replay_text_cannot_close_the_inline_script():
    tape = replay_awq.read("timeline.json", fa3=True)
    tape["events"][-3]["text"] = "</script><script>alert(1)</script>"
    html = replay_awq.page(tape)
    assert html.count("</script>") == 1
    assert "</script><script>" not in html


@pytest.mark.parametrize("fa3", [False, True])
@pytest.mark.parametrize("fault", ["timing", "reading", "frames", "answer", "path", "sequence"])
def test_demo_replay(fault, fa3):
    run = replay_awq.read("run.json", fa3=fa3)
    tape = replay_awq.read("timeline.json", fa3=fa3)
    assert replay_awq.verify(run, tape, fa3=fa3)["single"]["end_to_end_tps"] > 0
    assert "/* DATA */ null" not in replay_awq.page(tape)
    if fault == "timing":
        tape["events"][-1]["staggered"]["end_to_end_tps"] += 10
    elif fault == "reading":
        tape["telemetry"][8]["util"] = 101
    elif fault == "frames":
        tape["timecode"][0] = None
    elif fault == "answer":
        tape["events"][-3 if fa3 else -2]["text"] = "mismatch"
    elif fault == "path":
        if fa3:
            tape["events"][-2]["attention"] = ["decode", "prefill"]
        else:
            tape["events"][-2]["event"] = "traces"
    elif fault == "sequence":
        tape["events"][8]["seconds"] = 0
    with pytest.raises(ValueError):
        replay_awq.verify(run, tape, fa3=fa3)


def test_intake(monkeypatch):
    rows = "NVIDIA TITAN V, 560.94, 7.0, 12288\nUnlisted, 588.82, 7.2, 8192\n"

    def query(cmd, **kwargs):
        assert "--query-gpu=name,driver_version,compute_cap,memory.total" in cmd
        return rows

    monkeypatch.setattr(subprocess, "check_output", query)
    data = probe.inventory()
    assert data["inference_verified"] is False
    assert [x["listed_build_target"] for x in data["physical_devices"]] == [True, False]
    from kuda._arch import SUPPORTED

    assert probe.TARGETS == SUPPORTED
    with pytest.raises(ValueError):
        probe.parse("bad, 545.35, 7.0, 123, unexpected")

    def no_query(cmd, **kwargs):
        raise FileNotFoundError("private-device-name")

    monkeypatch.setattr(subprocess, "check_output", no_query)
    data = probe.inventory()
    assert data["status"] == "nvidia-inventory-unavailable"
    assert "private-device-name" not in json.dumps(data)


def test_temperature_consistency(tmp_path):
    source = verify.ROOT / "adaptive" / "fixed-k1.json"
    path = tmp_path / "trial.json"
    sensor = path.with_suffix(".telemetry.json")
    path.write_bytes(source.read_bytes())
    sample = verify.read(source.with_suffix(".telemetry.json"))
    sensor.write_text(json.dumps(sample))
    assert verify.timing(path) < 85
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="changed"):
        verify.timing(path)
    path.write_bytes(source.read_bytes())
    for value, field in [
        (True, "thermal"),
        (85, "celsius"),
        (0, "sm_mhz"),
        (float("nan"), "watts"),
    ]:
        corrupt = deepcopy(sample)
        corrupt["samples"][1][field] = value
        sensor.write_text(json.dumps(corrupt))
        with pytest.raises(ValueError):
            verify.timing(path)


def test_sensor_and_order():
    assert run_hybrid.parse_sensor("72, 127.67, 1515, Active, Not Active")["thermal"]
    with pytest.raises(ValueError):
        run_hybrid.parse_sensor("72, 127.67, 1515, n/a, Not Active")
    for key in ("adaptive", "packed", "routes"):
        jobs = list(run_hybrid.jobs([key]))
        assert len(jobs) == (20 if key == "routes" else 16)
        assert len({j[1] for j in jobs}) == len(jobs)
        assert [j[3] for j in jobs] == [j[3] for j in reversed(jobs)]


def test_generation_audit():
    verify.baseline()
    data = verify.read(verify.ROOT / "adaptive" / "fixed-k1.json")
    verify.check_engine(data, "9B", "kuda", adaptive=True)
    verify.verify_trials(data, "fixed", 3, 9)
    data["median"]["total_ms"] -= 1
    with pytest.raises(ValueError, match="medians"):
        verify.verify_trials(data, "fixed", 3, 9)
    data["engine"]["cubins"]["hybrid"] = "0" * 64
    with pytest.raises(ValueError, match="modules"):
        verify.check_engine(data, "9B", "kuda", adaptive=True)
    data = verify.read(verify.ROOT / "adaptive" / "fixed-l1.json")
    data["engine"]["libraries"].append("libkuda.so")
    with pytest.raises(ValueError, match="standalone"):
        verify.check_engine(data, "9B", "llama.cpp", adaptive=True)


def test_awq_fa3_video_manifest(tmp_path):
    tape = replay_awq.read("timeline.json", fa3=True)
    info = replay_awq.read("video.json", fa3=True)
    replay_awq.verify_video(info, tape)
    wrong = tmp_path / "wrong.mp4"
    wrong.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="SHA-256"):
        replay_awq.verify_video(info, tape, wrong)
    with pytest.raises(ValueError, match="metadata"):
        replay_awq.verify_video(info, replay_awq.read("timeline.json"))


def test_awq_must_be_a_real_refusal():
    msg = "The quantization method awq is not supported for the current GPU. Minimum capability: 75. Current capability: 70."
    assert awq_demo.classify(msg) == awq_demo.REFUSAL
    for bad in ("CUDA out of memory", msg.replace("75", "80"), msg.replace("awq", "fp8")):
        with pytest.raises(ValueError):
            awq_demo.classify(bad)


@pytest.mark.parametrize(
    "key", ["model", "output", "prompt", "warmup", "decode", "timing", "thermal", "trace"]
)
def test_awq_tampering(key):
    d = verify.read(verify.ROOT / "serving" / "awq-1.json")
    assert awq_demo.validate(d)["single"]["end_to_end_tps"] > 0
    p = d["plugin"]
    case = p["runs"]["staggered"]
    if key == "model":
        d["files"]["tokenizer.json"] = "0" * 64
    elif key == "output":
        for row in case["rows"]:
            row["outputs"][1][0] += 1
    elif key == "prompt":
        case["prompts"][0][0] += 1
    elif key == "warmup":
        p["warmup"] = 3
    elif key == "decode":
        p["runs"]["single"]["rows"][0]["decode_tps"] += 1
    elif key == "timing":
        case["rows"][0]["arrival_ms"][-1] = 0
    elif key == "thermal":
        case["rows"][0]["gpu"]["sw_slowdown"] = True
    elif key == "trace":
        p["attention"] = []
    with pytest.raises(ValueError):
        awq_demo.validate(d)


def test_awq_demo_requires_the_selected_decode_path(tmp_path):
    d = verify.read(verify.ROOT / "serving" / "awq-1.json")
    with pytest.raises(ValueError, match="trace"):
        awq_demo.validate(d, fa3=True)
    with pytest.raises(ValueError, match="KUDA process"):
        awq_demo.run(tmp_path, tmp_path, "default", None, fa3=True)
    # Use five measured repetitions of an actual FA3 run as a validation fixture.
    record = verify.read(replay_awq.HERE / "results" / "fa3" / "vllm.json")
    d["plugin"] = record["runs"]["fa3a"]
    d["plugin"]["reps"] = 5
    for group in d["plugin"]["runs"].values():
        group["rows"] = group["rows"][:7]
    assert awq_demo.validate(d, fa3=True)["single"]["end_to_end_tps"] > 0
    with pytest.raises(ValueError, match="trace"):
        awq_demo.validate(d)
    d["plugin"]["paths"].append("decode")
    with pytest.raises(ValueError, match="trace"):
        awq_demo.validate(d, fa3=True)


def test_awq_check_offline_without_vllm(monkeypatch, capsys):
    path = str(verify.ROOT / "serving" / "awq-1.json")
    monkeypatch.setattr(sys, "argv", ["awq_demo", "--check", path])
    awq_demo.main()
    assert json.loads(capsys.readouterr().out)["paths"] == ["decode", "prefill"]
    for extra in (["--answer"], ["model"], ["model", "new.json"]):
        monkeypatch.setattr(sys, "argv", ["awq_demo", "--check", path, *extra])
        with pytest.raises(SystemExit) as err:
            awq_demo.main()
        assert err.value.code == 2


def test_both_http_cache_settings():
    record = verify.read(verify.CURRENT / "http.json")
    assert len(verify.http_checks(record)) == 2
    for field, invalid in [
        ("prefix_cache", True),
        ("answers", ["Paris"]),
        ("stream", [False] * 4),
        ("traces", []),
    ]:
        bad = deepcopy(record)
        bad["runs"][0][field] = invalid
        with pytest.raises(ValueError, match="HTTP"):
            verify.http_checks(bad)


def test_ticket_reader(tmp_path):
    source = tmp_path / "test.jsonl"
    lines = [
        json.dumps({"label": l, "text": "private ticket " + str(i)})
        for i, l in enumerate(_tickets.LABELS)
    ]
    source.write_text("\n".join(lines))
    assert [i for i, _ in _tickets.load(source)] == [0, 1, 2]
    for bad in (
        lines[0],
        '{"label":"TECH","text":"<|user|>private ticket"}',
        '{"label":"TECH","label":"SALES","text":"private ticket"}',
        '{"label":"OTHER","text":"private ticket"}',
        "{",
        "[]",
        "{}",
        '{"text":"private ticket","extra":3,"label":"TECH"}',
    ):
        source.write_text("\n".join([*lines, bad]))
        with pytest.raises(ValueError) as exc:
            _tickets.load(source)
        assert "private ticket" not in str(exc.value)


def test_archived_pilot_scenarios():
    pairs, peak = pilot.recorded("9B")
    base = pilot.assess(pairs, "9B", 95, 100)
    assert base["decision"] == "retain_baseline"
    report = pilot.assess(pairs, "9B", 95, 35)
    assert report["decision"] == "shadow_kuda"
    assert report["tickets"] == 24 and report["first_pass_agreement"] == 24
    assert all(item["timings"] == 144 for item in report["engines"].values())
    sheet = render({**report, "origin": "recorded", "peak_c": peak})
    assert "<script" not in sheet and "https:" not in sheet
    assert "fixture_sha256" not in json.dumps(report) and "targets" not in json.dumps(report)
    assert pilot.assess(pairs, "9B", 99, 1)["decision"] == "manual_review"
    tiny, _ = pilot.recorded("0.8B")
    assert pilot.assess(tiny, "0.8B", 95, 35)["decision"] == "manual_review"
    for limit in (float("nan"), float("inf"), 0):
        with pytest.raises(ValueError):
            pilot.assess(tiny, "0.8B", 95, limit)


def test_private_pilot_and_fail_closed():
    pairs, _ = pilot.recorded("9B")
    for entries in pairs.values():
        for d in entries:
            d.update(set="private", fixture_sha256="a" * 64)
            d["debug"] = "secret"
    rows = pairs["kuda"][1]["scores"]["runs"]
    rows[-1]["label"] = (rows[-1]["label"] + 1) % 3
    result = pilot.assess(pairs, "9B", 80, 35, private=True)
    assert not result["engines"]["kuda"]["stable"] and result["decision"] == "manual_review"
    assert "secret" not in json.dumps(result) and "a" * 64 not in json.dumps(result)
    pairs["kuda"][1]["tokens"][0] += 1
    with pytest.raises(ValueError, match="Unpaired"):
        pilot.assess(pairs, "9B", 95, 35, private=True)


@pytest.mark.parametrize("name", ["mixed", "challenge"])
@pytest.mark.parametrize("tiled", [False, True])
def test_routing_examples(name, tiled):
    pairs, peak = pilot.recorded("9B", example=name, tiled=tiled)
    report = pilot.assess(pairs, "9B", 95, 35, example=name, tiled=tiled)
    n = 18 if name == "mixed" else 36
    assert report["tickets"] == n and peak < 85
    assert report["prefix_tokens"] == (133 if tiled else 130)
    assert report["buckets"] == ([32, 48, 64] if tiled else [32])
    if name == "mixed":
        assert report["decision"] == ("shadow_kuda" if tiled else "manual_review")
        assert report["suffixes_in_bucket"] == (18 if tiled else 12)
    for e in report["engines"].values():
        assert e["timings"] == 6 * n
        assert all(
            set(b) == {"tickets", "suffix", "p50", "p95"} and b["tickets"] >= 4
            for b in e["by_suffix"]
        )
    html = render({**report, "peak_c": peak, "origin": "recorded"})
    assert ("32/48/64" in html) == tiled
    assert "fixture_sha256" not in html and "targets" not in json.dumps(report)
    pairs["kuda"][1]["buckets"] = [128]
    with pytest.raises(ValueError, match="Runtime"):
        pilot.assess(pairs, "9B", 95, 35, example=name, tiled=tiled)


def test_docker_context():
    assert container.gpu_indices("0,1") == [0, 1]
    for malformed in ("0,0", "all", "-1", "0,1,"):
        with pytest.raises(ValueError):
            container.gpu_indices(malformed)
    with tarfile.open(fileobj=io.BytesIO(container.context())) as ctx:
        assert {"Dockerfile", "app/tests/test_qwen35.py", "app/LICENSE", "app/NOTICE"} <= set(
            ctx.getnames()
        )
        assert all(
            t.isreg()
            and (t.name == "Dockerfile" or t.name.startswith("app/"))
            and not any(k in t.name for k in (".env", ".git", "..", "__pycache__", ".gguf"))
            for t in ctx
        )


def test_staging_changes_are_rejected(tmp_path):
    files = {}
    for name in ("bin/python3.12", "site/torch/__init__.py"):
        path = tmp_path / name
        path.parent.mkdir(parents=True)
        path.write_bytes(b"fixture")
        files[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    (tmp_path / "manifest.json").write_text(json.dumps({"files": files}))
    container.verify_runtime(tmp_path)
    with pytest.raises(ValueError, match="with-tests"):
        container.verify_runtime(tmp_path, tests=True)
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="digest"):
        container.verify_runtime(tmp_path)
