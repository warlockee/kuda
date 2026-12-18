"""Offline checks for the test-only vLLM PTX replay route."""

import json

import pytest

from benchmarks import kepler_vllm as replay


@pytest.fixture
def reference():
    return json.loads((replay.DEFAULT / "Qwen2.5-0.5B-Instruct-F16.json").read_text())


def test_reference(reference):
    assert replay.verify(reference) == 5 * 12
    assert reference["worker"]["kernel"] == "kp_attention"
    assert reference["executed_sm"] == 70 and reference["compute"] == 30


@pytest.mark.parametrize(
    "field", ["executed_sm", "ptx_sha256", "sha256", "fixture_sha256", "stream_chunks", "evidence"]
)
def test_wrong_target_or_input(reference, field):
    reference[field] = 0
    with pytest.raises(ValueError):
        replay.verify(reference)


def test_worker_record(reference):
    reference["worker"]["image"] = "0" * 64
    with pytest.raises(ValueError, match="Worker"):
        replay.verify(reference)


def test_request_reset(reference):
    reference["requests"][2]["server"][2] += 1
    reference["requests"][2]["direct"][2] += 1
    with pytest.raises(ValueError, match="reset"):
        replay.verify(reference)


def test_direct_mismatch(reference):
    reference["requests"][3]["direct"][0] += 1
    with pytest.raises(ValueError, match="Different token"):
        replay.verify(reference)


def test_missing_stream(reference):
    reference["requests"].pop()
    with pytest.raises(ValueError, match="Missing request"):
        replay.verify(reference)


def test_host_only_registration(tmp_path):
    from kuda.kepler.device import Device

    env = replay.replay_env(tmp_path)
    assert env["VLLM_PLUGINS"] == "kuda,kuda_bench_replay"
    assert env["KUDA_BENCH_REPLAY_DIR"] == str(tmp_path)
    assert replay.ReplayDevice is not Device
    original = object.__new__(Device)
    original.sm = 70
    with pytest.raises(RuntimeError, match="Kepler only"):
        original._image(0, tmp_path)


def test_replay_cannot_be_used_as_native_evidence(reference):
    from benchmarks import kepler_native as native

    with pytest.raises(ValueError, match="hardware"):
        native.verify(reference)
    reference.update(evidence=native.LABEL, sm=35)
    with pytest.raises(ValueError, match="hardware"):
        native.verify(reference)
    fake = object.__new__(replay.ReplayDevice)
    fake.sm = 35
    with pytest.raises(ValueError, match="physical"):
        native.native_info(fake)


def test_native_image_is_bound_to_hardware():
    from benchmarks import kepler_native as native

    for img in json.loads(native.DEFAULT.read_text())["images"]:
        native.check_image(img["sm"], img["sha256"])
        with pytest.raises(ValueError, match="cubin"):
            native.check_image(70, img["sha256"])
        with pytest.raises(ValueError, match="cubin"):
            native.check_image(img["sm"], "f" * 64)


def test_closed_device_has_no_identity():
    import ctypes

    from kuda.kepler.device import Device

    closed = object.__new__(Device)
    closed.ctx = ctypes.c_void_p()
    with pytest.raises(RuntimeError, match="closed"):
        closed.identify()


@pytest.mark.parametrize("bad", [True, -1, 1 << 25, 2.0])
def test_token_domain(reference, bad):
    for mode in ("server", "direct"):
        reference["requests"][3][mode][0] = bad
    with pytest.raises(ValueError, match="Invalid token"):
        replay.verify(reference)
