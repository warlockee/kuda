"""Host-side HIP guardrails. Physical qualification uses python -m kuda.rocm check."""

import json
from types import SimpleNamespace

import pytest

from kuda import _hip


def test_offline_hip_sources():
    units = _hip.sources()
    assert {f"{name}.cu" for name in _hip.MODULES} <= set(units)
    assert "hip/hip_fp16.h" in units["base.cuh"]
    assert "cuda_fp16.h" in (_hip.SRC / "base.cuh").read_text()
    assert "0xffffffffu," not in "".join(units.values())
    assert "0xffffffffULL," in units["pack.cuh"]
    assert "ATTENTION(128)" in units["attention.cu"]
    assert "wmma::" not in units["attention.cu"]
    assert "__builtin_amdgcn_wmma_f32_16x16x16_f16_w32" in units["prefill.cu"]
    assert _hip.fingerprint(units) != _hip.fingerprint({**units, "pack.cuh": "changed"})
    with pytest.raises(RuntimeError, match="Review HIP"):
        _hip._replace("changed", "original", "hip")


def test_serving_sources():
    core = _hip.sources()
    units = _hip.serving_sources()
    assert set(units) == {"base.cuh", "bf_storage.cuh", "bf16.cu", "fa3.cu"}
    assert _hip.fingerprint(core) != _hip.fingerprint(units)
    for name in ("bf16.cu", "fa3.cu"):
        assert "__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32" in units[name]
        assert "wmma::" not in units[name]
    assert "fa3_page_lengths" in units["fa3.cu"]
    assert "cache_write" in units["fa3.cu"]
    assert "int origin" in units["fa3.cu"]
    assert "int origin" not in (_hip.SRC / "fa3.cu").read_text()


def test_packed_bf16_sources():
    units = _hip.packed_bf16_sources()
    assert set(units) == {"base.cuh", "pack.cuh", "bf_storage.cuh", "qbf16.cu"}
    assert "__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32" in units["qbf16.cu"]
    assert "__float2half" not in units["qbf16.cu"]
    assert len({_hip.fingerprint(x) for x in (units, _hip.sources(), _hip.serving_sources())}) == 3
    with pytest.raises(ValueError, match="one HIP image"):
        _hip._group(True, True)


def test_packed_bf16_precision_guard(monkeypatch):
    import torch

    from kuda.quant import _packed_bf16

    monkeypatch.setattr(torch.version, "hip", None)
    assert not _packed_bf16(torch.bfloat16, 42)
    monkeypatch.setattr(torch.version, "hip", "test")
    for fmt in (42, 62):
        assert _packed_bf16(torch.bfloat16, fmt)
        for dtype in (torch.float, torch.half):
            assert not _packed_bf16(dtype, fmt)
    for fmt in (4, 5, 6, 8, 41, 43, 44, 52, 61):
        assert not _packed_bf16(torch.bfloat16, fmt)


@pytest.mark.parametrize("arch,lanes", [("gfx1100", 32), ("gfx1102", 64), ("gfx900", 64), ("", 32)])
def test_wave32_arch_guard(arch, lanes):
    with pytest.raises(RuntimeError, match="gfx1102 wave32"):
        _hip._validate_target(SimpleNamespace(gcnArchName=arch, warp_size=lanes))
    _hip._validate_target(SimpleNamespace(gcnArchName="gfx1102:xnack-", warp_size=32))


@pytest.mark.parametrize(
    "image", [b"", b"__CLANG_OFFLOAD_BUNDLE__" * 4, b"\x7fELF\x02\x01" + bytes(90)]
)
def test_reject_non_amd_code(image):
    with pytest.raises(RuntimeError, match="AMDGPU"):
        _hip._digest(image)


def test_hip_archive_integrity(tmp_path, monkeypatch):
    monkeypatch.setenv("KUDA_ROCM_CACHE", str(tmp_path))
    monkeypatch.setattr(_hip.shutil, "which", lambda _: "/fake/amdclang++")
    image = b"\x7fELF\x02\x01" + bytes(12) + b"\xe0\x00" + bytes(44)

    def fake_build(cmd, *, cwd, check):
        assert check and cmd[0] == "/fake/amdclang++"
        assert "--offload-arch=gfx1102" in cmd
        header = "bf_storage.cuh" if cmd[-3] in ("fa3.cu", "bf16.cu", "short.cu") else "pack.cuh"
        assert (cwd / cmd[-3]).is_file() and (cwd / header).is_file()
        (cwd / cmd[-1]).write_bytes(image)

    monkeypatch.setattr(_hip.subprocess, "run", fake_build)
    with pytest.raises(RuntimeError, match="kuda.rocm build"):
        _hip._image("quant")
    manifest = _hip.build()
    assert set(manifest["images"]) == set(_hip.MODULES)
    with pytest.raises(RuntimeError, match="build --serving"):
        _hip._image("fa3")
    serving = _hip.build(serving=True)
    assert set(serving["images"]) == set(_hip.SERVING)
    with pytest.raises(RuntimeError, match="build --packed-bf16"):
        _hip._image("qbf16")
    packed = _hip.build(packed_bf16=True)
    assert packed["images"] == {"qbf16": _hip._digest(image)}
    assert _hip._image("qbf16") == image
    with pytest.raises(RuntimeError, match="build --short-decode"):
        _hip._image("short")
    assert _hip.build(short=True)["images"] == {"short": _hip._digest(image)}
    assert _hip._image("short") == image
    assert _hip._image("fa3") == _hip._image("bf16") == image
    (tmp_path / serving["source"] / "fa3.hsaco").write_bytes(image + b"changed")
    with pytest.raises(RuntimeError, match="invalid fa3"):
        _hip._image("fa3")
    assert _hip._image("prefill") == image
    folder = tmp_path / manifest["source"]
    (folder / "quant.hsaco").write_bytes(image + b"more")
    with pytest.raises(RuntimeError, match="invalid quant"):
        _hip._image("quant")
    (folder / "manifest.json").write_text(json.dumps({**manifest, "arch": "gfx1100"}))
    with pytest.raises(RuntimeError, match="invalid fusion"):
        _hip._image("fusion")


def test_no_hip_fallback_for_unported_modules():
    with pytest.raises(NotImplementedError, match="speech"):
        _hip._image("speech")
    with pytest.raises(NotImplementedError, match="decode attention"):
        _hip._function(0, "attention", "attn_64")


def test_hip_scalar_abi():
    assert _hip._parameter(None, tuple).value is None
    assert _hip._parameter(-(1 << 31), tuple).value == -(1 << 31)
    assert _hip._parameter(1.5, tuple).value == 1.5
    with pytest.raises(ValueError, match="Invalid kernel scalar"):
        _hip._parameter(1 << 31, tuple)


def test_cuda_preserves_driver():
    torch = pytest.importorskip("torch")
    from kuda import _dispatch, _driver, attention, fusion, gguf, quant

    expected = _hip.launch if torch.version.hip else _driver.launch
    assert _dispatch.launch is expected
    assert _dispatch.preload is (_hip.preload if torch.version.hip else _driver.preload)
    for module in (attention, fusion, gguf, quant):
        assert module.launch is expected
