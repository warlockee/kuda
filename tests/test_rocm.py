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
        assert (cwd / cmd[-3]).is_file() and (cwd / "pack.cuh").is_file()
        (cwd / cmd[-1]).write_bytes(image)

    monkeypatch.setattr(_hip.subprocess, "run", fake_build)
    with pytest.raises(RuntimeError, match="kuda.rocm build"):
        _hip._image("quant")
    manifest = _hip.build()
    assert set(manifest["images"]) == set(_hip.MODULES)
    assert _hip._image("prefill") == image
    folder = tmp_path / manifest["source"]
    (folder / "quant.hsaco").write_bytes(image + b"more")
    with pytest.raises(RuntimeError, match="invalid quant"):
        _hip._image("quant")
    (folder / "manifest.json").write_text(json.dumps({**manifest, "arch": "gfx1100"}))
    with pytest.raises(RuntimeError, match="invalid fusion"):
        _hip._image("fusion")


def test_no_hip_fallback_for_unported_modules():
    with pytest.raises(NotImplementedError, match="fa3"):
        _hip._image("fa3")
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
