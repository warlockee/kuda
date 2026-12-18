import numpy as np
import pytest
import torch

from kuda._arch import CAPABILITIES
from kuda.gguf import BLOCKS, repack


@pytest.mark.parametrize("fmt", list(BLOCKS))
def test_repack(fmt):
    gguf = pytest.importorskip("gguf")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    n, k = 37, 768
    _, block, width = BLOCKS[fmt]
    rng = np.random.default_rng(231)
    raw = rng.integers(0, 256, size=(n * k // block, width), dtype=np.uint8)
    # Independent synthetic blocks with valid scales and all integer codes.
    for off in [208] if fmt == "Q6_K" else [0, 2] if fmt == "Q4_K" else [0]:
        raw[:, off : off + 2] = (
            rng.uniform(-0.003, 0.003, size=(raw.shape[0], 1)).astype("<f2").view(np.uint8)
        )
    expected = gguf.quants.dequantize(raw, getattr(gguf.GGMLQuantizationType, fmt)).reshape(n, k)
    for dev in range(torch.cuda.device_count()):
        if torch.cuda.get_device_capability(dev) not in CAPABILITIES:
            continue
        w = repack(torch.from_numpy(raw).to(f"cuda:{dev}"), fmt, n, k)
        result = w.dequantize().cpu()
        torch.testing.assert_close(result, torch.from_numpy(expected).half(), atol=0, rtol=0)


def test_short():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    with pytest.raises(ValueError):
        repack(torch.zeros((143,), device="cuda", dtype=torch.uint8), "Q4_K", 1, 256)


@pytest.mark.parametrize("extra", [(), (1,), (1, 1)])
def test_gguf_matrix_extents(extra):
    from types import SimpleNamespace

    from kuda.gguf import _chunks

    assert _chunks(SimpleNamespace(shape=(3584, 152064, *extra))) == (152064, 3584)
    with pytest.raises(ValueError):
        _chunks(SimpleNamespace(shape=(3584, 152064, *extra, 2)))


@pytest.mark.parametrize("k", [32, 96, 224, 896, 4864])
def test_q5_layout(k):
    """Cross-check the even/odd planes, all signed codes and odd row strides."""
    from kuda.quant import pack_codes

    gguf = pytest.importorskip("gguf")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    rows = 19
    groups = rows * (k // 32)
    # Cycle across the sign boundary and mix the two halves of each GGML block.
    shifted = np.arange(groups)[:, None] * 13 + np.arange(32)[None, :] * 7
    biased = (shifted % 32).astype(np.uint8)
    factors = np.resize(np.array([-0.25, 0.0, 0.5, 0.03125, 2**-14], dtype="<f2"), groups)
    high = np.packbits(biased >> 4, axis=-1, bitorder="little")
    low = (biased[:, :16] & 15) | ((biased[:, 16:] & 15) << 4)
    raw = np.concatenate([factors.view(np.uint8).reshape(groups, 2), high, low], axis=1)
    expected = gguf.quants.dequantize(raw, gguf.GGMLQuantizationType.Q5_0).reshape(rows, k)
    for i in range(torch.cuda.device_count()):
        if torch.cuda.get_device_capability(i) not in CAPABILITIES:
            continue
        dev = f"cuda:{i}"
        src = torch.from_numpy(raw).to(dev)
        ref = pack_codes(
            torch.from_numpy(biased.astype(np.int8) - 16).to(dev).view(rows, k),
            torch.from_numpy(factors).to(dev).view(rows, -1),
            5,
        )
        got = repack(src, "Q5_0", rows, k)
        assert got.nbytes == ref.nbytes == groups * 22
        assert torch.equal(got.codes, ref.codes) and torch.equal(got.scales, ref.scales)
        assert torch.equal(got.dequantize().cpu(), torch.from_numpy(expected).half())
        with pytest.raises(ValueError):
            repack(src[:, :-1], "Q5_0", rows, k)
        for invalid in [-17, 16]:
            with pytest.raises(ValueError):
                pack_codes(
                    torch.full((rows, k), invalid, dtype=torch.int8, device=dev), ref.scales, 5
                )
