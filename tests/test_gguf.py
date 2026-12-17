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
