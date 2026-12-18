"""The optional Volta schedule must preserve public plans and paged semantics."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from kuda import _driver, _fa3, _paths, paged


def test_specialization_inputs(tmp_path, monkeypatch):
    original = _paths.SRC
    (tmp_path / "volta").mkdir()
    for path in (original / "fa3.cu", original / "volta/fa3_gqa7.cu", *original.glob("*.cuh")):
        (tmp_path / path.relative_to(original)).write_bytes(path.read_bytes())
    modules = ("fa3", "fa3_gqa7")
    old = [_paths.fingerprint(key) for key in modules]
    monkeypatch.setattr(_paths, "SRC", tmp_path)
    assert old == [_paths.fingerprint(key) for key in modules]
    _paths.kernel_source("fa3_gqa7").write_text("// changed specialization")
    new = [_paths.fingerprint(key) for key in modules]
    assert new[0] == old[0] and new[1] != old[1]
    _paths.kernel_source("fa3").write_text("// changed dependency")
    assert all(_paths.fingerprint(k) != v for k, v in zip(modules, new, strict=True))


@pytest.mark.parametrize("batch,parts", [(1, 40), (2, 20), (3, 13), (4, 10)])
def test_schedule_boundaries(batch, parts, monkeypatch):
    monkeypatch.setattr(_fa3, "capability", lambda _: 70)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda _: SimpleNamespace(multi_processor_count=80)
    )
    opts = _fa3.options(True, (-1, -1), 0, 0.0, 0, None, False, 0)
    q = torch.empty((batch, 28, 128), dtype=torch.float16, device="meta")
    plan = opts.cache_plan(q.device, batch, 1, 8192, 28, 4, 128, 128)
    assert plan[0] == (16, 9, 6, 4)[batch - 1]

    def splits(**changes):
        params = {
            "q": q,
            "b": batch,
            "m": 1,
            "width": 512,
            "size": 16,
            "g": 4,
            "dv": 128,
            "opts": opts,
            "plan": plan,
        }
        params.update(changes)
        return _fa3._gqa7_splits(**params)

    monkeypatch.setattr(_fa3, "GQA7_ENABLED", False)
    assert splits() == 0
    monkeypatch.setattr(_fa3, "GQA7_ENABLED", True)
    for width in (128, 256, 512):
        assert splits(width=width) == parts
    for changes in [
        {"m": 2},
        {"width": 127},
        {"width": 513},
        {"size": 32},
        {"dv": 64},
        {"q": q.bfloat16()},
        {"q": q[:, :21]},
        {"g": 2},
        {"plan": (16, False, 2**31 - 1)},
        {"opts": replace(opts, margin=1)},
        {"opts": replace(opts, splits=8)},
        {"opts": replace(opts, causal=False)},
        {"opts": replace(opts, window=(32, 0))},
        {"opts": replace(opts, cap=1.0)},
        {"opts": replace(opts, chunk=8)},
    ]:
        assert splits(**changes) == 0
    for sm in (75, 80, 86, 87, 89):
        monkeypatch.setattr(_fa3, "capability", lambda _, sm=sm: sm)
        assert splits() == 0


VOLTA = [
    f"cuda:{i}"
    for i in range(torch.cuda.device_count())
    if torch.cuda.get_device_capability(i) == (7, 0)
]


@pytest.mark.parametrize("device", VOLTA)
@pytest.mark.parametrize("batch", [1, 2, 3, 4])
@pytest.mark.parametrize("layout", ["interleaved", "hnd"])
@pytest.mark.parametrize("capacity", [2048, 8192])
@torch.inference_mode()
def test_gqa7_replay(device, batch, layout, capacity, monkeypatch):
    if not _paths.target("fa3_gqa7", 70).is_file() and not _driver.GQA7_ENABLED:
        pytest.skip("Build optional fa3_gqa7 for the Volta replay")
    monkeypatch.setattr(_fa3, "GQA7_ENABLED", True)
    monkeypatch.setattr(_driver, "GQA7_ENABLED", True)
    _driver.preload(device, ("attention", "fa3"))
    rng = torch.Generator(device=device).manual_seed(4249)
    scale = 128**-0.5

    def rand(*size):
        return torch.randn(*size, generator=rng, dtype=torch.float16, device=device)

    pages = capacity // 16
    blocks = batch * pages
    if layout == "interleaved":
        k, v = rand(blocks, 2, 16, 4, 128).unbind(1)
    else:
        k, v = rand(blocks, 4, 16, 256).transpose(1, 2).chunk(2, dim=-1)
    q = rand(batch, 28, 128)
    x, y = rand(2, batch, 4, 128).unbind()
    table = torch.randperm(blocks, device=device, dtype=torch.int32, generator=rng).view(
        batch, pages
    )
    lengths = torch.ones(batch, device=device, dtype=torch.int32)
    starts = torch.arange(batch + 1, device=device, dtype=torch.int32)
    slots = table[:, 0].long() * 16
    called = []
    orig = _fa3.launch_fa3_cache

    def record(kernel, *args, **kwargs):
        called.append(kernel)
        return orig(kernel, *args, **kwargs)

    monkeypatch.setattr(_fa3, "launch_fa3_cache", record)

    def execute():
        return paged._scheduled_attention(
            q, x, y, k, v, slots, table, starts, lengths, 1, scale, fa3=True
        )

    for _ in range(2):
        execute()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.Stream(device=device)):
        out = execute()
    assert called == ["fa3_cache_f16_128_7"] * 3

    for step, bound in enumerate((1, 15, 16, 17, 57, capacity - 1, capacity)):
        active = batch - 1 if step == 4 else batch
        table.copy_(table.roll(1, 1))
        starts[-1] = active
        q.copy_(rand(*q.shape))
        x.copy_(rand(*x.shape))
        y.copy_(rand(*y.shape))
        expected = torch.zeros_like(out, dtype=torch.float32)
        slots.fill_(-1)
        for j in range(active):
            n = max(1, bound - 3 * j)
            lengths[j] = n
            block = table[j, (n - 1) // 16]
            slots[j] = block * 16 + (n - 1) % 16
        graph.replay()
        for j in range(active):
            n = max(1, bound - 3 * j)
            key, value = [
                buf[table[j, : (n + 15) // 16]].flatten(0, 1)[:n].transpose(0, 1).float()
                for buf in (k, v)
            ]
            assert torch.equal(key[:, -1], x[j].float())
            assert torch.equal(value[:, -1], y[j].float())
            scores = q[j].view(4, 7, 128).float() @ key.mT * scale
            expected[j] = (scores.softmax(-1) @ value).view(28, 128)
        torch.testing.assert_close(out.float(), expected, atol=0.0015, rtol=0.0015)
        assert not torch.count_nonzero(out[active:])
