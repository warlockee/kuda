"""Run on CPU by default. KUDA_TEST_KEPLER=<ordinal> adds an actual device."""

import ctypes as C
import json
import math
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

from kuda.kepler import FORMATS, SIGNATURES, TARGETS, build
from kuda.kepler.device import Device, grid

gguf = pytest.importorskip("gguf")
Model = pytest.importorskip("kuda.kepler.model").Model
Q = gguf.GGMLQuantizationType


class Host(Device):
    """Use the same C++ bodies with a scalar reduction. No CUDA calls or libraries."""

    def __init__(self, lib):
        self.lib = lib
        self.live = {}
        for name, sig in SIGNATURES.items():
            func = getattr(lib, name)
            func.argtypes = [{"p": C.c_void_p, "i": C.c_int, "f": C.c_float}[k] for k in sig]
            func.restype = None

    def free_memory(self):
        return 1 << 28

    def empty(self, nbytes):
        data = np.full(nbytes, 255, dtype=np.uint8)
        self.live[data.ctypes.data] = data
        return data.ctypes.data

    def upload(self, data):
        data = np.array(data, copy=True, order="C")
        self.live[data.ctypes.data] = data
        return data.ctypes.data

    def _release(self, addr):
        del self.live[addr]

    def read(self, addr, count, dtype="float32"):
        return self.live[addr].reshape(-1).view(dtype)[:count].copy()

    def _launch(self, name, count, *params):
        assert grid(name, count) > 0
        assert len(SIGNATURES[name]) == len(params)
        for kind, v in zip(SIGNATURES[name], params):
            if kind == "p" and v:
                assert v in self.live
        getattr(self.lib, name)(*params)


@pytest.fixture(scope="session")
def scalar(tmp_path_factory):
    cxx = shutil.which(os.environ.get("CXX", "g++"))
    if not cxx or sys.platform != "linux":
        pytest.skip("Scalar test needs a Linux C++ compiler with _Float16")
    so = tmp_path_factory.mktemp("kepler") / "reference.so"
    subprocess.run(
        [
            cxx,
            "-std=c++11",
            "-O1",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-x",
            "c++",
            "-DKUDA_SCALAR_TEST",
            "-fPIC",
            "-shared",
            build.SOURCE,
            "-o",
            so,
        ],
        check=True,
    )
    return C.CDLL(str(so))


@pytest.fixture(
    params=["host"]
    + (["gpu"] if os.environ.get("KUDA_TEST_KEPLER") else [])
    + (["replay"] if os.environ.get("KUDA_TEST_PTX_REPLAY") else [])
)
def device(request):
    if request.param == "host":
        yield Host(request.getfixturevalue("scalar"))
    elif request.param == "replay":
        from pathlib import Path

        from benchmarks.kepler_replay import ReplayDevice

        with ReplayDevice(0, Path(os.environ["KUDA_TEST_PTX_REPLAY"])) as target:
            yield target
    else:
        with Device(int(os.environ["KUDA_TEST_KEPLER"])) as real:
            yield real


def matrix(rng, fmt, n, k):
    code, group, size = FORMATS[fmt]
    assert int(Q[fmt]) == code
    if fmt in ("F32", "F16", "BF16"):
        arr = rng.normal(0, 0.025, (n, k)).astype("f")
        raw = gguf.quants.quantize(arr, Q[fmt])
    else:
        raw = rng.integers(0, 256, (n * k // group, size), dtype=np.uint8)
        offsets = {
            "Q4_0": [(0, 0.006)],
            "Q8_0": [(0, 0.0004)],
            "Q4_K": [(0, 0.00006), (2, 0.0005)],
            "Q6_K": [(208, 0.00002)],
        }
        for offset, scale in offsets[fmt]:
            raw[:, offset : offset + 2] = (
                rng.uniform(0.4 * scale, scale, (len(raw), 1)).astype("e").view("B")
            )
        raw = raw.reshape(n, -1)
    expected = gguf.quants.dequantize(raw, Q[fmt]).reshape(n, k).astype("f")
    return np.ascontiguousarray(raw), expected


@pytest.mark.parametrize("fmt", FORMATS)
def test_gather_gemv(device, fmt):
    rng = np.random.default_rng(701)
    n, k = 13, 512
    raw, w = matrix(rng, fmt, n, k)
    a = device.upload(raw)
    code = FORMATS[fmt][0]
    out = device.empty(4 * k)
    device._launch("kp_gather", k, a, out, code, 7, k)
    np.testing.assert_allclose(device.read(out, k), w[7], atol=2e-7, rtol=2e-5)
    x, b, y = (rng.standard_normal(size).astype("f") for size in [k, n, n])
    out = device.upload(y)
    device._launch("kp_gemv", n, a, device.upload(x), device.upload(b), out, code, n, k, 1)
    np.testing.assert_allclose(device.read(out, n), w @ x + b + y, atol=2e-5, rtol=2e-5)
    device._launch("kp_gemv", n, a, device.upload(x), 0, out, code, n, k, 0)
    np.testing.assert_allclose(device.read(out, n), w @ x, atol=2e-5, rtol=2e-5)


def test_bf16_rounding(device):
    u = np.array(
        [
            0,
            0x80000000,
            0x3F808000,
            0x3F818000,
            0x7F800000,
            0xFF800000,
            0x7F800001,
            0xFF800001,
            0x00008001,
            0x7F7FFFFF,
        ],
        dtype=np.uint32,
    )
    expected = [0, 0x8000, 0x3F80, 0x3F82, 0x7F80, 0xFF80, 0x7FC0, 0xFFC0, 1, 0x7F80]
    out = device.empty(2 * len(u))
    device._launch("kp_bf16", len(u), device.upload(u), out, len(u))
    np.testing.assert_array_equal(device.read(out, len(u), "uint16"), expected)


def reference(q, k, v, causal, scale):
    m, h, _d = q.shape
    length, g, _ = k.shape
    scores = np.einsum("mhd,thd->mht", q.astype("d"), np.repeat(k, h // g, axis=1)) * scale
    out = np.zeros(q.shape)
    lse = np.full((m, h), -np.inf)
    for i in range(m):
        end = length - m + i + 1 if causal else length
        if end <= 0:
            continue
        logits = scores[i, :, :end]
        highest = logits.max(-1, keepdims=True)
        weights = np.exp(logits - highest)
        norm = weights.sum(-1, keepdims=True)
        out[i] = np.einsum("ht,thd->hd", weights / norm, np.repeat(v[:end], h // g, axis=1))
        lse[i] = (highest + np.log(norm)).ravel()
    return out, lse


@pytest.mark.parametrize(
    "m,length,h,g,d,causal,paged",
    [
        (7, 3, 6, 2, 8, True, False),
        (1, 257, 4, 1, 128, True, True),
        (5, 33, 8, 2, 80, False, True),
        (3, 17, 2, 2, 64, True, False),
        (6, 6, 4, 4, 30, True, True),
    ],
)
def test_attention(device, m, length, h, g, d, causal, paged):
    rng = np.random.default_rng(309)

    def sample(*shape):
        return rng.normal(0, 1.4, shape).astype("f")

    q = sample(m, h, d)
    k, v = sample(length, g, d), sample(length, g, d)
    scale = 1 / math.sqrt(d)
    expected, logs = reference(q, k, v, causal, scale)
    page, table = 4, 0
    if paged:
        order = np.arange((length + page - 1) // page, dtype="i")[::-1].copy()
        table = device.upload(order)

        def physical(t):
            storage = np.full((len(order), page, g, d), np.nan, dtype="f")
            for j, row in enumerate(t):
                storage[order[j // page], j % page] = row
            return storage

        k, v = physical(k), physical(v)
    out, lse = device.empty(q.nbytes), device.empty(4 * m * h)
    device._launch(
        "kp_attention",
        m * h,
        device.upload(q),
        device.upload(k),
        device.upload(v),
        table,
        out,
        lse,
        m,
        length,
        h,
        g,
        d,
        page,
        int(causal),
        scale,
    )
    np.testing.assert_allclose(
        device.read(out, q.size).reshape(q.shape), expected, atol=2e-5, rtol=2e-5
    )
    np.testing.assert_allclose(device.read(lse, m * h).reshape(m, h), logs, atol=2e-5, rtol=2e-5)


def fixture(path, family, mixed=False, *, sliding=False, bad_shape=False, dim=None, padded=False):
    rng = np.random.default_rng(372)
    w, h, g, f, n = (256, 4, 2, 256, 23) if mixed else (32, 4, 2, 48, 23)
    d = dim or (128 if mixed else 8)
    wr = gguf.GGUFWriter(path, family)
    wr.add_embedding_length(w)
    wr.add_feed_forward_length(f)
    wr.add_head_count(h)
    wr.add_head_count_kv(g)
    wr.add_block_count(2)
    wr.add_context_length(128)
    wr.add_key_length(d)
    wr.add_value_length(d)
    wr.add_layer_norm_rms_eps(1e-6)
    wr.add_rope_freq_base(8192)
    if sliding:
        wr.add_sliding_window(48)
    weights = {}

    def add(name, rows, cols=0, fmt="F32"):
        if cols:
            raw, actual = matrix(rng, fmt if mixed else "F32", rows, cols)
            if padded:
                raw = raw.reshape(1, 1, *raw.shape)
            wr.add_tensor(name, raw, raw_dtype=Q[fmt if mixed else "F32"])
            weights[name] = actual.astype("d")
        else:
            v = rng.normal(0.0 if name.endswith(".bias") else 1.0, 0.03, rows).astype("f")
            if mixed and name == "output_norm.weight":
                raw = gguf.quants.quantize(v, Q.BF16)
                wr.add_tensor(name, raw, raw_dtype=Q.BF16)
                v = gguf.quants.dequantize(raw, Q.BF16)
            else:
                wr.add_tensor(name, v.reshape(1, 1, 1, -1) if padded else v)
            weights[name] = v.astype("d")

    add("token_embd.weight", n, w, "Q4_K")
    if family != "qwen2":
        add("output.weight", n, w, "Q6_K")
    add("output_norm.weight", w)
    for i in range(2):
        p = f"blk.{i}."
        add(p + "attn_norm.weight", w)
        add(p + "ffn_norm.weight", w)
        if family == "qwen3":
            add(p + "attn_q_norm.weight", d)
            add(p + "attn_k_norm.weight", d)
        for part, rows, cols, fmt in [
            ("attn_q", h * d, w, "Q4_0"),
            ("attn_k", g * d, w, "Q8_0"),
            ("attn_v", g * d, w, "BF16"),
            ("attn_output", w, h * d, "Q4_K"),
            ("ffn_gate", f, w, "Q4_K"),
            ("ffn_up", f, w, "F16"),
            ("ffn_down", w + int(bad_shape), f, "Q6_K"),
        ]:
            add(p + part + ".weight", rows, cols, fmt)
            if family == "qwen2" and part in ("attn_q", "attn_k", "attn_v"):
                add(p + part + ".bias", rows)
    wr.write_header_to_file()
    wr.write_kv_data_to_file()
    wr.write_tensors_to_file()
    wr.close()
    return weights


def full_prefix(model, weights, tokens):
    """Float64 full-sequence NumPy reference with no incremental KV state."""

    def rms(x, name):
        return x / np.sqrt(np.mean(x**2, axis=-1, keepdims=True) + 1e-6) * weights[name + ".weight"]

    def linear(x, name):
        return x @ weights[name + ".weight"].T + weights.get(name + ".bias", 0)

    def rotate(z):
        pairs = z[..., ::2], z[..., 1::2]
        if model.family != "llama":
            pairs = np.split(z, 2, axis=-1)
        a = np.arange(len(tokens)).reshape(-1, 1, 1) * 8192.0 ** (-np.arange(0, d, 2) / d)
        y = (pairs[0] + 1j * pairs[1]) * np.exp(1j * a)
        if model.family == "llama":
            return np.stack([y.real, y.imag], axis=-1).reshape(z.shape)
        return np.concatenate([y.real, y.imag], axis=-1)

    d = model.dim
    x = weights["token_embd.weight"][tokens]
    for i in range(2):
        p = f"blk.{i}."
        z = rms(x, p + "attn_norm")
        q, k, v = (linear(z, p + "attn_" + name).reshape(len(tokens), -1, d) for name in "qkv")
        if model.family == "qwen3":
            q, k = rms(q, p + "attn_q_norm"), rms(k, p + "attn_k_norm")
        y, _ = reference(rotate(q), rotate(k), v, True, d**-0.5)
        x = x + linear(y.reshape(len(tokens), -1), p + "attn_output")
        z = rms(x, p + "ffn_norm")
        gate = linear(z, p + "ffn_gate")
        x = x + linear(gate / (1 + np.exp(-gate)) * linear(z, p + "ffn_up"), p + "ffn_down")
    head = weights.get("output.weight", weights["token_embd.weight"])
    return head @ rms(x[-1], "output_norm")


@pytest.mark.parametrize("family,mixed", [("llama", False), ("qwen2", False), ("qwen3", True)])
def test_full_decoder(tmp_path, device, family, mixed):
    path = tmp_path / f"{family}.gguf"
    weights = fixture(path, family, mixed, padded=family == "llama")
    model = Model(path)
    session = model.session(device, 6)
    ids = [5, 3, 11]
    for pos in range(6):
        actual = session.step(ids[pos])
        ref = full_prefix(model, weights, ids[: pos + 1])
        np.testing.assert_allclose(actual, ref, atol=3e-5, rtol=4e-5)
        if pos >= 2:
            ids.append(int(ref.argmax()))
    assert session.generate(ids[:3], 4) == ids[3:]
    assert session.generate(ids[:3], 1, stop=[ids[3]]) == []
    assert session.generate(ids[:3], 4) == ids[3:]
    with pytest.raises(ValueError, match="capacity"):
        session.step(5)
    with pytest.raises(ValueError, match="vocabulary"):
        session.generate([model.vocab], 1)
    with pytest.raises(ValueError, match="capacity"):
        session.generate(ids, 1)
    with pytest.raises(ValueError, match="capacity"):
        model.required_bytes(129)
    if isinstance(device, Host):
        assert sum(t.nbytes for t in device.live.values()) == model.required_bytes(6)
        device.free_memory = lambda: model.required_bytes(6) - 1
        with pytest.raises(MemoryError):
            model.session(device, 6)


@pytest.mark.parametrize(
    "kwargs", [{"sliding": True}, {"bad_shape": True}, {"dim": 130}, {"dim": 3}]
)
def test_reject_bad_gguf(tmp_path, kwargs):
    path = tmp_path / "bad.gguf"
    fixture(path, "llama", **kwargs)
    with pytest.raises(ValueError):
        Model(path)


def test_numpy_ops(device):
    from kuda.kepler.ops import attention, bf16_bits

    rng = np.random.default_rng(32)
    q = rng.standard_normal((6, 4, 12)).astype("e")
    k = rng.standard_normal((4, 2, 12)).astype("f")
    v = rng.standard_normal(k.shape).astype("f")
    ref = reference(q, k, v, True, 0.125)
    for extra, key, value in [
        ({}, k, v),
        (
            {"table": [1, 0, -1], "length": 4},
            k.reshape(2, 2, 2, 12)[::-1],
            v.reshape(2, 2, 2, 12)[::-1],
        ),
    ]:
        result = attention(
            device, q, key, value, causal=True, scale=0.125, return_lse=True, **extra
        )
        for got, want in zip(result, ref):
            np.testing.assert_allclose(got, want, atol=3e-6, rtol=3e-6)
    expected = gguf.quants.quantize(k, Q.BF16).view(np.uint16)
    np.testing.assert_array_equal(bf16_bits(device, k), expected)
    for table in ([2, 0], [-1, 0], [0]):
        with pytest.raises(ValueError):
            attention(
                device, q, k.reshape(2, 2, 2, 12), v.reshape(2, 2, 2, 12), table=table, length=4
            )
    with pytest.raises(ValueError):
        attention(device, q, k, v, scale=float("nan"))
    with pytest.raises(TypeError):
        attention(device, q, k.astype(np.uint16), v)
    with pytest.raises(ValueError):
        attention(device, q[:, :3], k, v)
    if isinstance(device, Host):
        assert not device.live


def _image(tmp_path, sm):
    from hashlib import sha256

    binary = bytearray(64)
    binary[:6] = b"\x7fELF\x02\x01"
    binary[18] = 190
    binary[48] = sm
    folder = tmp_path
    meta = {
        "abi": SIGNATURES,
        "toolkit": "10.2",
        "sm": sm,
        "compute": 30 if sm == 32 else sm,
        "source_sha256": sha256(build.source_bytes()).hexdigest(),
        "bytes": len(binary),
        "sha256": sha256(binary).hexdigest(),
    }
    (folder / f"sm_{sm}.json").write_text(json.dumps(meta))
    (folder / f"sm_{sm}.cubin").write_bytes(binary)
    return binary


@pytest.mark.parametrize("sm", TARGETS)
def test_image_rejection(tmp_path, sm):
    binary = _image(tmp_path, sm)
    assert build.load_image(sm, tmp_path) == binary
    binary[24] ^= 255
    (tmp_path / f"sm_{sm}.cubin").write_bytes(binary)
    with pytest.raises(ValueError, match="Stale"):
        build.load_image(sm, tmp_path)
    binary[48] = 70
    with pytest.raises(ValueError, match="ELF"):
        build.check_elf(binary, sm)


def test_grids_and_abi():
    from kuda.kepler.device import _arguments

    for name, sig in SIGNATURES.items():
        params = [{"p": 2**47 + 13, "i": -13, "f": 0.25}[x] for x in sig]
        values, addresses = _arguments(name, params)
        for actual, ptr, v in zip(values, addresses, params):
            assert actual.value == v
            assert C.addressof(actual) == ptr
        with pytest.raises(ValueError):
            _arguments(name, params[:-1])
    assert grid("kp_attention", 5) == 2
    assert grid("kp_gather", 129) == 2
    assert grid("kp_gemv", 1 << 30) == 65535
    with pytest.raises(ValueError):
        grid("kp_gather", 0)
    with pytest.raises(ValueError):
        build.check_ptx(b".target sm_30\n.entry kp_attention()", 30)
    with pytest.raises(ValueError):
        build.check_ptx(b".target sm_75", 35)


def test_estimate_never_opens_cuda(tmp_path, monkeypatch, capsys):
    from kuda.kepler import generate

    path = tmp_path / "demo.gguf"
    fixture(path, "llama", padded=True)
    monkeypatch.setattr(
        generate, "Device", lambda *args: pytest.fail("Unexpected CUDA initialization")
    )
    monkeypatch.setattr(sys, "argv", ["generate", str(path), "--estimate", "17"])
    generate.main()
    assert str(Model(path).required_bytes(17)) in capsys.readouterr().out


@pytest.mark.skipif(sys.platform != "linux", reason="Linux CUDA Driver ABI")
def test_driver_binding_without_gpu(tmp_path, monkeypatch, scalar):
    """Stub driver dispatch checks actual parameter packing, buffer bounds and cleanup."""

    class Fake:
        sm = 35
        context = 0
        functions = tuple(SIGNATURES)

        def __init__(self):
            self.memory = {}

        def cuInit(self, flags):
            return 0

        def cuDeviceGet(self, dev, ordinal):
            assert ordinal == 0
            dev._obj.value = 0

        def cuDeviceComputeCapability(self, major, minor, dev):
            major._obj.value, minor._obj.value = divmod(self.sm, 10)

        def cuCtxCreate_v2(self, ctx, flags, dev):
            ctx._obj.value = self.context = 0x1010101010

        def cuModuleLoadData(self, module, ptr):
            assert C.string_at(ptr, 6) == b"\x7fELF\x02\x01"
            module._obj.value = 224

        def cuModuleGetFunction(self, ptr, module, name):
            ptr._obj.value = self.functions.index(name.decode()) + 1

        def cuCtxGetCurrent(self, ptr):
            ptr._obj.value = self.context

        def cuMemAlloc_v2(self, ptr, size):
            block = C.create_string_buffer(size.value)
            ptr._obj.value = C.addressof(block)
            self.memory[ptr._obj.value] = block

        def cuMemFree_v2(self, ptr):
            del self.memory[ptr.value]

        def cuMemGetInfo_v2(self, free, total):
            free._obj.value = total._obj.value = 1 << 28

        def cuMemcpyHtoD_v2(self, ptr, host, size):
            assert len(self.memory[ptr.value]) >= size.value
            C.memmove(ptr.value, host, size.value)

        def cuMemcpyDtoH_v2(self, host, ptr, size):
            assert len(self.memory[ptr.value]) >= size.value
            C.memmove(host, ptr.value, size.value)

        def cuLaunchKernel(self, fn, x, y, z, bx, by, bz, shared, stream, params, extra):
            name = self.functions[fn.value - 1]
            assert x > 0 and (y, z, bx, by, bz, shared, stream, extra) == (
                1,
                1,
                128,
                1,
                1,
                0,
                None,
                None,
            )
            types = {"p": C.c_uint64, "i": C.c_int32, "f": C.c_float}
            args = [types[t].from_address(addr).value for t, addr in zip(SIGNATURES[name], params)]
            for typ, val in zip(SIGNATURES[name], args):
                assert typ != "p" or not val or val in self.memory
            getattr(scalar, name)(*args)

        def cuCtxSynchronize(self):
            return 0

        def cuCtxDestroy_v2(self, ctx):
            self.context = 0
            self.memory.clear()

    Host(scalar)
    f = Fake()
    path = tmp_path / "qwen.gguf"
    weights = fixture(path, "qwen2")
    model = Model(path)
    _image(tmp_path, f.sm)
    monkeypatch.setattr(C, "CDLL", lambda name: f)
    with Device(0, tmp_path) as device:
        session = model.session(device, 4)
        session.step(2, logits=False)
        expected = full_prefix(model, weights, [2, 4])
        np.testing.assert_allclose(session.step(4), expected, rtol=3e-5, atol=3e-5)
        with pytest.raises(ValueError, match="allocation"):
            device.read(session.buffers["x"], model.width + 1)
        ptr = device.empty(13)
        device._release(ptr)
        with pytest.raises(ValueError, match="Foreign"):
            device._release(ptr)
    assert not f.memory
    assert not f.context
    with pytest.raises(RuntimeError, match="closed"):
        device.empty(32)
    f.sm = 70
    with pytest.raises(RuntimeError, match="Kepler only"):
        Device(0, tmp_path)


def test_constrained_tokenization():
    from kuda.kepler.generate import encode

    class Tokenizer:
        def token_to_id(self, name):
            return {"<|im_start|>": 1, "<|im_end|>": 2, "<think>": 3}.get(name)

        def encode(self, text, *, add_special_tokens):
            self.text = text
            self.special = add_special_tokens
            return self

        ids = (4, 5)

    t = Tokenizer()
    assert encode(t, "question", "qwen3") == t.ids
    assert "user\nquestion<|im_end|>" in t.text and t.text.endswith("<think>\n\n</think>\n\n")
    assert not t.special
    assert encode(t, "raw input", "qwen2", raw=True) == t.ids
    assert t.text == "raw input" and not t.special
    assert encode(t, "test", "llama") == t.ids and t.special


def test_overflow_avoiding_attention(device):
    from kuda.kepler.ops import attention

    q = np.ones((2, 4, 128), dtype="f") * 100
    k = np.stack([q[0, :1], -q[0, :1], q[0, :1]])
    v = np.arange(k.size, dtype="f").reshape(k.shape) / 100
    y, lse = attention(device, q, k, v, return_lse=True)
    assert np.isfinite(lse).all()
    np.testing.assert_allclose(y, np.broadcast_to((v[0] + v[2]) * 0.5, y.shape), atol=2e-6)


def test_invalid_tool_package(tmp_path):
    import importlib.util
    from pathlib import Path

    p = Path(__file__).resolve().parents[1] / "toolchain" / "extract_kepler.py"
    spec = importlib.util.spec_from_file_location("extract_kepler", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    candidates = json.loads(mod.MANIFEST.read_text())["packages"]
    for row in candidates:
        (tmp_path / row["url"].split("/")[-1]).write_bytes(b"incomplete")
    with pytest.raises(ValueError, match="SHA-256"):
        mod.unpack("10.2", tmp_path / "test", tmp_path)
    assert not (tmp_path / "test").exists()
