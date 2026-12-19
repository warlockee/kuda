"""Optional vLLM plugin tests. Install the wheel so entry points are discoverable."""

import importlib.metadata
import os

import pytest
import torch
from vllm.platforms.interface import DeviceCapability
from vllm.v1.attention.backend import AttentionType, CommonAttentionMetadata
from vllm.v1.attention.backends.registry import AttentionBackendEnum, register_backend

from kuda._arch import NATIVE_BF16, SUPPORTED
from kuda.vllm_backend import KudaBackend, KudaBuilder, KudaImpl
from kuda.vllm_plugin import register


def test_plugin(monkeypatch):
    slot = AttentionBackendEnum.CUSTOM
    entries = importlib.metadata.entry_points(group="vllm.general_plugins", name="kuda")
    assert len(entries) == 1 and next(iter(entries)).load() is register
    assert not slot.is_overridden(), (
        "Run this check in a fresh process without another CUSTOM plugin"
    )
    monkeypatch.delenv("KUDA_VLLM", raising=False)
    monkeypatch.delenv("KUDA_VLLM_INT4", raising=False)
    register()
    assert not slot.is_overridden()
    try:
        monkeypatch.setenv("KUDA_VLLM", "1")
        register()
        register()
        assert slot.get_class() is KudaBackend
        assert slot.get_class().get_impl_cls() is KudaImpl
        assert slot.get_class().get_builder_cls() is KudaBuilder
        slot.clear_override()
        register_backend(slot, "another.plugin.Attention")
        with pytest.raises(RuntimeError, match="already registered"):
            register()
        assert slot.get_path() == "another.plugin.Attention"
    finally:
        slot.clear_override()


def config_errors(sm, dtype, *, kv_dtype="auto", width=64, block=16):
    return KudaBackend.validate_configuration(
        head_size=width,
        dtype=dtype,
        kv_cache_dtype=kv_dtype,
        block_size=block,
        use_mla=False,
        has_sink=False,
        use_sparse=False,
        use_mm_prefix=False,
        use_per_head_quant_scales=False,
        device_capability=DeviceCapability(*divmod(sm, 10)),
        attn_type=AttentionType.DECODER,
    )


@pytest.mark.parametrize("sm", [61, *SUPPORTED, 90, 110])
def test_capabilities(sm):
    fp16 = (110,) if torch.version.hip else SUPPORTED
    bf16 = (110,) if torch.version.hip else NATIVE_BF16
    assert bool(config_errors(sm, torch.float16)) == (sm not in fp16)
    assert bool(config_errors(sm, torch.bfloat16)) == (sm not in bf16)
    assert config_errors(sm, torch.float16, width=40)
    assert config_errors(sm, torch.float16, block=15)
    assert config_errors(sm, torch.float16, kv_dtype="fp8")
    assert config_errors(sm, torch.bfloat16, kv_dtype="float16")


@pytest.mark.skipif(not torch.version.hip, reason="Requires ROCm vLLM")
def test_rdna_family_is_not_a_device_match(monkeypatch):
    from vllm.platforms import rocm

    for arch in ("gfx1100", "gfx1101", "gfx1103", "gfx1201", ""):
        monkeypatch.setattr(rocm, "_GCN_ARCH", arch)
        assert config_errors(110, torch.bfloat16)


def test_decoder_contract():
    assert not KudaBackend.__abstractmethods__ and not KudaBuilder.__abstractmethods__
    assert KudaBackend.get_kv_cache_shape(8, 16, 2, 64) == (8, 2, 16, 2, 64)
    impl = KudaImpl(4, 64, 0.125, 2)
    q = torch.ones((3, 4, 64), dtype=torch.half)
    out = torch.empty_like(q)
    assert impl.forward(None, q, None, None, None, None, out) is out
    assert not out.any()
    assert KudaBackend.supports_sliding_window()
    assert impl.sliding_window == (-1, -1) and impl.logits_soft_cap == 0.0
    assert KudaImpl(4, 64, 0.125, 2, sliding_window=256).sliding_window == (255, 0)
    for args in (
        {"sliding_window": 0},
        {"sliding_window": True},
        {"sliding_window": 2**31},
        {"logits_soft_cap": float("nan")},
        {"logits_soft_cap": -0.5},
    ):
        with pytest.raises(ValueError):
            KudaImpl(4, 64, 0.125, 2, **args)
    for args in (
        {"kv_cache_dtype": "fp8"},
        {"alibi_slopes": [1.0]},
    ):
        with pytest.raises(NotImplementedError):
            KudaImpl(4, 64, 0.125, 2, **args)


@pytest.mark.skipif(os.environ.get("KUDA_TEST_CUDA") != "1", reason="set KUDA_TEST_CUDA=1")
@pytest.mark.parametrize("mode", ["interleaved", "hnd"])
@pytest.mark.parametrize("width", [64, 128])
@pytest.mark.parametrize("window,cap", [(None, None), (9, 0.75), (1, None), (None, 2.0)])
@pytest.mark.parametrize("fa3", [False, True])
def test_cache_and_attention(mode, width, window, cap, fa3, monkeypatch):
    monkeypatch.setenv("KUDA_VLLM_FA3", str(int(fa3)))
    device = torch.device("cuda")
    assert torch.cuda.is_available()
    sm = torch.cuda.get_device_capability(device)
    torch.manual_seed(41)
    native = torch.version.hip or sm[0] * 10 + sm[1] in NATIVE_BF16
    for dtype in [torch.half] + ([torch.bfloat16] if native else []):
        impl = KudaImpl(6, width, 0.125, 2, sliding_window=window, logits_soft_cap=cap)
        assert impl.fa3 is fa3
        shape = (5, 2, 16, 2, width) if mode == "interleaved" else (5, 2, 16, 2 * width)
        cache = torch.zeros(shape, device=device, dtype=dtype)
        table = torch.tensor([[3, 1], [4, 0]], dtype=torch.int32, device=device)
        # Leave the tail unassigned. The final decode uses the split schedule.
        table = torch.nn.functional.pad(table, (0, 62), value=-1)
        q = torch.randn(35, 6, width, device=device, dtype=dtype)
        k, v = torch.randn(2, 35, 2, width, device=device, dtype=dtype)
        for start, lengths, seqs in [(0, [18, 15], [18, 15]), (33, [1, 1], [19, 16])]:
            slots = []
            ys = []
            for i, (n, context) in enumerate(zip(lengths, seqs)):
                pos = torch.arange(context - n, context, device=device)
                slots.append(16 * table[i, pos // 16] + pos % 16)
                j = start + sum(lengths[:i])
                indices = list(range(18, 33) if i else range(18))
                if start:
                    indices.append(j)
                key = k[indices].float().transpose(0, 1).repeat_interleave(3, 0)
                value = v[indices].float().transpose(0, 1).repeat_interleave(3, 0)
                scores = q[j : j + n].transpose(0, 1).float() @ key.mT * 0.125
                mask = torch.ones((n, context), dtype=torch.bool, device=device).triu(
                    context - n + 1
                )
                if window:
                    columns = torch.arange(context, device=device)
                    mask |= columns[None, :] <= pos[:, None] - window
                if cap:
                    scores = cap * (scores / cap).tanh()
                ys.append(
                    (scores.masked_fill(mask, -torch.inf).softmax(-1) @ value).transpose(0, 1)
                )
            offsets = torch.tensor([0, lengths[0], sum(lengths)], dtype=torch.int32)
            meta = CommonAttentionMetadata(
                query_start_loc=offsets.to(device),
                query_start_loc_cpu=offsets,
                seq_lens=torch.tensor(seqs, dtype=torch.int32, device=device),
                num_reqs=2,
                num_actual_tokens=sum(lengths),
                max_query_len=max(lengths),
                max_seq_len=max(seqs),
                block_table_tensor=table,
                slot_mapping=torch.cat(slots),
                causal=True,
            )
            out = torch.empty_like(q[start : start + sum(lengths)])
            y = impl.forward(None, q[start:], k[start:], v[start:], cache, meta, out)
            assert y is out
            tol = 0.02 if dtype == torch.bfloat16 else 0.003
            torch.testing.assert_close(y.float(), torch.cat(ys), atol=tol, rtol=tol)


@pytest.mark.parametrize("method", ["awq", "gptq"])
def test_int4_plugin(method):
    from vllm.model_executor.layers.quantization import get_quantization_config

    from kuda.vllm_int4 import KudaAWQConfig, KudaGPTQConfig

    name = "kuda_" + method
    cls = get_quantization_config(name)
    assert cls is (KudaAWQConfig if method == "awq" else KudaGPTQConfig)
    config = {"quant_method": method, "group_size": 128, "bits": 4}
    assert cls.override_quantization_method(config, method) is None
    assert cls.override_quantization_method(config, None) is None
    assert cls.override_quantization_method(config, name) == name
    layer_cfg = cls.from_config(config)
    assert layer_cfg.get_name() == name
    assert layer_cfg.get_supported_act_dtypes() == [torch.float16]
    assert layer_cfg.get_quant_method(torch.nn.Identity(), "unrelated") is None
    for bad in [{"bits": 8}, {"group_size": 0}, {"group_size": 40}]:
        with pytest.raises(ValueError):
            cls.from_config({**config, **bad})


@pytest.mark.skipif(os.environ.get("KUDA_TEST_CUDA") != "1", reason="set KUDA_TEST_CUDA=1")
@pytest.mark.parametrize("qkv", [True, False])
@pytest.mark.parametrize(("format_name", "value_name"), [("Q4_K", "Q6_K"), ("Q5_0", "Q8_0")])
@pytest.mark.parametrize(
    "dtype", [torch.half, torch.bfloat16] if torch.version.hip else [torch.half]
)
def test_gguf_shard_order(qkv, format_name, value_name, dtype):
    # Deliberately load shards out of order, as a sharded state dict can do.
    import gguf
    import numpy as np
    from types import SimpleNamespace

    from kuda.gguf import BLOCKS
    from kuda.vllm_gguf import _PackedMethod

    rng = np.random.default_rng(223)
    k = 256
    widths = {"q": 32, "k": 16, "v": 16} if qkv else {0: 32, 1: 32}
    kinds = {}
    data = {}
    dense = []
    for name, n in widths.items():
        fmt = value_name if name == "v" else format_name
        _, block, size = BLOCKS[fmt]
        raw = rng.integers(0, 256, (n * k // block, size), dtype=np.uint8)
        for pos in {"Q6_K": [208], "Q4_K": [0, 2], "Q5_0": [0], "Q8_0": [0]}[fmt]:
            raw[:, pos : pos + 2] = (
                rng.uniform(-0.0003, 0.0003, (len(raw), 1)).astype("<f2").view(np.uint8)
            )
        kinds[name] = getattr(gguf.GGMLQuantizationType, fmt)
        data[name] = torch.from_numpy(raw.reshape(n, -1))
        dense.append(torch.from_numpy(gguf.quants.dequantize(raw, kinds[name]).reshape(n, k)))
    layer = torch.nn.Module()
    meta = layer.qweight_type = torch.nn.Parameter(
        torch.zeros(1, device="cuda"), requires_grad=False
    )
    meta.shard_weight_type = kinds
    parts = layer.qweight = torch.nn.Parameter(torch.empty(0), requires_grad=False)
    parts.tensor_shape = (sum(widths.values()), k)
    parts.shard_id_map = {name: i for i, name in enumerate(reversed(widths))}
    parts.data_container = [data[name] for name in reversed(widths)]
    method = _PackedMethod()
    method.quant_config = SimpleNamespace(kuda_dtype=dtype)
    if dtype == torch.bfloat16 and format_name != "Q4_K":
        with pytest.raises(ValueError, match="compact Q4_K or Q6_K"):
            method.process_weights_after_loading(layer)
        assert hasattr(layer, "qweight")
        return
    method.process_weights_after_loading(layer)
    primary = {"Q4_K": 42, "Q5_0": 5}[format_name]
    value = {"Q6_K": 62, "Q8_0": 8}[value_name]
    assert method.formats == ((primary, primary, value) if qkv else (primary,))
    assert not hasattr(layer, "qweight")
    reference = torch.cat(dense).to(dtype).cuda().float()
    x = torch.randn(9, k, device="cuda", dtype=dtype)
    bias = torch.randn(reference.size(0), device="cuda", dtype=dtype)
    for m in (1, 4, 9):
        out = method.apply(layer, x[:m], bias)
        expected = x[:m].float() @ reference.T + bias.float()
        assert out.dtype == dtype
        torch.testing.assert_close(
            out.float(), expected, rtol=0.005 if dtype == torch.bfloat16 else 0.002, atol=0.005
        )
