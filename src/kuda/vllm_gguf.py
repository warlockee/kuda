"""Model-scoped KUDA methods for Qwen2/2.5 and Qwen3 GGUF weights in vLLM V1.

The normal GGUF loader resolves names and records fused projection shards.
Repack raw bytes once after loading, keeping heterogeneous shards separate.
"""

import copy
import os
from math import prod

import torch
from gguf import GGMLQuantizationType
from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM

from .gguf import repack
from .quant import MIXED_QKV, PackedWeight, _mixed_qkv, concatenate

try:
    from vllm.model_executor.models.qwen2 import Qwen2ForCausalLM
except ModuleNotFoundError as exc:
    if exc.name != "vllm.model_executor.models.qwen2":
        raise
    # The 0.35 registry runs Qwen2 through its Transformers backend.
    from vllm.model_executor.models.transformers import TransformersForCausalLM as Qwen2ForCausalLM


# Earlier vLLM ships the classes in tree. vLLM 0.35 uses the official
# external plugin. Do not mask failures in either implementation's dependencies.
try:
    from vllm.model_executor.layers.quantization.gguf import (
        GGUFConfig,
        GGUFEmbeddingMethod,
        GGUFLinearMethod,
    )
except ModuleNotFoundError as exc:
    if exc.name != "vllm.model_executor.layers.quantization.gguf":
        raise
    try:
        from vllm_gguf_plugin.quantization import GGUFConfig, GGUFEmbeddingMethod, GGUFLinearMethod
    except ModuleNotFoundError as plugin_error:
        if plugin_error.name != "vllm_gguf_plugin":
            raise
        raise ImportError(
            "This engine needs vllm-gguf-plugin for GGUF models. "
            "If VLLM_PLUGINS is set, include both gguf and kuda."
        ) from plugin_error


_seen = set()


def _loaded_weights(layer):
    packed = layer.qweight
    n, k = packed.tensor_shape
    types = layer.qweight_type
    shards = packed.shard_id_map
    if shards:
        order = ("q", "k", "v") if "q" in shards else tuple(sorted(shards))
        if set(order) != set(shards):
            raise ValueError("Expected Q, K and V in the fused projection")
        raw = [
            (packed.data_container[shards[name]], types.shard_weight_type[name]) for name in order
        ]
    else:
        raw = [(packed, types.weight_type)]
    weights = []
    for chunk, code in raw:
        kind = GGMLQuantizationType(int(code)).name
        weights.append(repack(chunk.to(types.device), kind, chunk.size(0), k))
    if sum(w.n for w in weights) != n:
        raise ValueError(f"Expected {n} loaded GGUF rows")
    if len(weights) > 1 and len({w.format for w in weights}) == 1:
        weights = [concatenate(*weights)]
    return weights


class _PackedMethod:
    def process_weights_after_loading(self, layer):
        weights = _loaded_weights(layer)
        self.formats = tuple(w.format for w in weights)
        self.kuda_dtype = getattr(getattr(self, "quant_config", None), "kuda_dtype", torch.half)
        if self.kuda_dtype == torch.bfloat16:
            if not torch.version.hip or not set(self.formats) <= {42, 62}:
                raise ValueError("Packed BF16 requires compact Q4_K or Q6_K on gfx1102")
            from . import _hip

            _hip.preload(weights[0].device, _hip.PACKED_BF16)
        self.input_size = weights[0].k
        self.trace = os.environ.get("KUDA_VLLM_TRACE") == "1"
        del layer.qweight, layer.qweight_type
        for i, w in enumerate(weights):
            layer.register_parameter(
                f"kuda_codes_{i}", torch.nn.Parameter(w.codes, requires_grad=False)
            )
            layer.register_parameter(
                f"kuda_scales_{i}", torch.nn.Parameter(w.scales, requires_grad=False)
            )

    def _parts(self, layer):
        return [
            PackedWeight(
                getattr(layer, f"kuda_codes_{i}"),
                getattr(layer, f"kuda_scales_{i}"),
                fmt,
                self.input_size,
            )
            for i, fmt in enumerate(self.formats)
        ]

    def apply(self, layer, x, bias=None):
        weights = self._parts(layer)
        if len(weights) == 1:
            out = weights[0](x, bias)
        elif self.formats in MIXED_QKV and 1 <= prod(x.shape[:-1]) <= 4:
            out = _mixed_qkv(x, weights, bias.float() if bias is not None else None)
        else:
            pieces = (None,) * len(weights) if bias is None else bias.split([w.n for w in weights])
            out = torch.cat([w(x, b) for w, b in zip(weights, pieces)], dim=-1)
        if self.trace and self.formats not in _seen:
            _seen.add(self.formats)
            print(f"KUDA GGUF projection executed, formats={self.formats}", flush=True)
        return out


class _Projection(_PackedMethod, GGUFLinearMethod):
    pass


class _Embedding(_PackedMethod, GGUFEmbeddingMethod):
    def embedding(self, layer, x):
        (weight,) = self._parts(layer)
        return weight.gather(x, dtype=self.kuda_dtype)


class _Config(GGUFConfig):
    def get_quant_method(self, layer, prefix):
        default = super().get_quant_method(layer, prefix)
        if isinstance(default, GGUFEmbeddingMethod):
            return _Embedding(self)
        if isinstance(default, GGUFLinearMethod):
            return _Projection(self)
        return default


def _config(vllm_config, family, mapping):
    config = copy.copy(vllm_config)
    base = config.quant_config
    dtype = config.model_config.dtype
    packed_bf16 = torch.version.hip and dtype == torch.bfloat16
    if (
        not isinstance(base, GGUFConfig)
        or (dtype != torch.half and not packed_bf16)
        or config.parallel_config.tensor_parallel_size != 1
        or config.parallel_config.pipeline_parallel_size != 1
        or config.model_config.hf_config.model_type != family
    ):
        raise ValueError(
            f"Expected single GPU, dense {family} GGUF and FP16 or gfx1102 BF16 activations"
        )
    config.quant_config = _Config(unquantized_modules=list(base.unquantized_modules))
    config.quant_config.kuda_dtype = dtype
    config.quant_config.packed_modules_mapping = mapping
    return config


class KudaQwen2ForCausalLM(Qwen2ForCausalLM):
    def __init__(self, *, vllm_config, prefix=""):
        config = _config(vllm_config, "qwen2", getattr(self, "packed_modules_mapping", {}))
        super().__init__(vllm_config=config, prefix=prefix)


class KudaQwen3ForCausalLM(Qwen3ForCausalLM):
    def __init__(self, *, vllm_config, prefix=""):
        config = _config(vllm_config, "qwen3", self.packed_modules_mapping)
        super().__init__(vllm_config=config, prefix=prefix)
