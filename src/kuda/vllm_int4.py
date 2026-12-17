"""Opt-in vLLM methods for dense AWQ GEMM and GPTQ INT4 projections.

Use vLLM parameter descriptors to load fused QKV and gate/up shards. Repack
on device once per layer. The runtime never selects an upstream INT4 kernel.
"""

import os

import torch
from vllm.model_executor.layers.linear import (
    LinearBase,
    LinearMethodBase,
    UnquantizedLinearMethod,
    register_weight_loader_v2_supported_method,
)
from vllm.model_executor.layers.quantization import register_quantization_config
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.model_executor.layers.quantization.utils.quant_utils import is_layer_skipped
from vllm.model_executor.parameter import (
    GroupQuantScaleParameter,
    PackedvLLMParameter,
    RowvLLMParameter,
)

from .int4 import checkpoint_format, repack_int4
from .quant import PackedWeight

_seen = set()


@register_weight_loader_v2_supported_method
class KudaInt4Linear(LinearMethodBase):
    def __init__(self, config):
        self.config = config
        self.trace = os.environ.get("KUDA_VLLM_TRACE") == "1"

    def create_weights(
        self,
        layer,
        input_size_per_partition,
        output_partition_sizes,
        input_size,
        output_size,
        params_dtype,
        **extra_weight_attrs,
    ):
        k, n = input_size_per_partition, sum(output_partition_sizes)
        if k != input_size or n != output_size:
            raise NotImplementedError("KUDA INT4 currently requires unsharded dense layers")
        group = self.config.group_size
        if group == -1:
            group = k
        if (
            params_dtype != torch.float16
            or k % group
            or group % 32
            or any(cols % 8 for cols in output_partition_sizes)
        ):
            raise ValueError("Invalid INT4 projection dtype, group size or packed width")
        awq = self.config.layout == "awq"
        loader = extra_weight_attrs["weight_loader"]
        dims = {"input_dim": 0, "output_dim": 1, "weight_loader": loader}
        groups = k // group
        shape = (k, n // 8) if awq else (k // 8, n)
        layer.qweight = PackedvLLMParameter(
            data=torch.empty(shape, dtype=torch.int32),
            packed_factor=8,
            packed_dim=int(awq),
            **dims,
        )
        layer.qzeros = PackedvLLMParameter(
            data=torch.empty(groups, n // 8, dtype=torch.int32),
            packed_factor=8,
            packed_dim=1,
            **dims,
        )
        layer.scales = GroupQuantScaleParameter(
            data=torch.empty(groups, n, dtype=params_dtype),
            **dims,
        )
        if not awq:
            layer.g_idx = RowvLLMParameter(
                data=torch.arange(k, dtype=torch.int32) // group,
                input_dim=0,
                weight_loader=loader,
            )

    def process_weights_after_loading(self, layer):
        packed = repack_int4(
            layer.qweight,
            layer.qzeros,
            layer.scales,
            layout=self.config.checkpoint,
            group_size=self.config.group_size,
            g_idx=getattr(layer, "g_idx", None),
        )
        layer.qweight = torch.nn.Parameter(packed.codes, requires_grad=False)
        layer.scales = torch.nn.Parameter(packed.scales, requires_grad=False)
        del layer.qzeros
        if hasattr(layer, "g_idx"):
            del layer.g_idx
        self.fmt = packed.format
        self.k = packed.k

    def apply(self, layer, x, bias=None):
        w = PackedWeight(layer.qweight, layer.scales, self.fmt, self.k)
        y = w(x, bias)
        if self.trace and self.config.layout not in _seen:
            _seen.add(self.config.layout)
            print(
                f"KUDA {self.config.layout} projection executed, input width={self.k}", flush=True
            )
        return y


class _Config(QuantizationConfig):
    def __init__(self, config):
        super().__init__()
        self.checkpoint = checkpoint_format(config)
        if config["quant_method"] != self.layout:
            raise ValueError(f"Expected a {self.layout} checkpoint")
        self.group_size = config.get("group_size", config.get("q_group_size"))
        if not isinstance(self.group_size, int) or (
            self.group_size != -1 and (self.group_size <= 0 or self.group_size % 32)
        ):
            raise ValueError("Expected INT4 groups of 32 contiguous weights or a multiple")
        if config.get("lm_head") or config.get("modules_in_block_to_quantize"):
            raise NotImplementedError("Quantized output heads and selective GPTQ are unsupported")
        self.skip = config.get("modules_to_not_convert") or []

    @classmethod
    def get_name(cls):
        return "kuda_" + cls.layout

    @classmethod
    def get_min_capability(cls):
        return 70

    @classmethod
    def get_supported_act_dtypes(cls):
        return [torch.float16]

    @classmethod
    def get_config_filenames(cls):
        return ["quant_config.json" if cls.layout == "awq" else "quantize_config.json"]

    @classmethod
    def override_quantization_method(cls, hf_quant_cfg, user_quant, **kwargs):
        if user_quant == cls.get_name() and hf_quant_cfg.get("quant_method") == cls.layout:
            checkpoint_format(hf_quant_cfg)
            return cls.get_name()
        return None

    @classmethod
    def from_config(cls, config):
        return cls(config)

    def get_quant_method(self, layer, prefix):
        if not isinstance(layer, LinearBase):
            return None
        if self.skip and is_layer_skipped(prefix, self.skip, self.packed_modules_mapping):
            return UnquantizedLinearMethod()
        return KudaInt4Linear(self)


@register_quantization_config("kuda_awq")
class KudaAWQConfig(_Config):
    layout = "awq"


@register_quantization_config("kuda_gptq")
class KudaGPTQConfig(_Config):
    layout = "gptq"
