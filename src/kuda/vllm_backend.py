"""Opt-in vLLM V1 decoder backend. The engine owns slots and schedules requests."""

import os

import torch
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionImpl,
    AttentionMetadataBuilder,
    AttentionType,
    MultipleOf,
)

from ._arch import NATIVE_BF16, SUPPORTED
from ._dispatch import preload
from .attention import DIMS, _score_rule
from .paged import _scheduled_attention


class KudaBackend(AttentionBackend):
    accept_output_buffer = True
    forward_includes_kv_cache_update = True

    @staticmethod
    def get_name():
        return "CUSTOM"

    @staticmethod
    def get_impl_cls():
        return KudaImpl

    @staticmethod
    def get_builder_cls():
        return KudaBuilder

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None):
        return [MultipleOf(16)]

    @staticmethod
    def get_kv_cache_shape(num_blocks, block_size, num_kv_heads, head_size, cache_dtype_str="auto"):
        return (num_blocks, 2, block_size, num_kv_heads, head_size)

    @staticmethod
    def get_kv_cache_stride_order(include_num_layers_dimension=False):
        return (1, 0, 2, 3, 4, 5) if include_num_layers_dimension else (0, 1, 2, 3, 4)

    @classmethod
    def get_supported_head_sizes(cls):
        return list(DIMS)

    @classmethod
    def supports_compute_capability(cls, capability):
        if torch.version.hip:
            # vLLM reduces several RDNA 3 variants to (11, 0). Check the
            # actual target in the worker too, before touching any KV page.
            from vllm.platforms import rocm

            return (capability.major, capability.minor) == (11, 0) and getattr(
                rocm, "_GCN_ARCH", ""
            ).split(":")[0] == "gfx1102"
        return capability.major * 10 + capability.minor in SUPPORTED

    @classmethod
    def supports_sliding_window(cls):
        return True

    @classmethod
    def supports_combination(cls, head_size, dtype, kv_cache_dtype, *options, **kwargs):
        # Some engine versions add flags before the final device argument.
        cap = kwargs.get("device_capability", options[-1] if options else None)
        if (
            not torch.version.hip
            and dtype == torch.bfloat16
            and (cap is None or cap.major * 10 + cap.minor not in NATIVE_BF16)
        ):
            return "Use FP16 pages on Volta and Turing"
        expected = "bfloat16" if dtype == torch.bfloat16 else "float16"
        if kv_cache_dtype not in (None, "auto", expected):
            return "KV cache precision must match the query precision"
        return None


class KudaBuilder(AttentionMetadataBuilder):
    # Uniform single-token replay has static query bounds. Mixed eager batches
    # still use independent per-request query lengths and prefix offsets.
    _cudagraph_support = AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE

    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)

    def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        meta = common_attn_metadata
        if common_prefix_len or meta.causal is not True:
            raise NotImplementedError("KUDA requires full, causal decoder block tables")
        return meta


_traced = set()


class KudaImpl(AttentionImpl):
    def __init__(
        self,
        num_heads,
        head_size,
        scale,
        num_kv_heads=None,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype="auto",
        logits_soft_cap=None,
        attn_type=AttentionType.DECODER,
        kv_sharing_target_layer_name=None,
        **kwargs,
    ):
        if (
            attn_type != AttentionType.DECODER
            or head_size not in DIMS
            or alibi_slopes is not None
            or kv_sharing_target_layer_name is not None
            or kv_cache_dtype not in ("auto", "float16", "bfloat16")
            or kwargs
        ):
            raise NotImplementedError(
                f"Unsupported KUDA decoder configuration, extra keys {list(kwargs)}"
            )
        if self.total_cp_world_size != 1:
            raise NotImplementedError(
                "Context parallelism requires distributed attention reduction"
            )
        # vLLM includes the current token in the causal window length.
        if sliding_window is not None and (type(sliding_window) is not int or sliding_window <= 0):
            raise ValueError("sliding_window must be a positive token count")
        self.sliding_window = (-1, -1) if sliding_window is None else (sliding_window - 1, 0)
        self.logits_soft_cap = 0.0 if logits_soft_cap is None else logits_soft_cap
        _score_rule(self.sliding_window, 0, self.logits_soft_cap, True)
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = scale
        self.num_kv_heads = num_heads if num_kv_heads is None else num_kv_heads
        self.kv_cache_dtype = kv_cache_dtype
        self.attn_type = attn_type
        self.kv_sharing_target_layer_name = kv_sharing_target_layer_name
        self.trace = os.environ.get("KUDA_VLLM_TRACE") == "1"
        self.fa3 = os.environ.get("KUDA_VLLM_FA3") == "1" and head_size in (64, 128)
        self.short_decode = (
            bool(torch.version.hip) and os.environ.get("KUDA_VLLM_SHORT_DECODE") == "1"
        )
        self._fa3_device = None

    def forward(
        self,
        layer,
        query,
        key,
        value,
        kv_cache,
        attn_metadata,
        output=None,
        output_scale=None,
        output_block_scale=None,
    ):
        if output_scale is not None or output_block_scale is not None:
            raise NotImplementedError("Quantized attention output is unsupported")
        if output is None:
            output = torch.empty_like(query)
        if attn_metadata is None:
            return output.zero_()
        meta = attn_metadata
        if kv_cache.ndim == 5 and kv_cache.size(1) == 2:
            k, v = kv_cache.unbind(1)
        elif kv_cache.ndim == 4 and kv_cache.size(-1) == 2 * self.head_size:
            # Unified per-layer KV format [blocks, groups, page size, 2D].
            k, v = kv_cache.transpose(1, 2).chunk(2, dim=-1)
        else:
            raise ValueError(f"Unexpected KV layout {tuple(kv_cache.shape)}")
        n = meta.num_actual_tokens
        if not n:
            return output.zero_()
        slots = meta.slot_mapping[:n]
        b = meta.num_reqs
        if (torch.version.hip or self.fa3) and query.device != self._fa3_device:
            # Validate the target and image before writing a shared page.
            preload(query.device, ("fa3",) if torch.version.hip else ("attention", "fa3"))
            self._fa3_device = query.device
        use_fa3 = self.fa3 and meta.max_query_len <= 4
        target = output[:n]
        result = _scheduled_attention(
            query[:n],
            key[: len(slots)],
            value[: len(slots)],
            k,
            v,
            slots,
            meta.block_table_tensor[:b],
            meta.query_start_loc[: b + 1],
            meta.seq_lens[:b],
            meta.max_query_len,
            self.scale,
            window_size=self.sliding_window,
            softcap=self.logits_soft_cap,
            fa3=use_fa3,
            short_decode=self.short_decode,
            output=target,
        )
        if self.trace:
            if result is target and "hip_fa3_short" not in _traced:
                _traced.add("hip_fa3_short")
                print("KUDA paged_hip_fa3_short executed", flush=True)
            tag = "decode" if meta.max_query_len <= 4 else "prefill"
            if torch.version.hip:
                tag = "hip_fa3_" + tag
            elif use_fa3:
                tag = "fa3_decode"
            if tag not in _traced:
                _traced.add(tag)
                print(
                    f"KUDA paged_{tag} executed, heads={self.num_heads}, width={self.head_size}, requests={b}, tokens={n}",
                    flush=True,
                )
        if result is not target:
            target.copy_(result)
        return output
