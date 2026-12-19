"""Small inference engine for Qwen2/2.5/3 and conventional split-half Llama blocks.

Model weights are immutable. Each Session owns a KV cache and optional CUDA graph.
"""

import json
import math
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from ._replay import Replay
from .attention import (
    DIMS,
    _decode_tile,
    _fa3_prefill,
    decode_attention,
    decode_block,
    flash_attention,
)
from .fusion import fused_qkv, rms_norm, rope_cache, rotary_table, swiglu
from .gguf import Weights
from .int4 import checkpoint_format, repack_int4
from .quant import MIXED_QKV, PackedWeight, _linear_add, _mixed_qkv, concatenate, quantize


@dataclass(frozen=True)
class Config:
    width: int
    intermediate: int
    layers: int
    heads: int
    kv_heads: int
    eps: float
    theta: float
    max_length: int
    head_dim: int | None = None
    family: str = "qwen2"

    @property
    def attn_width(self):
        return self.heads * self.dim

    @property
    def dim(self):
        return self.width // self.heads if self.head_dim is None else self.head_dim

    def __post_init__(self):
        if (
            min(
                self.width,
                self.intermediate,
                self.layers,
                self.heads,
                self.kv_heads,
                self.max_length,
            )
            < 1
            or (self.head_dim is None and self.width % self.heads)
            or self.heads % self.kv_heads
            or self.dim not in DIMS
            or not 0 < self.eps < 1
            or not math.isfinite(self.theta)
            or self.theta <= 0
        ):
            raise ValueError(f"Unsupported decoder geometry: {self}")


def _split_half(w, heads):
    # GGUF Llama stores adjacent rotary pairs. KUDA and HF rotate the
    # first half against the second. Only reorder output rows, including
    # their integer codes, group parameters and biases.
    def restore(t):
        return t.reshape(heads, -1, 2, *t.shape[1:]).transpose(1, 2).reshape_as(t).contiguous()

    if isinstance(w, PackedWeight):
        return PackedWeight(restore(w.codes), restore(w.scales), w.format, w.k, w.fp32_q4)
    return restore(w)


def _project(x, w, bias=None):
    if isinstance(w, PackedWeight):
        return w(x, bias)
    return F.linear(x, w, None if bias is None else bias.to(dtype=x.dtype))


def _join(parts):
    if all(isinstance(p, torch.Tensor) for p in parts):
        return torch.cat(parts, dim=0)
    if all(isinstance(p, PackedWeight) for p in parts) and len({p.format for p in parts}) == 1:
        return concatenate(*parts)
    return None


def _weight_shape(w):
    return (w.n, w.k) if isinstance(w, PackedWeight) else tuple(w.shape)


@dataclass
class Block:
    norm: torch.Tensor
    qkv: tuple
    bias: torch.Tensor | None
    output: object
    post_norm: torch.Tensor
    gate_up: object
    down: object
    can_fuse: bool
    qk_norm: tuple | None = None

    def project(self, x, *, grouped=False):
        if len(self.qkv) == 1:
            return _project(x, self.qkv[0], self.bias)
        if (
            grouped
            and x.numel() <= 4 * x.size(-1)
            and len(self.qkv) == 3
            and all(isinstance(w, PackedWeight) for w in self.qkv)
            and tuple(w.gemv_format for w in self.qkv) in MIXED_QKV
        ):
            return _mixed_qkv(x, self.qkv, self.bias)
        biases = (
            (None,) * 3
            if self.bias is None
            else self.bias.split([_weight_shape(w)[0] for w in self.qkv])
        )
        return torch.cat([_project(x, w, b) for w, b in zip(self.qkv, biases)], dim=-1)


class _HF:
    """Local safetensors only, one mapped tensor at a time. No remote code."""

    def __init__(self, path, device, bits):
        from safetensors import safe_open

        self.open = safe_open
        self.path = Path(path)
        cfg = json.loads((self.path / "config.json").read_text())
        family = cfg["model_type"]
        if (
            family not in ("qwen2", "qwen3", "llama")
            or cfg.get("rope_scaling")
            or cfg.get("use_sliding_window")
            or cfg.get("sliding_window")
            and family == "llama"
        ):
            raise ValueError(
                "Only dense Qwen2/2.5/3 or unscaled, non-sliding Llama checkpoints are supported"
            )
        self.cfg = Config(
            cfg["hidden_size"],
            cfg["intermediate_size"],
            cfg["num_hidden_layers"],
            cfg["num_attention_heads"],
            cfg.get("num_key_value_heads", cfg["num_attention_heads"]),
            cfg["rms_norm_eps"],
            cfg.get("rope_theta", 10000.0),
            cfg["max_position_embeddings"],
            cfg.get("head_dim"),
            family,
        )
        if (
            cfg.get("head_dim", self.cfg.dim) != self.cfg.dim
            or cfg.get("hidden_act", "silu") != "silu"
            or cfg.get("mlp_bias")
        ):
            raise ValueError("Unsupported attention width or activation")
        quant = cfg.get("quantization_config")
        self.int4 = checkpoint_format(quant) if quant else None
        if self.int4:
            if bits is not None:
                raise ValueError("Do not requantize a packed INT4 model")
            self.group = quant.get("group_size", quant.get("q_group_size"))
        self.bits = bits
        self.device = device
        self.index = {}
        for f in sorted(self.path.glob("*.safetensors")):
            with self.open(str(f), framework="pt", device="cpu") as stream:
                names = stream.keys()
                for name in names:
                    if name in self.index:
                        raise ValueError(f"Duplicate weight {name}")
                    self.index[name] = f
        if not self.index:
            raise FileNotFoundError(f"No safetensors in {self.path}")

    def __contains__(self, key):
        name = self.map(key)
        return name in self.index or (
            self.int4 is not None
            and name.endswith(".weight")
            and name.removesuffix("weight") + "qweight" in self.index
        )

    @staticmethod
    def map(key):
        names = {
            "token_embd.weight": "model.embed_tokens.weight",
            "output.weight": "lm_head.weight",
            "output_norm.weight": "model.norm.weight",
        }
        if key in names:
            return names[key]
        _, i, layer, kind = key.split(".")
        mapped = {
            "attn_q": "self_attn.q_proj",
            "attn_k": "self_attn.k_proj",
            "attn_v": "self_attn.v_proj",
            "attn_q_norm": "self_attn.q_norm",
            "attn_k_norm": "self_attn.k_norm",
            "attn_output": "self_attn.o_proj",
            "ffn_gate": "mlp.gate_proj",
            "ffn_up": "mlp.up_proj",
            "ffn_down": "mlp.down_proj",
            "attn_norm": "input_layernorm",
            "ffn_norm": "post_attention_layernorm",
        }[layer]
        return f"model.layers.{i}.{mapped}.{kind}"

    def __getitem__(self, key):
        name = self.map(key)
        if self.int4 and name not in self.index and name.endswith(".weight"):
            prefix = name.removesuffix("weight")

            def fetch(suffix):
                item = prefix + suffix
                with self.open(str(self.index[item]), framework="pt", device="cpu") as stream:
                    return stream.get_tensor(item).to(self.device)

            return repack_int4(
                fetch("qweight"),
                fetch("qzeros"),
                fetch("scales"),
                layout=self.int4,
                group_size=self.group,
                g_idx=fetch("g_idx") if prefix + "g_idx" in self.index else None,
            )
        with self.open(str(self.index[name]), framework="pt", device="cpu") as stream:
            t = stream.get_tensor(name)
            if t.ndim == 1:
                return t.to(device=self.device, dtype=torch.float32)
            if self.bits and t.shape[1] % 32 == 0:
                return quantize(t.to(self.device), self.bits)
            return t.to(device=self.device, dtype=torch.float16)


class Decoder:
    """In-memory GGUF or local safetensors model. Optional two-device layer split."""

    @classmethod
    @torch.inference_mode()
    def load(cls, path, *, device="cuda", bits=None, compact=True, fp32_q4=True, split=None):
        """Load a checkpoint, optionally placing layers from a cut onward on a second GPU.

        split=(first_layer_on_secondary, "cuda:1") leaves embedding and head on device.
        fp32_q4 expands compact Q4_K weights directly in FP32 during narrow projections.
        """
        if bits not in (None, 4, 5, 6, 8):
            raise ValueError("Use bits=None, 4, 5, 6, or 8")
        if torch.version.hip and (split is not None or Path(path).is_dir()):
            raise NotImplementedError("Use one GPU and a local GGUF file for KUDA HIP")
        device = torch.device(device)
        if device.type != "cuda":
            raise ValueError("The KUDA decoder requires CUDA")
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        permuted = False
        if Path(path).is_dir():
            source = _HF(path, device, bits)
            cfg = source.cfg
        else:
            if bits is not None:
                raise ValueError(
                    "Use the GGUF's original quantization. bits only applies to safetensors."
                )
            source = Weights(path, device, compact=compact, fp32_q4=fp32_q4)
            family = source.field("general.architecture")
            if family not in ("qwen2", "qwen3", "llama"):
                raise ValueError(f"Unsupported decoder {family}")
            permuted = family == "llama"

            def field(k, default=None):
                return source.field(f"{family}.{k}", default)

            if field("rope.scaling.type", "none") not in ("none", "") or field(
                "attention.sliding_window", 0
            ):
                raise ValueError("Unsupported GGUF RoPE scaling or sliding window")
            cfg = Config(
                int(field("embedding_length")),
                int(field("feed_forward_length")),
                int(field("block_count")),
                int(field("attention.head_count")),
                int(field("attention.head_count_kv", field("attention.head_count"))),
                float(field("attention.layer_norm_rms_epsilon", 1e-6)),
                float(field("rope.freq_base", 10000.0)),
                int(field("context_length")),
                int(
                    field(
                        "attention.key_length",
                        int(field("embedding_length")) // int(field("attention.head_count")),
                    )
                ),
                family,
            )
            if (
                field("rope.dimension_count", cfg.dim) != cfg.dim
                or "rope_freqs.weight" in source
                or field("attention.value_length", cfg.dim) != cfg.dim
            ):
                raise ValueError("Unsupported partial or rescaled GGUF rotary encoding")
        if split is not None:
            cut, other = split
            other = torch.device(other)
            if (
                not isinstance(cut, int)
                or not 0 < cut < cfg.layers
                or other.type != "cuda"
                or other.index is None
                or other == device
                or other.index >= torch.cuda.device_count()
            ):
                raise ValueError("Expected a valid layer cut and a second explicit CUDA device")
            split = (cut, other)
        return cls(source, cfg, device, permuted=permuted, split=split)

    def __init__(self, source, cfg, device, *, permuted=False, split=None):
        self.split = split
        self.cfg = cfg
        self.device = device
        self.blocks = []
        self.embedding = source["token_embd.weight"]
        if isinstance(self.embedding, torch.Tensor):
            self.embedding = self.embedding.half()
        self.head = self.embedding
        if "output.weight" in source:
            self.head = source["output.weight"]
        if isinstance(self.head, torch.Tensor):
            self.head = self.head.half()
        self.vocab, width = _weight_shape(self.embedding)
        if width != cfg.width or _weight_shape(self.head) != (self.vocab, cfg.width):
            raise ValueError("Unexpected embedding or head shape")
        self.final_norm = source["output_norm.weight"].float()
        for i in range(cfg.layers):
            if split is not None and i == split[0]:
                # Load directly on the destination. Never build the complete
                # model on the first GPU before slicing it.
                source.device = split[1]
            p = f"blk.{i}."

            def mat(name, p=p):
                value = source[p + name + ".weight"]
                if isinstance(value, torch.Tensor):
                    return value.half()
                return value

            def norm(name, p=p):
                return source[p + name + ".weight"].float()

            qkv = tuple(mat(x) for x in ("attn_q", "attn_k", "attn_v"))
            kv = cfg.kv_heads * cfg.dim
            if [_weight_shape(w) for w in qkv] != [
                (cfg.attn_width, width),
                (kv, width),
                (kv, width),
            ]:
                raise ValueError("Expected grouped-query split projections")
            if permuted:
                qkv = (_split_half(qkv[0], cfg.heads), _split_half(qkv[1], cfg.kv_heads), qkv[2])
            bias = None
            if p + "attn_q.bias" in source:
                qa, ka, va = [
                    source[p + x + ".bias"].float() for x in ("attn_q", "attn_k", "attn_v")
                ]
                if permuted:
                    qa, ka = _split_half(qa, cfg.heads), _split_half(ka, cfg.kv_heads)
                bias = torch.cat((qa, ka, va))
            qk_norm = None
            if cfg.family == "qwen3":
                qk_norm = (norm("attn_q_norm"), norm("attn_k_norm"))
                if any(t.shape != (cfg.dim,) for t in qk_norm):
                    raise ValueError("Unexpected per-head Q/K scales")
            if qk_norm and all(isinstance(t, PackedWeight) for t in qkv):
                joined = _join(qkv)
                if joined is not None:
                    qkv = (joined,)
            if all(isinstance(t, torch.Tensor) for t in qkv):
                qkv = (_join(qkv),)
            can_fuse = False
            if len(qkv) == 3 and all(isinstance(t, PackedWeight) for t in qkv):
                a, b, c = [t.format for t in qkv]
                can_fuse = (
                    a == b
                    and a != 52  # Q5_K has no fused QKV specialization
                    and (a == c or (a, c) in ((41, 61), (42, 62), (5, 8)))
                    and width < 8192
                )
            gate, up = mat("ffn_gate"), mat("ffn_up")
            if any(_weight_shape(w) != (cfg.intermediate, width) for w in (gate, up)):
                raise ValueError("Incompatible gate or up projection")
            gu = _join((gate, up))
            if gu is None:
                gu = (gate, up)
            del gate, up
            block = Block(
                norm("attn_norm"),
                qkv,
                bias,
                mat("attn_output"),
                norm("ffn_norm"),
                gu,
                mat("ffn_down"),
                can_fuse and qk_norm is None,
                qk_norm,
            )
            if (
                _weight_shape(block.output) != (width, cfg.attn_width)
                or _weight_shape(block.down) != (width, cfg.intermediate)
                or any(t.shape != (width,) for t in (self.final_norm, block.norm, block.post_norm))
            ):
                raise ValueError(f"Incompatible layer {i} weights")
            self.blocks.append(block)

    def session(
        self,
        capacity=512,
        batch=1,
        *,
        graph=True,
        fused=True,
        prefill_graph=False,
        fa3=False,
        fa3_kv=None,
        fa3_kv_splits=0,
        prefill_chunk_size=None,
    ):
        """Set fa3=True for KUDA FA3 prompt attention only.

        An explicit fa3_kv="fp16" or "fp8" also selects grouped reads for decode
        and verification, including FA3 prefill. FP8 storage is lossy.
        fa3_kv_splits sets the number of cache partitions for those reads.
        Zero uses the existing shape-based plan. Larger values use more
        FP32 workspace and can change the reduction order.
        With prefill_chunk_size, longer prompts run eagerly in layer-local
        chunks. Decode graph capture and short prompts are unaffected.
        """
        cls = Session
        if self.split is not None:
            from .split import SplitSession

            cls = SplitSession
        return cls(
            self,
            capacity,
            batch,
            graph=graph,
            fused=fused,
            prefill_graph=prefill_graph,
            fa3=fa3,
            fa3_kv=fa3_kv,
            fa3_kv_splits=fa3_kv_splits,
            prefill_chunk_size=prefill_chunk_size,
        )

    def embed(self, tokens):
        if isinstance(self.embedding, PackedWeight):
            return self.embedding.gather(tokens)
        valid = (tokens >= 0) & (tokens < self.vocab)
        return F.embedding(tokens.clamp(0, self.vocab - 1), self.embedding) * valid.unsqueeze(-1)


class Session:
    """Fixed-capacity cache for equal-length prompts. A session is not thread-safe."""

    @torch.inference_mode()
    def __init__(
        self,
        model,
        capacity,
        batch,
        *,
        graph,
        fused,
        prefill_graph=False,
        fa3=False,
        fa3_kv=None,
        fa3_kv_splits=0,
        prefill_chunk_size=None,
    ):
        self.model = model
        cfg = model.cfg
        if not 0 < capacity <= cfg.max_length or not 1 <= batch <= 4:
            raise ValueError("Batch must be 1..4 and capacity within the checkpoint limit")
        if prefill_chunk_size is not None and (
            type(prefill_chunk_size) is not int or prefill_chunk_size < 1
        ):
            raise ValueError("prefill_chunk_size must be a positive integer")
        self.prefill_chunk_size = prefill_chunk_size
        if torch.version.hip and (prefill_chunk_size or 0) > 256:
            raise ValueError("Use up to 256 prompt tokens per HIP chunk")
        if torch.version.hip and (fa3 or fa3_kv is not None):
            self.prefill_chunk_size = prefill_chunk_size or 128
        self._fa3_step = None
        if type(fa3_kv_splits) is not int or not 0 <= fa3_kv_splits <= 256:
            raise ValueError("fa3_kv_splits must be an integer from 0 through 256")
        if fa3_kv_splits and fa3_kv is None:
            raise ValueError("fa3_kv_splits requires fa3_kv='fp16' or 'fp8'")
        self.fa3_kv_splits = fa3_kv_splits
        if fa3_kv is not None:
            if fa3_kv not in ("fp16", "fp8") or cfg.dim not in (64, 128):
                raise ValueError("Use fa3_kv='fp16' or 'fp8' with head width 64 or 128")
            if cfg.kv_heads * capacity * cfg.dim >= 2**31 or cfg.heads > 65535:
                raise ValueError("FA3 decoder cache stride or head count is too large")
            from ._fa3_decode import DecodeStep

            self._fa3_step = DecodeStep
        self.device = model.device
        self.capacity = capacity
        self.batch = batch
        self.cache = torch.empty(
            (cfg.layers, 2, batch, cfg.kv_heads, capacity, cfg.dim),
            device=self.device,
            dtype=torch.float8_e4m3fn if fa3_kv == "fp8" else torch.float16,
        )
        self.cs = rotary_table(capacity, cfg.dim, cfg.theta, self.device)
        self.position = torch.zeros((batch,), device=self.device, dtype=torch.int32)
        self.token = torch.zeros((batch,), device=self.device, dtype=torch.int32)
        self.fused = fused
        self._attention = _fa3_prefill if fa3 or fa3_kv is not None else flash_attention
        self.use_graph = graph
        self.graph = None
        self.prefill_graph = Replay(prefill_graph)
        self.extend_graph = Replay(graph)
        self.length = 0

    def _blocks(self, x, prompt, verify=False):
        cfg = self.model.cfg
        m = x.size(1) if prompt or verify else 1
        step = self._fa3_step(self, m, prompt) if self._fa3_step else None
        cs, position = (step.cs, step.position) if step else (self.cs, self.position)
        for layer, cache in zip(self.model.blocks, self.cache):
            k, v = step.scratch if step and step.scratch is not None else cache
            if prompt or verify:
                packed = layer.project(rms_norm(x, layer.norm, cfg.eps), grouped=self.fused)
                q = rope_cache(
                    packed,
                    cs,
                    k,
                    v,
                    position if verify else None,
                    qk_norm=layer.qk_norm,
                    eps=cfg.eps,
                )
            elif self.fused and layer.can_fuse:
                q = fused_qkv(x, layer.norm, layer.qkv, layer.bias, cs, position, k, v, cfg.eps)
            else:
                packed = layer.project(rms_norm(x, layer.norm, cfg.eps), grouped=self.fused)
                q = rope_cache(packed, cs, k, v, position, qk_norm=layer.qk_norm, eps=cfg.eps)
            if step:
                step.write(cache)
            if prompt:
                a = self._attention(q, k[:, :, :m], v[:, :, :m], causal=True)
            elif step:
                a = step.read(q, cache)
            elif verify and torch.version.hip:
                a = _decode_tile(q, k, v, position, 256)
            elif verify:
                a = decode_block(q, k, v, position)
            else:
                a = decode_attention(q, k, v, position)
            if prompt or verify:
                a = a.transpose(1, 2).reshape(self.batch, m, cfg.attn_width)
            else:
                a = a.reshape(self.batch, cfg.attn_width)
            x = self._feed_forward(layer, x, a, single=not (prompt or verify))
        return x

    def _feed_forward(self, layer, x, a, *, single):
        ff, x = rms_norm(_project(a, layer.output), layer.post_norm, self.model.cfg.eps, residual=x)
        if isinstance(layer.gate_up, tuple):
            y = swiglu(*[_project(ff, w) for w in layer.gate_up])
        else:
            y = swiglu(_project(ff, layer.gate_up))
        if (
            self.fused
            and single
            and self.batch == 1
            and isinstance(layer.down, PackedWeight)
            and layer.down.gemv_format in (5, 42, 43, 44, 62, 8)
        ):
            return _linear_add(y, layer.down, x)
        return x + _project(y, layer.down)

    def _chunked_blocks(self, x):
        """Update a private prompt embedding buffer a layer at a time.

        Only the active layer needs full-precision prompt K/V. Every query can
        still see the complete causal prefix. Packed values in the persistent
        FP8 cache are only consumed after the last prompt layer.
        """
        from ._chunked import PromptChunks

        cfg = self.model.cfg
        n, size = x.size(1), self.prefill_chunk_size
        attend = PromptChunks(self, n)
        for layer, cache in zip(self.model.blocks, self.cache):
            for start in range(0, n, size):
                end = min(start + size, n)
                dst = x[:, start:end]
                residual = dst.contiguous()
                packed = layer.project(rms_norm(residual, layer.norm, cfg.eps), grouped=self.fused)
                a = attend(packed, layer, cache, start, end)
                a = a.transpose(1, 2).reshape(self.batch, end - start, cfg.attn_width)
                dst.copy_(self._feed_forward(layer, residual, a, single=False))
        return x

    def _chunked_prompt(self, ids):
        x = self._chunked_blocks(self.model.embed(ids))
        return self._finish(x[:, -1].contiguous())

    def _finish(self, x):
        return _project(rms_norm(x, self.model.final_norm, self.model.cfg.eps), self.model.head)

    def _layers(self, x, prompt, verify=False):
        x = self._blocks(x, prompt, verify)
        return self._finish(x[:, -1].contiguous() if prompt else x)

    def _prompt(self, ids):
        return self._layers(self.model.embed(ids), True)

    def _hip_prompt(self, ids):
        # Reuse the online causal reader for each tile. The intermediate
        # logits of earlier tiles are not needed.
        self.position.zero_()
        for group in ids.split(self.prefill_chunk_size or 128, dim=1):
            x = self._blocks(self.model.embed(group), False, verify=True)
            self.position.add_(group.size(1))
        return self._finish(x[:, -1].contiguous())

    @torch.inference_mode()
    def prefill(self, tokens):
        if (
            tokens.ndim != 2
            or tokens.shape[0] != self.batch
            or not 0 < tokens.size(1) <= self.capacity
        ):
            raise ValueError("Provide a nonempty [batch,prompt] tensor within capacity")
        if tokens.dtype not in (torch.int32, torch.int64):
            raise ValueError("Integer prompt required")
        if tokens.numel() > 65535:
            raise ValueError("Prompt exceeds the embedding launch limit")
        self.length = 0
        ids = tokens.to(self.device)
        if torch.version.hip and self._attention is not _fa3_prefill:
            result = self.prefill_graph(self._hip_prompt, ids)
            self.length = ids.size(1)
            return result.clone() if self.prefill_graph.enabled else result
        self.position.fill_(tokens.shape[1])
        if self.prefill_chunk_size and tokens.size(1) > self.prefill_chunk_size:
            result = self._chunked_prompt(ids)
        else:
            result = self.prefill_graph(self._prompt, ids)
            if self.prefill_graph.enabled:
                result = result.clone()
        self.length = tokens.size(1)
        return result

    def _verify(self, ids):
        return self._layers(self.model.embed(ids), False, verify=True)

    @torch.inference_mode()
    def extend(self, tokens):
        """Consume [batch,1..4] tokens and return all next-token logits."""
        if (
            tokens.ndim != 2
            or tokens.size(0) != self.batch
            or not 1 <= tokens.size(1) <= 4
            or tokens.dtype not in (torch.int32, torch.int64)
            or not self.length
            or self.length + tokens.size(1) > self.capacity
        ):
            raise ValueError("Prefill first and provide a block of 1..4 tokens within capacity")
        out = self.extend_graph(self._verify, tokens.to(device=self.device, dtype=torch.int32))
        self.length += tokens.size(1)
        self.position.add_(tokens.size(1))
        return out.clone() if self.extend_graph.enabled else out

    @torch.inference_mode()
    def rewind(self, length):
        """Discard tentative tokens. Unused cache entries remain inaccessible."""
        if not isinstance(length, int) or not 0 < length <= self.length:
            raise ValueError("Can only rewind to a populated, nonempty prefix")
        self.position.fill_(length)
        self.length = length

    def _decode(self):
        return self._layers(self.model.embed(self.token), False)

    def _capture(self):
        # No advancement during warmup or capture. The first replay writes
        # the same cache slot, then step() advances the position exactly once.
        with torch.cuda.device(self.device):
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(2):
                    self._decode()
            stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                self._output = self._decode()
            self.graph = graph

    @torch.inference_mode()
    def step(self, ids, *, copy=True):
        """Consume one token per sequence. copy=False returns reusable graph storage."""
        if not 0 < self.length < self.capacity:
            raise ValueError("Call prefill first or start a new prompt when the cache is full")
        if ids.shape != (self.batch,) or ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("Expected [batch] token ids")
        self.token.copy_(ids)
        if self.use_graph:
            if self.graph is None:
                self._capture()
            self.graph.replay()
            logits = self._output.clone() if copy else self._output
        else:
            logits = self._decode()
        self.position.add_(1)
        self.length += 1
        return logits

    @torch.inference_mode()
    def generate(self, tokens, max_new_tokens, stop=()):
        """Greedy decoding. stop applies to a single sequence only."""
        if max_new_tokens < 1 or tokens.size(-1) + max_new_tokens - 1 > self.capacity:
            raise ValueError("Generation does not fit this cache")
        if stop and self.batch != 1:
            raise ValueError("Use equal-length batched decoding or a single sequence with stop ids")
        if not tokens.numel() or tokens.dtype not in (torch.int32, torch.int64):
            raise ValueError("Expected a nonempty integer prompt")
        if not ((tokens >= 0) & (tokens < self.model.vocab)).all().item():
            raise ValueError("Token outside the embedding vocabulary")
        logits = self.prefill(tokens)
        result = []
        for i in range(max_new_tokens):
            nxt = logits.argmax(-1)
            result.append(nxt)
            if (stop and nxt.item() in stop) or i + 1 == max_new_tokens:
                break
            logits = self.step(nxt, copy=False)
        return torch.stack(result, dim=1)
