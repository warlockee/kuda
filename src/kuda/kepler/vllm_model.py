"""Experimental single-sequence GGUF model for vLLM's CPU engine.

vLLM owns the queue, sampling and tokenization. Only the KUDA driver adapter
opens CUDA. Model weights and the KV cache stay on the same Kepler device.
"""

from __future__ import annotations

import weakref
from pathlib import Path

import numpy as np
import torch
from vllm import ModelRegistry
from vllm.config import LoadConfig
from vllm.model_executor.model_loader import get_model_loader_cls, register_model_loader
from vllm.model_executor.model_loader.base_loader import BaseModelLoader

from .device import Device
from .model import Model

ARCH = "KudaKeplerForCausalLM"
FORMAT = "kuda-kepler"


def _options(extra):
    if not isinstance(extra, dict) or set(extra) - {"gguf", "ordinal"}:
        raise ValueError("Expected loader options gguf and optional ordinal")
    ordinal = extra.get("ordinal", 0)
    if type(ordinal) is not int or not 0 <= ordinal < 2**31:
        raise ValueError("Expected a nonnegative device ordinal")
    if not isinstance(extra.get("gguf"), str):
        raise TypeError("Provide an absolute local GGUF path in model_loader_extra_config")
    path = Path(extra["gguf"])
    if not path.is_absolute() or path.suffix.lower() != ".gguf" or not path.is_file():
        raise ValueError("Expected an absolute path to an existing local .gguf file")
    return path, ordinal


def _check_engine(cfg):
    model, sched, parallel = cfg.model_config, cfg.scheduler_config, cfg.parallel_config
    if cfg.device_config.device_type != "cpu" or torch.version.cuda is not None:
        raise ValueError("Kepler requires vLLM and PyTorch CPU wheels")
    if parallel.world_size != 1 or parallel.data_parallel_size != 1 or sched.max_num_seqs != 1:
        raise ValueError("Kepler requires one rank and max_num_seqs=1")
    if not model.enforce_eager or model.dtype != torch.float32 or sched.async_scheduling:
        raise ValueError("Use eager FP32 with synchronous scheduling")
    if cfg.cache_config.enable_prefix_caching or sched.enable_chunked_prefill:
        raise ValueError("Disable prefix caching and chunked prefill for the private KV cache")
    if not cfg.cache_config.kv_cache_memory_bytes:
        raise ValueError("Set kv_cache_memory_bytes explicitly to skip CPU warmup")
    if (
        cfg.speculative_config is not None
        or cfg.lora_config is not None
        or model.enable_prompt_embeds
        or model.quantization is not None
        or model.trust_remote_code
    ):
        raise ValueError("Use a local text model without remote code, adapters or speculation")
    if cfg.load_config.load_format != FORMAT:
        raise ValueError(f"Use load_format={FORMAT}")


def _check_config(gguf, config):
    dims = {
        "model_type": gguf.family,
        "hidden_size": gguf.width,
        "intermediate_size": gguf.ffn,
        "num_attention_heads": gguf.heads,
        "num_key_value_heads": gguf.groups,
        "num_hidden_layers": gguf.layers,
        "vocab_size": gguf.vocab,
    }
    for key, expected in dims.items():
        if getattr(config, key, None) != expected:
            raise ValueError(f"GGUF disagrees with local config on {key}")
    head = getattr(config, "head_dim", None) or gguf.width // gguf.heads
    if head != gguf.dim:
        raise ValueError("GGUF disagrees with local config on head_dim")


class KudaKeplerForCausalLM(torch.nn.Module):
    # There are no vLLM attention layers or vLLM-managed KV blocks.
    is_attention_free = True

    def __init__(self, *, vllm_config, prefix=""):
        super().__init__()
        _check_engine(vllm_config)
        self.session = None
        self._cleanup = None

    def attach(self, config, path, ordinal):
        if self.session is not None:
            raise RuntimeError("Weight reloading is unsupported")
        gguf = Model(path)
        _check_config(gguf, config.hf_text_config)
        gguf.required_bytes(config.max_model_len)
        device = Device(ordinal)
        self._cleanup = weakref.finalize(self, device.close)
        try:
            self.session = gguf.session(device, config.max_model_len)
        except BaseException:
            self.close()
            raise

    def close(self):
        self.session = None
        if self._cleanup is not None:
            self._cleanup()

    def _session(self):
        if self.session is None:
            raise RuntimeError("Kepler model is not loaded")
        return self.session

    def embed_input_ids(self, input_ids):
        session = self._session()
        rows = [session.embedding(t) for t in input_ids.reshape(-1).tolist()]
        shape = (*input_ids.shape, session.model.width)
        return torch.from_numpy(np.asarray(rows, dtype=np.float32).reshape(shape))

    def forward(
        self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None, **kwargs
    ):
        session = self._session()
        if inputs_embeds is not None or intermediate_tensors is not None or input_ids is None:
            raise ValueError("Kepler accepts text token IDs only")
        if input_ids.ndim != 1 or input_ids.shape != positions.shape or not input_ids.numel():
            raise ValueError("Expected a single nonempty sequence of text token IDs")
        tokens, pos = input_ids.tolist(), positions.tolist()
        start = pos[0]
        if (
            start not in (0, session.position)
            or pos != list(range(start, start + len(tokens)))
            or start + len(tokens) > session.capacity
            or any(type(t) is not int or not 0 <= t < session.model.vocab for t in tokens)
        ):
            raise ValueError("Invalid token IDs, positions or KV capacity")
        if start == 0:
            session.reset()
        rows = np.empty((len(tokens), session.model.width), dtype=np.float32)
        for i, token in enumerate(tokens):
            rows[i] = session.step_hidden(token)
        return torch.from_numpy(rows)

    def compute_logits(self, hidden_states):
        session = self._session()
        if hidden_states.ndim != 2 or hidden_states.shape[1] != session.model.width:
            raise ValueError("Expected a matrix of final hidden rows")
        logits = np.empty((len(hidden_states), session.model.vocab), dtype=np.float32)
        for i, row in enumerate(hidden_states.detach().numpy()):
            logits[i] = session.project_hidden(row)
        return torch.from_numpy(logits)


class KeplerLoader(BaseModelLoader):
    def download_model(self, model_config):
        _options(self.load_config.model_loader_extra_config)

    def load_weights(self, model, model_config):
        if not isinstance(model, KudaKeplerForCausalLM):
            raise TypeError(f"Use hf_overrides with architectures=[{ARCH!r}]")
        model.attach(model_config, *_options(self.load_config.model_loader_extra_config))


def register():
    try:
        existing = get_model_loader_cls(LoadConfig(load_format=FORMAT))
    except ValueError:
        register_model_loader(FORMAT)(KeplerLoader)
    else:
        if existing is not KeplerLoader:
            raise RuntimeError(f"Another plugin owns {FORMAT}")
    if ARCH not in ModelRegistry.get_supported_archs():
        ModelRegistry.register_model(ARCH, f"{__name__}:{ARCH}")
