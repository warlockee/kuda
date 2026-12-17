"""Explicit registration for the vLLM V1 engine and spawned GPU workers."""

import os

GGUF_CLASSES = {"qwen2": "KudaQwen2ForCausalLM", "qwen3": "KudaQwen3ForCausalLM"}


def gguf_model_class(path):
    """Use the embedded architecture regardless of the local file name."""
    from ._index import ModelReader

    try:
        reader = ModelReader(str(path))
        model = reader.fields["general.architecture"].contents()
        return GGUF_CLASSES[model]
    except (KeyError, ValueError, IndexError) as error:
        raise ValueError("Expected a dense Qwen2/2.5 or Qwen3 GGUF") from error


def register():
    """vLLM general plugin entry point. Remains inert unless opted in."""
    if os.environ.get("KUDA_KEPLER_VLLM") == "1":
        if os.environ.get("KUDA_VLLM") == "1":
            raise RuntimeError("Select either the Kepler or the modern CUDA vLLM plugin")
        from .kepler.vllm_model import register as register_kepler

        register_kepler()
        return
    if os.environ.get("KUDA_VLLM") != "1":
        return
    from vllm.v1.attention.backends.registry import AttentionBackendEnum, register_backend

    if os.environ.get("KUDA_VLLM_INT4") == "1":
        from importlib import import_module

        import_module("kuda.vllm_int4")
    if os.environ.get("KUDA_VLLM_GGUF") == "1":
        from vllm import ModelRegistry

        for name in GGUF_CLASSES.values():
            if name not in ModelRegistry.get_supported_archs():
                ModelRegistry.register_model(name, "kuda.vllm_gguf:" + name)
    slot = AttentionBackendEnum.CUSTOM
    path = "kuda.vllm_backend.KudaBackend"
    if slot.is_overridden():
        if slot.get_path() != path:
            raise RuntimeError("CUSTOM attention backend is already registered by another plugin")
        return
    register_backend(slot, path)
