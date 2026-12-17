"""Explicit registration for the vLLM V1 engine and spawned GPU workers."""

import os


def register():
    """vLLM general plugin entry point. Remains inert unless opted in."""
    if os.environ.get("KUDA_VLLM") != "1":
        return
    from vllm.v1.attention.backends.registry import AttentionBackendEnum, register_backend

    if os.environ.get("KUDA_VLLM_INT4") == "1":
        from importlib import import_module

        import_module("kuda.vllm_int4")
    slot = AttentionBackendEnum.CUSTOM
    path = "kuda.vllm_backend.KudaBackend"
    if slot.is_overridden():
        if slot.get_path() != path:
            raise RuntimeError("CUSTOM attention backend is already registered by another plugin")
        return
    register_backend(slot, path)
