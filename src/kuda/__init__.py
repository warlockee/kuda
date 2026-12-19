"""Offline inference kernels with an independent experimental Kepler decoder."""

__version__ = "0.3.0a1"


# Loading the offline build tool should work without torch.
def __getattr__(name):
    from importlib import import_module

    groups = {
        "int4": ["repack_int4"],
        "paged": ["cache_write", "paged_attention"],
        "attention": ["flash_attention", "decode_attention", "decode_block"],
        "quant": ["quantize", "pack_codes", "PackedWeight", "linear"],
        "fusion": ["rms_norm", "swiglu", "rotary_table", "rope_cache", "fused_qkv"],
        "bf16": ["to_bf16", "from_bf16", "bf16_linear", "bf16_swiglu", "bf16_rms_norm"],
        "scaled": ["ScaledBF16Linear", "freeze_bf16_linears_"],
        "sdpa": ["backend_for", "sdpa_kernel", "scaled_dot_product_attention"],
        "nn": ["PackedLinear", "bf16_kernel"],
        "model": ["Decoder", "Session"],
        "qwen35": ["Qwen35"],
        "routing": ["Qwen35Router"],
        "speculative": ["speculative_generate"],
        "speech": ["VitsSession", "wave_gate", "duration_inverse"],
        "whisper": ["WhisperSession"],
        "vision": ["ViTSession"],
        "_dispatch": ["preload"],
    }
    for module, names in groups.items():
        if name in names:
            obj = getattr(import_module(f".{module}", __name__), name)
            globals()[name] = obj
            return obj
    raise AttributeError(name)
