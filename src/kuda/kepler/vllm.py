"""Build local configuration for the optional vLLM CPU host."""

from pathlib import Path


def engine_args(config, gguf, *, capacity=512, ordinal=0):
    """Set KUDA_KEPLER_VLLM=1 and TRITON_DEFAULT_BACKEND=cpu before importing vLLM."""
    path = Path(config).resolve(strict=True)
    weights = Path(gguf).resolve(strict=True)
    if not (path / "config.json").is_file() or not weights.is_file():
        raise ValueError("Expected a local HF config directory and GGUF file")
    if weights.suffix.lower() != ".gguf" or type(ordinal) is not int or not 0 <= ordinal < 2**31:
        raise ValueError("Expected a GGUF file and nonnegative device ordinal")
    if type(capacity) is not int or not 2 <= capacity <= 1 << 24:
        raise ValueError("Invalid Kepler sequence capacity")
    return {
        "model": str(path),
        "tokenizer": str(path),
        "hf_overrides": {"architectures": ["KudaKeplerForCausalLM"]},
        "load_format": "kuda-kepler",
        "model_loader_extra_config": {"gguf": str(weights), "ordinal": ordinal},
        "dtype": "float32",
        "enforce_eager": True,
        "max_num_seqs": 1,
        "max_model_len": capacity,
        "max_num_batched_tokens": capacity,
        "enable_prefix_caching": False,
        "enable_chunked_prefill": False,
        "kv_cache_memory_bytes": 64 * 1024**2,
        "async_scheduling": False,
        "disable_log_stats": True,
        "trust_remote_code": False,
        "generation_config": "vllm",
    }
