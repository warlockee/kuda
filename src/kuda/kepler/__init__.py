"""Opt-in CUDA 10.2/11.8 inference for Kepler, independent of PyTorch."""

TARGETS = (30, 32, 35, 37)
BLOCK = 128
# Native little-endian GGUF block geometry: code, elements, bytes.
FORMATS = {
    "F32": (0, 1, 4),
    "F16": (1, 1, 2),
    "BF16": (30, 1, 2),
    "Q4_0": (2, 32, 18),
    "Q8_0": (8, 32, 34),
    "Q4_K": (12, 256, 144),
    "Q6_K": (14, 256, 210),
}

# Driver ABI in declaration order. p = CUdeviceptr, i = int, f = float.
SIGNATURES = {
    "kp_bf16": "ppi",
    "kp_gather": "ppiii",
    "kp_gemv": "ppppiiii",
    "kp_rms": "pppiif",
    "kp_swiglu": "ppi",
    "kp_rope": "pppppiiiifi",
    "kp_attention": "ppppppiiiiiiif",
}
WARP_ROWS = {"kp_gemv", "kp_rms", "kp_attention"}
