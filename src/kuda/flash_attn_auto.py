"""Opt-in FA3 routing with conservative dispatch to an installed upstream build.

KUDA owns cache plans across the six calls. Only eligible, ordinary dense
prefill can select upstream. Use kuda.flash_attn_3 to force KUDA throughout.
"""

import functools
import hashlib
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path

import torch

from . import flash_attn_3 as _local
from ._arch import NATIVE_BF16
from ._driver import capability
from .flash_attn_3 import (
    flash_attn_combine,
    flash_attn_qkvpacked_func,
    flash_attn_varlen_func,
    flash_attn_with_kvcache,
    get_scheduler_metadata,
)

__all__ = [
    "backend_for",
    "flash_attn_combine",
    "flash_attn_func",
    "flash_attn_qkvpacked_func",
    "flash_attn_varlen_func",
    "flash_attn_with_kvcache",
    "get_scheduler_metadata",
]

# Pinned upstream hopper/flash_attn_interface.py, revision 0d0376354223.
_INTERFACE = "887eb85ea5380707a78cd15dc04169e654f4dee58f9bddab49a2ce71f1680e35"


@functools.lru_cache(maxsize=1)
def _installed():
    # An unrelated FA2 build, a ROCm build or untested interface stays unused.
    spec = find_spec("flash_attn_interface")
    if spec is None or not spec.origin or not Path(spec.origin).is_file():
        return None
    if hashlib.sha256(Path(spec.origin).read_bytes()).hexdigest() != _INTERFACE:
        return None
    if find_spec("flash_attn_3") is None or find_spec("flash_attn_config") is None:
        return None
    flags = import_module("flash_attn_config").CONFIG["build_flags"]
    if flags.get("FLASHATTENTION_DISABLE_SM8x", True):
        return None
    module = import_module("flash_attn_interface")
    if module.flash_attn_3_gpu is not torch.ops.flash_attn_3:
        return None
    return module, flags


def backend_for(
    q,
    k,
    v,
    softmax_scale=None,
    causal=False,
    qv=None,
    q_descale=None,
    k_descale=None,
    v_descale=None,
    window_size=(-1, -1),
    attention_chunk=0,
    softcap=0.0,
    num_splits=1,
    pack_gqa=None,
    deterministic=False,
    sm_margin=0,
    return_attn_probs=False,
):
    """Return 'kuda' or 'upstream' for a dense call. Warm up before capture."""
    if (
        not isinstance(q, torch.Tensor)
        or not q.is_cuda
        or capability(q.device) not in NATIVE_BF16
        or q.dtype not in (torch.float16, torch.bfloat16)
        or any(t is not None for t in (qv, q_descale, k_descale, v_descale, pack_gqa))
        or window_size != (-1, -1)
        or attention_chunk
        or softcap
        or type(num_splits) is not int
        or num_splits != 1
        or deterministic
        or sm_margin
        or type(causal) is not bool
        or type(return_attn_probs) is not bool
        or (
            softmax_scale is not None
            and (type(softmax_scale) not in (int, float) or not abs(softmax_scale) <= 1e10)
        )
    ):
        return "kuda"
    if any(
        not isinstance(t, torch.Tensor)
        or t.device != q.device
        or t.dtype != q.dtype
        or t.is_nested
        or t.layout != torch.strided
        or t.ndim != 4
        or not t.numel()
        or not t.is_contiguous()
        or t.is_neg()
        or t.data_ptr() % 16
        or (torch.is_grad_enabled() and t.requires_grad)
        for t in (q, k, v)
    ):
        return "kuda"
    b, m, h, d = q.shape
    if (
        d not in (64, 96, 128)
        or k.shape != v.shape
        or k.size(0) != b
        or k.size(3) != d
        or not 64 <= m <= k.size(1)
        or h % k.size(2)
        or max(b, h) > 65535
        or max(t.numel() for t in (q, k, v)) >= 2**31
    ):
        return "kuda"
    installed = _installed()
    if installed is None:
        return "kuda"
    _, flags = installed
    if flags.get(f"FLASHATTENTION_DISABLE_HDIM{d}", True):
        return "kuda"
    if q.dtype == torch.float16 and flags.get("FLASHATTENTION_DISABLE_FP16", True):
        return "kuda"
    return "upstream"


@functools.wraps(_local.flash_attn_func)
def flash_attn_func(*args, **kwargs):
    if backend_for(*args, **kwargs) == "upstream":
        # No exception retry. A failed CUDA launch cannot be safely replayed.
        return _installed()[0].flash_attn_func(*args, **kwargs)
    return _local.flash_attn_func(*args, **kwargs)
