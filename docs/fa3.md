# FlashAttention 3 calls on KUDA

[中文](fa3.zh-CN.md) · [Serving](serving.md)

Import `kuda.flash_attn_3` explicitly. Its six public functions follow the positional arguments and defaults of the [pinned Python interface](https://github.com/Dao-AILab/flash-attention/blob/0d0376354223f4be5ce48fb373f44753164431f9/hopper/flash_attn_interface.py). The adapter uses independent CUDA kernels, its own cache metadata and the current PyTorch stream. It leaves installed packages, device capabilities and global dispatch alone. The [Hopper design](https://tridao.me/blog/2024/flash3/) relies on hardware features such as TMA and WGMMA. KUDA does not add those instructions to older cards or provide the upstream binary ABI.

Build before the first call. The commands assume an activated KUDA checkout, the CUDA toolkit and PyTorch for the target device. For Volta or Turing, use a PyTorch build containing the corresponding SM.

```sh
python -m kuda.build --arch native --only attention fa3
python -m pytest -q tests/test_fa3.py tests/test_flash_apis.py tests/test_local_attention.py
```

## Interface and limits

| Entry | Contract |
| --- | --- |
| `flash_attn_func` | BSHD. FP16 and BF16 support first derivatives, including QV. `return_attn_probs=True` returns output and FP32 log-sum-exp (LSE) in BHS order. |
| `flash_attn_qkvpacked_func` | B×S×3×H×D, or concatenate heads and pass `num_heads_q`. K and V have the same head count. |
| `flash_attn_varlen_func` | THD with int32 cumulative offsets on the input device. Optional `seqused_q/k` exclude padded suffixes. Padded outputs and gradients are zero. LSE is H×T. |
| `flash_attn_with_kvcache` | Dense or paged inference, optional packed requests, append, rotary embedding, left padding and read-only prefix sharing. Caller advances lengths. Every written page needs one owner. |
| `flash_attn_combine` | Inference. FP32 normalized partials in split×B×S×H×Dv order and LSE in split×B×S×H order. Output defaults to FP32. Pass `out_dtype` explicitly for FP16 or BF16. LSE is B×S×H. |
| `get_scheduler_metadata` | Returns a device-local, opaque int32 plan for KUDA cache calls. Rebuild when lengths, padding, shape, mask, schedule or device change. Foreign plans are rejected before writes. |

- Q and K share width D, a multiple of 8 in [8, 256]. V uses a multiple of 8 in [8, 512]. Query heads must be divisible by KV heads. Lower-right causal alignment, inclusive windows and chunks intersect. Fully masked rows return zero output and negative infinity LSE.
- QV adds `qv @ v.T` to `q @ k.T` before scaling. The default scale becomes `1 / sqrt(D + Dv)`. Soft-capping follows scaling. V receives gradients from both terms. Deterministic first derivatives use fixed per-row reductions.
- FP8 inference accepts `torch.float8_e4m3fn` Q/K/V with optional FP32 `q_descale`, `k_descale` and `v_descale` tensors of shape `[batch, KV heads]`. The adapter shares each scale across its query group and returns BF16. FP8 storage does not require native FP8 instructions. QV uses FP16 or BF16.
- `num_splits=0` requests a heuristic, `1` a single pass and `2..256` explicit partitions. Each extra partition needs FP32 scratch proportional to query rows times value width. `pack_gqa` selects the row order in the general kernel. `sm_margin` limits grid concurrency without reserving physical SMs.
- Dense calls can replay after warmup in a CUDA graph. Variable-length and checked cache calls read offsets on the host. For scheduler-owned graph capture see [paged attention](serving.md). The vLLM plugin has a separate contract. Dropout, ALiBi and higher-order derivatives are outside this adapter.

## Recompose a split cache result

```python
import torch
from kuda import flash_attn_3 as fa

q = torch.randn(2, 3, 4, 64, device="cuda", dtype=torch.float16)
k = torch.randn(2, 256, 2, 64, device="cuda", dtype=q.dtype)
v = torch.randn(2, 256, 2, 256, device="cuda", dtype=q.dtype)
qv = torch.randn(2, 3, 4, 256, device="cuda", dtype=q.dtype)
lengths = torch.tensor([127, 239], device="cuda", dtype=torch.int32)
opts = {"cache_seqlens": lengths, "num_splits": 3, "causal": True}
plan = fa.get_scheduler_metadata(2, 3, 256, 4, 2, 64, qkv_dtype=q.dtype, headdim_v=256, **opts)
y, lse, parts, stats = fa.flash_attn_with_kvcache(
    q, k, v, qv=qv, scheduler_metadata=plan, return_softmax_lse=True, **opts
)
out, logz = fa.flash_attn_combine(parts.transpose(2, 3), stats.transpose(2, 3), out_dtype=q.dtype)
torch.testing.assert_close(y, out, rtol=0, atol=0)
torch.testing.assert_close(lse, logz.transpose(1, 2), rtol=0, atol=0)
```

A single partition returns `None` for both partial tensors. Packed cache partials have shapes `[splits,H,T,Dv]` and `[splits,H,T]`. Insert a singleton batch dimension before applying the two transposes above. KUDA partitions the visible keys of each row. Compare reconstructed outputs and LSE across implementations, since partition boundaries can differ.

The [tests](../tests/test_fa3.py) use independent CPU FP64 calculations, cover E4M3FN finite encodings, check repeated backward passes and graph replay, and verify cache contents after rejected updates. Compiling for an architecture alone gives no runtime or throughput guarantee.
