# FlashAttention 3 calls on KUDA

[中文](fa3.zh-CN.md) · [Serving](serving.md) · [Measurements and reference replay](../benchmarks/FA3.md) · [RX 7600 XT · HIP / BF16](rocm-serving.md)

Import `kuda.flash_attn_3` explicitly. Its six public functions follow the positional arguments and defaults of the [pinned Python interface](https://github.com/Dao-AILab/flash-attention/blob/0d0376354223f4be5ce48fb373f44753164431f9/hopper/flash_attn_interface.py). The adapter uses independent CUDA or HIP kernels, its own cache metadata and the current PyTorch stream. It leaves installed packages, device capabilities and global dispatch alone. The [Hopper design](https://tridao.me/blog/2024/flash3/) relies on hardware features such as TMA and WGMMA. KUDA does not add those instructions to older cards or provide the upstream binary ABI.

On **Radeon RX 7600 XT**, build the wave32 image with `python -m kuda.rocm build --serving`, run `python -m kuda.rocm check --serving` and follow the [ROCm replay instructions](rocm-serving.md#verify-the-public-api). Use a separate cache for each backend.

### NVIDIA build

Build before the first call. The commands assume an activated KUDA checkout, the CUDA toolkit and PyTorch for the target device. For Volta or Turing, use a PyTorch build containing the corresponding SM.

```sh
python -m kuda.build --arch native --only attention fa3
python -m pytest -q tests/test_fa3.py tests/test_flash_apis.py tests/test_local_attention.py
```

For a [model-free device check](../benchmarks/FA3-REPRODUCE.md#check-another-gpu-without-a-model), run `python benchmarks/fa3_replay.py check my-run.json` with one GPU visible and NumPy installed. Summarize all 40 cases on any CPU with `python -S benchmarks/verify_fa3.py --run my-run.json`. The JSON is independent of the published measurements. Use a new filename each time.

## Selecting an implementation

`kuda.flash_attn_3` always uses KUDA. For ordinary FP16 prefill, KUDA tiles the sequence and prefetches K/V in registers while processing the current tile. FP16 matrix products accumulate in FP32. The width 64 and 128 kernels specialize the single-pass case. E4M3FN tiles expand to FP16 on the device. The separate 64+256 and 64+512 FP16 kernels share scores across four warps and support QV. These paths maintain online softmax state without allocating the full score matrix. BF16 and ordinary training still use the existing attention kernels where applicable.

To allow an installed upstream implementation on Ampere or Ada, use the opt-in module below. Warm up first and keep the environment fixed for the life of the process.

```python
from kuda import flash_attn_auto as fa

print(fa.backend_for(q, k, v, causal=True))
y = fa.flash_attn_func(q, k, v, causal=True)
```

The automatic route checks the Python interface hash and build flags of an installed [reference build](../benchmarks/build_fa3_reference.py). Upstream is eligible only for contiguous, aligned, ordinary FP16/BF16 dense inference with D=64, 96 or 128, at least 64 query tokens, at least as many keys as queries and one split. Advanced masks, KV state, QV, FP8, training and the other five entry points stay with KUDA. This is a capability policy. Measure on your shapes before choosing a backend. A broken extension or a failed launch surfaces its error without retrying.

After a full build, `python -m kuda.doctor --full` checks QV, FP8 and split recomposition. The [replay tool](../benchmarks/fa3_replay.py) also checks against CPU FP64 and can replay reference tensors from another device.

## Try it in a model

Build the full kernel set for the model commands. Use local weights and a matching tokenizer. Remove `--fa3` for the previous KUDA path with the same model.

```sh
python -m kuda.build --arch native
model=models/Qwen3-8B-GGUF/Qwen3-8B-Q4_K_M.gguf
python -m kuda.generate "$model" --tokenizer models/Qwen3-8B --fa3
python -m kuda.console "$model" --tokenizer models/Qwen3-8B --fa3
python examples/router.py "$model" --tokenizer models/Qwen3-8B/tokenizer.json --semantic --fa3
python -m kuda.media asr models/whisper-small data/jfk.flac --fa3
```

`Decoder.session(fa3=True)` selects FA3 for prompt attention on both single and split devices. It preserves quantization, single-token decode and speculative verification. `WhisperSession(..., fa3=True)` and `SpeechToText(..., fa3=True)` change the encoder. A scoped `kuda.sdpa_kernel(fa3=True)` reports `kuda_fa3` in `mode.counts` for eligible FP16 inference. Rectangular causal SDPA keeps PyTorch's upper-left mask. Qwen3.5 retains its separate hybrid attention implementation.

### Checking a Transformers model

After installing the media dependencies, run the [local example](../examples/fa3_transformers.py) with one visible GPU and an unpadded FP16 chat model. It calls the model's own `generate()` twice, once with standard SDPA and once inside `kuda.sdpa_kernel(fa3=True, strict=True)`. The example checks that every expected attention call ran through KUDA FA3. It reports both sequences and compares logits only up to the first differing decision.

```sh
python examples/fetch_inputs.py qwen3small
python examples/fa3_transformers.py models/Qwen3-0.6B
```

### Choosing a KV cache

```sh
python -m kuda.generate "$model" --tokenizer models/Qwen3-8B --fa3-kv fp16
python -m kuda.console "$model" --tokenizer models/Qwen3-8B --capacity 8192 --fa3-kv fp8
python -m kuda.console "$model" --tokenizer models/Qwen3-8B --capacity 8192 --fa3-kv fp16 --fa3-kv-splits 32
```

`Decoder.session(fa3_kv="fp16")` also selects FA3 prompt attention. It uses grouped cache reads in one-token decode and short speculative verification. Use equal-length batches of 1 to 4 and head width 64 or 128. Positions live on the GPU, including during CUDA graph replay and in each half of a layer split. An ordinary `--fa3` still changes only prefill.

`fa3_kv="fp8"` halves the persistent KV bytes. This is a lossy option for the standalone decoder. Prompt attention uses uncompressed FP16 values while each layer writes E4M3FN K/V to the cache. Short reads also pack the query. Conversion clips to ±448 and uses unit scales. The grouped kernel reduces in FP32 and its BF16 result returns to the FP16 model. Weights, temporary tensors and runtime memory remain separate. Check generation quality for the intended workload before using it.

For [vLLM](serving.md), `kuda.serve --fa3` instead selects grouped reads from scheduler-owned pages. The engine keeps its own KV precision.

With `--fa3-kv`, `--fa3-kv-splits N` or `model.session(8192, fa3_kv="fp16", fa3_kv_splits=N)` sets the number of partitions for decode and short cache verification. The setting applies to both devices in a layer split. Zero keeps the shape-based default. One disables splitting. Values through 256 are allowed, including more partitions than active tokens. Each partition stores FP32 results for a final reduction. More partitions can increase parallel work, merge time and scratch space, and change floating-point rounding. Set this when creating the session. Changing the active length does not change the selected count.

To compare counts for the Qwen3-8B layout, run `python benchmarks/fa3_splits.py splits.json` with a single visible GPU. This tests grouped reads with 32 query heads, 8 KV heads and width 128. Compare end-to-end decode separately on real inputs. Kernel timing alone cannot predict whole-model throughput.

See the [paired decoder measurements](../benchmarks/FA3.md#choosing-a-split-count) for the same 8,192-slot Qwen3-8B sessions on TITAN V. The independent 8,128-token FP16 sweep selected 20 splits for KVCC and 30 for NVCC. On RTX 4090 the isolated read benchmark favored 32 at that length. The default stays automatic.

### Long documents

```sh
python -m kuda.generate "$model" --tokenizer models/Qwen3-8B \
  --prompt-file request.txt --prefill-chunk-size 1024 --fa3-kv fp8 --max-new-tokens 32
```

Include the question in the UTF-8 file. The total budget includes the chat template and generated tokens. Check the checkpoint's context limit. `--raw` omits the chat template. The console accepts `--prefill-chunk-size` and reserves the requested `--capacity` up front.

In Python, try `model.session(8192, fa3_kv="fp8", prefill_chunk_size=1024)`. Each layer projects a chunk, rotates at the original positions and attends to all preceding keys. The decoder reuses the prompt embedding buffer and one layer of FP16 prompt K/V. Only the subsequent short reads see the compressed cache. This reduces projection and feed-forward workspace. Memory still grows with context, and full causal attention still has quadratic compute cost.

Prompts longer than the selected chunk size use eager prefill, including on a two-device split. Each stage retains its separate decode and verification graphs. Short prompts keep the configured prefill behavior. Changing matrix sizes or tile boundaries may change rounding. A [retrieval check](../benchmarks/fa3_context.py) places the entire question after prefill to exercise reads from the resident cache.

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
- Dense calls and ordinary read-only dense KV queries with a fixed integer `cache_seqlens` can replay in a CUDA graph after warmup. Capture with the default row mapping and no metadata or padding. A changed length needs recapture. Variable lengths, appends and checked mappings read offsets on the host. For scheduler-owned graph capture see [paged attention](serving.md). The vLLM plugin has a separate contract. Dropout, ALiBi and higher-order derivatives are outside this adapter.

## Cache performance

For up to four query positions and equal 64- or 128-channel heads, the grouped kernel reads each K/V stripe once for up to four query heads. Eight warps reduce their online softmax states in shared memory. The host bridge issues the read and split merge on the current stream together. On a dense read with a fixed prefix and default indexing, the kernel derives offsets without allocating metadata tensors. The fast path supports FP16, BF16 and aligned E4M3FN storage. Misaligned FP8, QV, explicit scheduling constraints or other widths can use the general kernel. An explicit split count still takes priority.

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
