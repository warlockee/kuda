# PyTorch operators

[Installation](build.md) · [Local models](models.md) · [Tests](../tests) · [Kernel measurements](../benchmarks/README.md)

## Runtime

The `kuda` Python package sends device pointers to a small C driver bridge. It uses the active PyTorch CUDA context, the current stream and PyTorch-managed buffers. Images are built ahead of time and loaded once per context. A changed source fingerprint requires a new build. External CUDA graphs must load the required images before capture.

```python
import torch
import kuda

kuda.preload("cuda:0")
```

Preloading is optional outside capture. Individual calls also load modules on demand. Avoid changing the cache while a process is using it. Support is restricted to `sm_70` and `sm_75`. Using arbitrary newer CUDA binaries, reporting a fake architecture or silently changing global dispatch would make validation unreliable.

## Packed projections

```python
import torch
import kuda

with torch.inference_mode():
    w = torch.randn(1024, 3584, device="cuda", dtype=torch.float16) * 0.01
    packed = kuda.quantize(w, bits=6)
    x = torch.randn(2, 3584, device="cuda", dtype=torch.float16)
    y = packed(x)
    table = packed.gather(torch.tensor([10, 12], device=x.device))
    print(y.shape, table.shape, packed.nbytes)
```

Weights have shape `[N, K]` with `K` a multiple of 32. The final dimension of the FP16 activation is `K`. Group size is 32 for native Q4, Q5 and Q8, 16 for Q6. Quantizing an FP16 checkpoint this way uses symmetric groups. For an existing GGUF use the loader directly to preserve its original packing and group coefficients.

| Layout | Bytes per group including metadata | Notes |
| --- | ---: | --- |
| Native Q4 or Q4_0 | 18 per 32 | 4-bit codes and an FP16 scale |
| Native Q5 or Q5_0 | 22 per 32 | 16 low-bit bytes, 4 high-bit bytes and an FP16 scale |
| Native Q6 | 14 per 16 | Two bit planes and an FP16 scale |
| Native Q8 or Q8_0 | 34 per 32 | 8-bit codes and an FP16 scale |
| Compact Q4_K | 144 per 256 | 128 code bytes and 16 bytes of affine metadata |
| Compact Q5_K | 176 per 256 | 160 code bytes and 16 bytes of affine metadata |
| Compact Q6_K | 210 per 256 | 192 code bytes and 18 bytes of signed scales and block metadata |

- In a Q5_0 row, each group keeps the original signed scale and all 32 codes. The kernel unpacks the low nibbles and high bits directly into registers. An odd number of groups can leave the next row aligned to just four bytes. The low plane uses 32-bit loads for this reason. Q5_K keeps an additional high bit per value and the block's original 16-byte scale and minimum payload. Use `kuda.gguf.repack` for these compact blocks. The symmetric `pack_codes` API rejects compact metadata.
- For one to four activation rows, the kernels unpack weights in registers and use FP32 accumulation and warp reduction. Wide single-row Q6_K and Q8 projections can combine four warps. A residual add rounds the projected value to FP16 before adding it.
- For more rows, WMMA consumes FP16 activation and weight tiles. Selected output shapes split the K dimension and merge a bounded FP32 scratch buffer. The packed weight is never materialized as a full FP16 matrix in this path. The separate [Qwen3.5](../benchmarks/QWEN35.md) `adaptive=True` policy can materialize one dense FP16 projection at a time on long prompts.
- `Decoder.load(..., compact=True, fp32_q4=True)` expands compact Q4_K directly into FP32 for narrow dot products. Setting `fp32_q4=False` rounds the expanded weights to FP16 first. These paths can make different decisions near a logit tie. `compact=False` uses expanded metadata for K blocks.
- `kuda.PackedLinear.from_linear(layer, bits=4)` creates a frozen `torch.nn.Module`. It stores payload, scale, optional FP32 bias and format information as module state. Use a matching module format for `load_state_dict`. Move by device only. General dtype conversion can change the meaning of the packed metadata.
- `kuda.rms_norm` optionally returns the rounded residual sum together with the normalized result. `kuda.fused_qkv` combines RMSNorm, low-bit projection, split-half RoPE and cache writes for eligible decode layers. This includes Q5_0 for Q and K with Q8_0 for V. The mixed projection can also run by itself when vLLM manages normalization, RoPE and its KV cache. Qwen3 needs separate per-head Q/K normalization. It groups compatible projections and fuses that normalization with the rotation and cache write. `kuda.swiglu` accepts two FP16 inputs or one concatenated tensor.

## Attention

```python
import torch
import torch.nn.functional as F
import kuda

def tensor(h, s):
    return torch.randn(1, h, s, 64, device="cuda", dtype=torch.float16, requires_grad=True)

q, k, v = tensor(8, 128), tensor(2, 128), tensor(2, 128)
with kuda.sdpa_kernel(strict=True) as mode:
    out = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
out.float().square().mean().backward()
print(mode.counts, q.grad.shape)
```

The FP16 and native BF16 kernels follow the [FlashAttention online-softmax approach](https://arxiv.org/abs/2205.14135). Each kernel streams K/V tiles past a query tile, tracks the softmax maximum and normalization in FP32, and avoids writing a full sequence-by-sequence matrix. Its backward pass recomputes tile probabilities from row statistics. The implementation uses WMMA and works without FlashAttention-2, `cp.async` or a global change to PyTorch.

- `kuda.flash_attention(q, k, v, causal=True, offset=0)` takes FP16 or BF16 `[B,H,S,D]`. Head width `D` can be 32, 64, 80, 96 or 128. Query heads must be an integer multiple of KV heads. With `offset=p`, query `i` may see key indices through `p+i`, inclusive. Use `p=K_len-Q_len` for a prefix cache with `K_len >= Q_len`. First derivatives of Q, K and V are supported.
- Optional `window_size=(left, right)` gives inclusive radii. A side of `-1` is unbounded. Causality restricts the right radius to zero. With noncausal input the window center is `i + K_len - Q_len`. A positive `attention_chunk` restricts this center and the key to the same chunk counted from key zero. A positive `softcap=c` changes the scaled score `s` to `c*tanh(s/c)`. The backward pass differentiates the transform before accumulating Q and K gradients.
- `kuda.decode_attention(q, k, v, position)` takes `[B,H,D]` and two `[B,G,capacity,D]` caches. `position` is an int32 vector on the same GPU giving the last visible index per example. Invalid positions produce zeros. Long or under-occupied workloads can partition by KV length, then merge row statistics. `splits=1` disables this. `kuda.decode_block` verifies up to four candidates. The cache paths are inference only.
- The scoped mode intercepts functional SDPA calls in the current thread. Ask `kuda.backend_for(...)` which path a call selects, or inspect `mode.counts`. Attention masks, dropout, unsupported FP16 widths and incompatible layouts normally delegate to PyTorch. `strict=True` raises if delegation would be required. Eligible BF16 inputs use `bf16_native` on Ampere and Ada. On Volta and Turing they use `bf16_fp32` with FP32 PyTorch attention and BF16 output. Its allocation behavior depends on the underlying PyTorch backend.

### Paged attention and compatibility imports

`kuda.cache_write` scatters matching [tokens, heads, width] keys and values into logical [physical blocks, page size, KV heads, width] tensors. The two views may share a larger interleaved allocation. Slots are unique flat physical indices and -1 skips a padded token. The scheduler must give writers exclusive slots and copy shared prefix pages before modifying them.

`kuda.paged_attention` accepts a query of shape [total tokens, query heads, width], the two caches, a per-request block table, cumulative query offsets and sequence lengths **including the new tokens**. All three index tensors must be int32 on the same GPU. The causal diagonal is aligned to the end of each sequence. `return_lse=True` also returns FP32 row statistics in [tokens, heads] order. Use `validate=False` only with trusted scheduler metadata or after checking a CUDA graph's input invariants. The public defaults synchronize for validation. Cache operations are inference only.

```python
import torch
from kuda import cache_write, paged_attention

k, v = torch.zeros(2, 4, 16, 2, 64, dtype=torch.half, device="cuda")
x = torch.randn(3, 2, 64, device="cuda", dtype=k.dtype)
q = torch.randn(3, 8, 64, device="cuda", dtype=k.dtype)
def ids(values):
    return torch.tensor(values, dtype=torch.int32, device="cuda")

cache_write(x, -x, k, v, ids([48, 49, 16]))
out = paged_attention(q, k, v, ids([[3], [1]]), ids([0, 2, 3]), ids([2, 1]),
                      max_query_len=2)
```

A query bound of up to four selects short decode. Sparse batches with long contexts partition the keys and combine FP32 maxima, denominators and value sums. The schedule depends on capacity, so graph replays can change valid lengths. `splits=1` disables this optimization. A larger bound selects tiled WMMA prefill on Tensor Core paths. The same three score options apply to paged reads. With `cache_leftpad`, the interval of live tokens for request `r` is `[cache_leftpad[r], seq_lens[r])`. The page table still uses physical prefix coordinates. See [vLLM and FlashAttention interfaces](serving.md) for the adapters, unsupported arguments and server setup.

## BF16 compatibility

```python
import torch
import kuda

x = (torch.randn(31, 45, device="cuda") * 2.0**65).bfloat16()
w = (torch.randn(19, 45, device="cuda") * 2.0**-65).bfloat16()
y, tiles = kuda.bf16_linear(x, w, out_dtype=torch.float32, return_stats=True)
torch.testing.assert_close(y, x.float() @ w.float().T, atol=2e-5, rtol=1e-5)
print(tiles.tolist())  # WMMA, FP32 fallback
```

`to_bf16` uses round-to-nearest-even and `from_bf16` widens the stored BF16 bits. The storage tests enumerate all 65,536 codes and probe rounding boundaries, including NaNs and subnormals.

`bf16_linear` selects a power-of-two scale per activation row and output channel across 16 K values. A tile uses FP16 WMMA only when both inputs survive a round trip exactly. The output partials are rescaled in FP32. A rejected tile uses FP32 multiply-add. The two device-side counters are optional. Reading them with `.tolist()` synchronizes the GPU. A lossless input conversion still permits rounding differences in the accumulation. FP32 intermediate overflow, nonfinite input and the final BF16 rounding remain possible.

On Ampere and Ada, eligible BF16 SDPA calls select `bf16_native` and execute KUDA WMMA with FP32 accumulators. The scoped BF16 linear adapter uses PyTorch's native linear operation when all input types match. Explicit `bf16_linear` remains the checked software operator described above. On Volta and Turing, the scoped BF16 SDPA adapter delegates to PyTorch with FP32 inputs and BF16 output.

The explicit `flash_attention` and `paged_attention` calls on these two architectures keep BF16 Q/K/V storage. Each warp widens the bits it reads, accumulates FP32 scores and values, and rounds to nearest even on store. This avoids a second FP32 copy of the cache and a full score matrix. Dense queries use one warp per row. Paged queries use one or more thread blocks per row, including prefill. FP32 still has a finite range. Test the scale and context used by your model. The vLLM plugin continues to require FP16 on these GPUs.

For BF16 linear and last-dimension RMSNorm through PyTorch functions, use `with kuda.bf16_kernel() as mode:` and inspect `mode.counts`. This scope can be nested with `kuda.sdpa_kernel()`. Explicit `bf16_rms_norm` scales the input before squaring to handle large magnitudes. `bf16_swiglu` evaluates its gate in FP32. These operators include first-order gradients. The package does not change `torch.cuda.is_bf16_supported()` or the platform's autocast policy.

### Reusing frozen BF16 projections

`ScaledBF16Linear` checks a whole weight row once and reuses its encoded FP16 values. It stores a signed power-of-two exponent per row, plus the original BF16 values for rows that could not round-trip. Construct it outside a graph. Sizing the exception bank synchronizes the device. This implementation requires a PyTorch build with `torch.mm(..., out_dtype=torch.float32)` for FP16 CUDA inputs.

```python
# Reuse the BF16 inputs from the previous example.
frozen = kuda.ScaledBF16Linear(w, out_dtype=torch.float32)
y, counts = frozen(x, return_stats=True)
print(counts.tolist(), len(frozen.exceptions))  # Encoded / rejected inputs, rejected weights
torch.testing.assert_close(y, x.float() @ w.float().T, atol=2e-5, rtol=1e-5)
```

The input encoder checks each row on the device and adds rejected rows to a queue. A fixed-size repair grid recomputes affected output pairs in FP32. A graph can replay with a different exception count. Bias is added after rescaling. The default output is BF16. Move the module by device only and use `ScaledBF16Linear.from_linear(layer)` with a CUDA layer whose weights already have BF16 dtype. Use `bf16_linear` for gradients or frequent changes to the weights.

This design trades temporary buffers and an up-front conversion for lower per-request cost. Large exponent spreads within many rows can make straight FP32 preferable. The tests cover changing row counts, non-finite values and subnormals. Lossless input encoding does not guarantee identical rounding or cancellation in the product. Measure error on the actual workload. [The BF16 probe](../benchmarks/bfloat.py) includes rows with opposing exponents, sparse exceptions, and an optional real gate matrix with synthetic inputs.

### Adapting a Transformers model

Use a fresh, eval-mode CUDA model with BF16 weights. The operation below replaces standard BF16 `torch.nn.Linear` children in memory. It leaves the checkpoint on disk untouched. It changes the structure of `state_dict` and requires the dense and encoded projections to fit together during conversion. It may also break a tie between embeddings and the output head. Models that read `.weight` directly on a converted layer, call `tie_weights` later, depend on hooks or replace `Linear` with custom classes need a model-specific adapter.

```python
from transformers import AutoModelForCausalLM
from tokenizers import Tokenizer
from kuda.generate import encode
import kuda
import torch

folder = "models/Qwen2.5-0.5B-Instruct"
model = AutoModelForCausalLM.from_pretrained(
    folder, dtype=torch.bfloat16, attn_implementation="sdpa",
    use_safetensors=True, local_files_only=True
).cuda().eval()
tokenizer = Tokenizer.from_file(folder + "/tokenizer.json")
ids = torch.tensor([encode(tokenizer, "What is the capital of France? Reply with one word.")],
                   device="cuda")
kuda.freeze_bf16_linears_(model)
with torch.inference_mode(), kuda.sdpa_kernel(strict=True) as mode:
    response = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=8,
                              do_sample=False, pad_token_id=tokenizer.token_to_id("<|endoftext|>"))
print(tokenizer.decode(response[0, ids.size(1):].tolist(), skip_special_tokens=True), mode.counts)
```

The [model-level test](../benchmarks/bf16_model.py) reports BF16 logit differences from FP32, two greedy answers and forward latency with and without graph replay. The conversion can cost more in eager mode. A single fast projection does not guarantee a faster model.

## Choosing a path

Use native FP16 when its range is sufficient. Use BF16 for storage and range-sensitive operators when needed, and compare against an FP32 reference on representative data. For a fixed local language model, the packed inference path is usually the first one to measure. It reads far fewer bytes per decoded token. Fast SDPA depends on the shape and the PyTorch build. The benchmark tables include PyTorch's default attention as well as its forced math implementation.
