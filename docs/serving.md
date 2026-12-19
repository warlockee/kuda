# vLLM serving and FlashAttention interfaces

[简体中文](serving.zh-CN.md) · [Operator contracts](operators.md) · [Serving measurements](../benchmarks/SERVING.md) · [RX 7600 XT · HIP / BF16](rocm-serving.md)

Kepler users can try the [standalone GGUF decoder](kepler.md) or the [vLLM CPU host](kepler-vllm.md). The serving plugin and FlashAttention adapters below require the modern PyTorch stack.

## Choose the runtime

The serving path uses a vLLM V1 general plugin. vLLM schedules requests, owns the block tables and decides which pages are shared. KUDA writes K/V into those pages, runs attention and optionally handles linear projections. The standalone `kuda.generate` path has its own decoder.

| Target | vLLM attention and KV | Status in this checkout |
| --- | --- | --- |
| TITAN V, sm_70 | FP16 | GPU execution, Qwen2.5-7B, vLLM 0.19.1 and 1Cat-vLLM 1.6.1 |
| RTX 2080, sm_75 | FP16 | GPU execution, concurrent chat, streaming and shared prompt tests |
| Ampere, sm_80, sm_86, sm_87 | FP16 and BF16 | Both compilers produced native images. Device validation remains open. The sm_87 build covers device code only. Jetson Linux and ARM host packages are untested. |
| Ada, sm_89 | FP16 and BF16 | [RTX 4090](../benchmarks/ADA.md) ran vLLM 0.35.0 with Qwen2.5-0.5B-Instruct, BF16 safetensors and FP16 activations over mixed GGUF weights. |
| Radeon RX 7600 XT, gfx1102 | FP16 and BF16 | [vLLM 0.35.0 with ROCm](rocm-serving.md), native BF16, Qwen3-8B Q4_K_M and Q6_K, streaming and prefix reuse. Q6_K BF16 remains experimental. |

The pinned engines use the vLLM Python package name. Install each in a separate Linux x86-64 environment. The earlier GPUs used Python 3.12 and PyTorch 2.10 with CUDA 12.8. RTX 4090 used Python 3.12 and PyTorch 2.14.0+cu130 with vLLM 0.35.0. Plugin registration cannot add a missing GPU target to PyTorch, vLLM, Triton or another dependency. Check [upstream requirements](https://docs.vllm.ai/en/stable/getting_started/installation/gpu/) before changing the versions. Avoid mixing the standalone Transformers 4 media environment or a different PyTorch build with engine wheels containing native extensions.

## vLLM 0.35 on Ada

The [upstream GGUF loader](https://docs.vllm.ai/en/v0.35.0/features/quantization/gguf/) lives in the [GGUF plugin](https://github.com/vllm-project/vllm-gguf-plugin). The verified environment used `vllm==0.35.0`, `vllm-gguf-plugin==0.0.5`, `gguf==0.19.0` and `transformers==5.25.1` in a dedicated environment. Install this project with `python -m pip install --no-deps .` there and use the matching `sm_89` cache. Qwen2 uses the engine's Transformers model backend in this configuration. The older engines keep their built-in loader.

Fetch `qwen05b qwen05q4` with [fetch_inputs.py](../examples/fetch_inputs.py). For the BF16 check use `VLLM_PLUGINS=kuda python integration/check_prefix.py models/Qwen2.5-0.5B-Instruct --dtype bfloat16 --memory 0.43`. For the GGUF check use `VLLM_PLUGINS=kuda,gguf python integration/check_server.py models/Qwen2.5-0.5B-Instruct-GGUF/qwen2.5-0.5b-instruct-q4_k_m.gguf --tokenizer models/Qwen2.5-0.5B-Instruct --prefix-cache --memory 0.43`. The original file works directly. The [paired checks](../benchmarks/ada_serving.py) validate KUDA worker traces, cold and cached token IDs and concurrent streaming.

## Replay the TITAN V AWQ check

Use an isolated environment with the official vLLM 0.19.1 wheel, torch 2.10.0+cu128 and the installed KUDA plugin as described below. Build the sm_70 modules in this environment first. Obtain the checkpoint once, then use the local engine offline. This experiment starts no server.

```bash
python examples/fetch_inputs.py qwen7awq
mkdir -p local
CUDA_VISIBLE_DEVICES=0 python benchmarks/awq_demo.py models/Qwen2.5-7B-Instruct-AWQ local/awq.json --answer
```

To test the FA3 paged decoder on TITAN V, add `--fa3` and choose a new output file. The default vLLM child receives no KUDA plugin or FA3 option. The second must report `fa3_decode`, `prefill` and the AWQ projection. A run using the prior decoder fails this check. `--check` validates the structured measurements on a CPU without importing torch or vLLM. The extra answer is outside the timings.

```bash
CUDA_VISIBLE_DEVICES=0 python benchmarks/awq_demo.py models/Qwen2.5-7B-Instruct-AWQ local/awq-fa3.json --fa3 --answer
python -S benchmarks/awq_demo.py --check local/awq-fa3.json --fa3
```

The [launcher](../benchmarks/awq_demo.py) verifies five files by SHA-256 and runs two independent Python processes. The first disables general plugins and lets vLLM read `awq` from the model. Only the specific AWQ rejection for minimum capability 75 versus actual 70 counts. The second enables `VLLM_PLUGINS=kuda`, the KUDA opt-in flags, `attention_backend="CUSTOM"` and `quantization="kuda_awq"`. No preload or capability override is used. Both use FP16, a 256-token context, the same inputs and a decode graph configuration. `--answer` adds an untimed, streamed sample after both timing cases.

Two runs of the earlier KUDA decoder, without `--fa3`, produced **88.37–89.52 tok/s** for one 32-token request and **141.55–141.84 tok/s** aggregate for four staggered requests totaling 78 tokens. Each rate divides output count by the median elapsed time of five trials after two warmups. The timer includes prompt processing. Engine initialization, tokenization and HTTP are outside it. Run `python benchmarks/verify_hybrid.py --suites serving` on a CPU to check the [raw records](../benchmarks/results/targets/qwen35/inference/serving).

**The [separate FA3 recording](../benchmarks/results/awq-fa3) reached 89.51 and 145.75 tok/s.** It used a fresh launch with two warmups and five trials per workload. The controlled [FA3 serving comparison](../benchmarks/FA3.md#vllm) uses two launches per path, seven trials per launch. The small timing differences do not establish a general speedup. The compatibility result depends on the plugin's AWQ projections as well as attention.

With Python 3.10+ and the current checkout, run `python -S benchmarks/replay_awq.py --fa3 --output demo.html`. Open the new file and choose the 24-second edit with music or the 60-second real-time reconstruction. The original clock follows host receipt times. Jump to the warmup sample, the untimed English answer or the measured results. Both modes work offline.

The `--video path/to/KUDA-FA3-60s.mp4` check validates only the original 12 fps recording by size and SHA-256. Use [REPLAY-SHA256SUMS](https://github.com/warlockee/kuda/releases/download/v0.3.0-alpha.1/REPLAY-SHA256SUMS) for the new renders.

This demonstrates one capability check in a pinned version. Other stacks already serve AWQ on Volta. In the [1Cat comparison](../benchmarks/SERVING.md), its original four-request path was faster. The [Qwen3.5 text decoder](../benchmarks/QWEN35.md) uses a separate GGUF path.

### Check the local chat endpoint

In the same pinned environment, run the [HTTP acceptance test](../integration/check_server.py) from the checkout. It starts a loopback-only endpoint, checks the model listing, sends four concurrent chat requests, checks the KUDA worker traces and stops the server. Two requests use JSON and two read server-sent events through the final completion marker.

```bash
VLLM_PLUGINS=kuda CUDA_VISIBLE_DEVICES=0 python integration/check_server.py models/Qwen2.5-7B-Instruct-AWQ --report
VLLM_PLUGINS=kuda CUDA_VISIBLE_DEVICES=0 python integration/check_server.py models/Qwen2.5-7B-Instruct-AWQ --report --prefix-cache
```

The [recorded TITAN V checks](../benchmarks/results/targets/qwen35/http.json) returned Paris in all eight responses. Each process reported paged prefill, paged decode and AWQ projections. The second launch enabled prefix caching with a 32-token chunk budget. These are connectivity and execution checks. They do not establish a cache hit, sustained service capacity, authentication or a latency guarantee.

### FA3 for short paged reads

See the [measured AWQ routes and 8K prefix checks](../benchmarks/FA3.md#vllm) for TITAN V and RTX 4090. Use `python -m integration.check_fa3_prefix models/Qwen2.5-7B-Instruct-AWQ --path fa3` to check that one changed token invalidates the right cache pages.

```sh
python -m kuda.build --arch native --only attention fa3 quant
python -m kuda.serve models/Qwen2.5-7B-Instruct-AWQ --fa3 --trace --prefix-cache
```

The optional `--fa3` switch sets `KUDA_VLLM_FA3=1` in the worker environment. Set that variable before starting an embedded engine. At head width 64 or 128, a scheduled batch with at most four query positions per request uses the grouped FA3 cache kernel. The worker trace prints `paged_fa3_decode executed` on first use. Longer chunks keep the regular KUDA paged path. The scheduler still owns page sharing, lengths and slots. The [standalone decoder's FP8 cache](fa3.md) is a separate option. On TITAN V and RTX 2080 the plugin uses FP16 pages.

When a long temporary directory causes a ZeroMQ IPC path error, set `VLLM_RPC_BASE_PATH` to a short private directory before launching the server. For example, run `export VLLM_RPC_BASE_PATH="$(mktemp -d /tmp/kuda-XXXXXXXX)"` in the serving shell and remove that empty directory after shutdown.

### Share each KV read across seven query heads on Volta

Qwen2.5-7B uses 28 query heads and four KV heads. Each KV head serves seven queries. A separate, opt-in kernel lets one thread block read a slice of a KV head once and update seven FP32 softmax states. The standard kernels stay available for other shapes.

With the vLLM 0.19.1 environment and the pinned AWQ weights, run these commands on a TITAN V. Build the extra image in the same `KUDA_CACHE` as the base images.

```sh
python -m kuda.build --compiler nvcc --arch 70 --only attention fa3 quant fa3_gqa7
KUDA_VLLM_FA3_GQA7=1 python -m kuda.serve models/Qwen2.5-7B-Instruct-AWQ \
  --fa3 --prefix-cache --trace --context 8192 --chunk 512 --port 8017 --name kuda-awq
```

Set the environment variable before importing KUDA in an embedded worker. It is read once to keep CUDA graphs stable. The opt-in worker preloads the extra image on `sm_70`. A missing image raises an error before writing any cache entries. Restart without that variable to use the standard FA3 path. Omit `--fa3` as well for the original KUDA paged reader.

The specialization requires FP16, 28 query heads, four KV heads, width 128, 16-token pages and a page table covering 2,048 to 8,192 positions. It handles one query position per request in batches of one to four, full causal attention and no score cap. The graph uses the table capacity, so an early decode step can see a shorter actual sequence. With 80 SMs the split counts are 40, 20, 13 and 10 respectively. The scheduler still owns block sharing and slot writes. Direct FA3 calls, prefill, explicit split counts and other devices retain their usual dispatch.

## Try a local model

Start at the repository root with GCC and a CUDA 12.9 toolkit on `PATH`. See [build instructions](build.md) for the compiler options. Use a supported GPU index in `CUDA_VISIBLE_DEVICES`. The model fetch step connects to Hugging Face. Existing local checkpoints work offline.

```bash
python3.12 -m venv ~/venvs/kuda-vllm
source ~/venvs/kuda-vllm/bin/activate
python -m pip install 'vllm==0.19.1' 'transformers==5.5.4' 'gguf==0.19.0' pytest
python -m pip install --no-deps .
export CUDA_VISIBLE_DEVICES=0
python -m kuda.build --compiler nvcc --arch native
python -m kuda.doctor
python examples/fetch_inputs.py qwen05b
python -m kuda.serve models/Qwen2.5-0.5B-Instruct --memory 0.60 --trace
```

Open a second terminal on the same host. Add `"stream":true` to the JSON body for server-sent events.

```bash
curl -sS --noproxy '*' http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"kuda","messages":[{"role":"user","content":"What is the capital of France?"}],"temperature":0,"max_tokens":16}'
```

The wrapper binds to loopback, uses offline model loading, names the model `kuda` and selects the `CUSTOM` attention backend. It starts no background service. Stop it with Ctrl+C. By default it schedules up to four sequences with 2,048 tokens per sequence, up to 512 scheduled tokens per step and an 80% GPU memory budget. It captures CUDA graphs for uniform single-token decode, using eager mode for mixed batches and prefill. Useful flags include `--dry-run` to print the command, `--eager` to disable capture, `--prefix-cache` for repeated prompts, `--chunk 32` to force smaller prefill chunks and `--context` to set a model-specific bound. The trace includes graph capture. Check actual answers too.

For the alternative engine, create another clean environment and install PyTorch 2.10.0, torchvision 0.25.0 and torchaudio 2.10.0 from the [cu128 index](https://download.pytorch.org/whl/cu128). Install the matching [1Cat-vLLM 1.6.1 release wheel](https://github.com/1CatAI/1Cat-vLLM/releases/tag/v1.6.1), `transformers==5.27.1`, `gguf==0.19.0` and pytest. The tested `1cat_vllm-1.6.1+cu128-cp312-cp312-linux_x86_64.whl` has SHA-256 `ce17a40c620246912aabbce92dd018ce70fb99dbfb408ac8c7f8acc3260bac5e`. Repeat the KUDA installation and validation above in that environment.

## Quantized serving

```bash
python examples/fetch_inputs.py qwen7awq qwen7gptq
python -m kuda.serve models/Qwen2.5-7B-Instruct-AWQ --trace
# Alternatively
python -m kuda.serve models/Qwen2.5-7B-Instruct-GPTQ-Int4 --trace
```

For a compatible local Hugging Face directory, the launcher detects `quantization_config.quant_method` and enables `kuda_awq` or `kuda_gptq`. Both use FP16 activations and an initial GPU repack. Supported layouts include four-bit AWQ GEMM with explicit zero points and GPTQ v1/v2 with contiguous groups of 32 or a multiple, including a full row. The adapters reject act-order GPTQ, AWQ GEMV, selective GPTQ block layouts, quantized INT4 output heads and tensor-parallel shards. The 7B tests used the two [pinned checkpoints](../examples/fetch_inputs.py). The 7B FP16 weight file alone exceeds a 12 GB card's capacity.

For a dense Qwen2/2.5 GGUF, use the matching local Hugging Face tokenizer directory. Some conversion tools pad tensor ranks with trailing singleton dimensions. The helper writes a separate file, checks the payload and refuses to overwrite a destination. Keep disk space for both copies.

```bash
python -m kuda.normalize_gguf original.gguf normalized.gguf
python -m kuda.serve normalized.gguf --tokenizer models/Qwen2.5-7B-Instruct \
  --gguf-projections --trace
```

Omit `--gguf-projections` to retain the engine's GGUF projection methods. With this flag, the launcher reads the architecture from GGUF and chooses `KudaQwen2ForCausalLM` or `KudaQwen3ForCausalLM`. It packs Q4_0, Q4_K, Q5_0, Q6_K and Q8_0 matrices after the loader resolves fused Q/K/V and gate/up shards. This path requires the corresponding GGUF support in the engine. Other GGUF model families should use [the standalone decoder](models.md) where supported.

### Selecting the projection path

In the [TITAN V measurements](../benchmarks/SERVING.md), upstream vLLM benefited from `--gguf-projections` for Q4. Keep KUDA projections enabled for upstream AWQ on sm_70, where the engine's AWQ method refuses to load. With 1Cat and several overlapping requests, omit `--gguf-projections` for Q4 or add `--engine-projections` for AWQ. For 1Cat GPTQ, use the launcher's KUDA projections. Recheck with your context length and traffic pattern.

## Embed the plugin

The entry point is dormant by default. Install the package, set `KUDA_VLLM=1` **before importing vLLM** and pass `attention_backend="CUSTOM"` to `LLM`. If `VLLM_PLUGINS` is set it must include `kuda`. Registration refuses to replace a different plugin using `CUSTOM`. For AWQ/GPTQ also set `KUDA_VLLM_INT4=1` and pass `quantization="kuda_awq"` or `"kuda_gptq"`. For the alternative GGUF methods set `KUDA_VLLM_GGUF=1` and pass `hf_overrides={"architectures":["KudaQwen2ForCausalLM"]}`. The [engine benchmark](../benchmarks/vllm_decode.py) is a complete example.

- One GPU, causal decoder self-attention, head widths 32/64/80/96/128, page size a multiple of 16 and matching Q/K/V and KV cache dtype.
- The engine supplies independent per-request lengths, cumulative query offsets, physical slots and block tables. A skipped slot is -1. Every updated slot must be exclusively writable. Shared prefix pages are read-only until the scheduler makes a private copy.
- For sparse, short decode batches and long contexts, multiple blocks can process disjoint parts of the history. A second kernel merges FP32 softmax statistics and value sums. The decision uses capacity so the captured graph can replay as valid lengths change.
- The decoder window includes the current token. The plugin converts a window of `N` tokens to `(N - 1, 0)`. It accepts `logits_soft_cap`. The scheduler can release pages before the earliest needed key, retaining logical indices in the table.
- ALiBi, cascade attention, FP8 cache, context parallelism and non-causal encoder/cross attention are outside the plugin's supported set. Check [the backend](../src/kuda/vllm_backend.py) before trying additional models.

## Validate on the intended machine

Run the optional checks from a fresh shell in the chosen serving environment without globally enabling `KUDA_VLLM`. The prefix test compares every generated token against separate cold requests and verifies vLLM's cached token counts. The HTTP test starts a loopback server, makes four concurrent ordinary and streaming requests, checks kernel traces and stops the process.

```bash
KUDA_TEST_CUDA=1 python -m pytest -q integration/test_vllm.py
python integration/check_prefix.py models/Qwen2.5-0.5B-Instruct --memory 0.60
python integration/check_server.py models/Qwen2.5-0.5B-Instruct --memory 0.60
```

For an Ampere GPU, additionally run the following checks. `--require ampere` fails when no matching GPU is visible. BF16 serving is intended for compatible unquantized checkpoints. INT4 paths continue to use FP16 activations.

```bash
python -m kuda.doctor --require ampere
python integration/check_prefix.py models/Qwen2.5-0.5B-Instruct --dtype bfloat16
python integration/check_server.py models/Qwen2.5-0.5B-Instruct --dtype bfloat16
```

## FlashAttention-style Python calls

Import the adapters explicitly. They use KUDA on supported shapes. They leave upstream imports and PyTorch's global backend selection unchanged. The [upstream FA3 implementation](https://github.com/Dao-AILab/flash-attention#flashattention-3-beta-release) uses Hopper hardware features. The [FA3 guide](fa3.md) describes the six public signatures, hardware differences and KUDA-specific scheduler.

```python
import torch
from kuda import flash_attn as fa2
from kuda import flash_attn_3 as fa3

# [batch, tokens, heads, width] here. KUDA's direct SDPA API uses [B,H,S,D].
q = torch.randn(2, 17, 8, 64, device="cuda", dtype=torch.half, requires_grad=True)
k, v = torch.randn(2, 2, 29, 2, 64, device="cuda", dtype=q.dtype)
a = fa2.flash_attn_func(q, k, v, causal=True)
b, lse = fa3.flash_attn_func(q, k, v, causal=True, return_attn_probs=True)
torch.testing.assert_close(a, b)
b.float().square().mean().backward()
print(b.shape, lse.shape, q.grad.norm())
```

| Operation | Adapter behavior |
| --- | --- |
| Dense, GQA and MQA | KV heads divide query heads. Causal alignment is bottom-right. Leading fully masked rows produce zeros. Supports first derivatives. |
| Packed | Both modules have `flash_attn_qkvpacked_func`. FA2 also has KV-packed and packed variable-length forms. |
| Score options | Both adapters accept `window_size` and `softcap`. FA3 also accepts `attention_chunk`. The mask is the intersection of the requested limits. |
| Variable length | `flash_attn_varlen_func` uses int32 cumulative offsets. The compatibility path can read metadata on the host and iterate over sequences. Use the paged scheduler for continuous batching. |
| Cache | `flash_attn_with_kvcache` reads or appends K/V, optionally with rotary embeddings. Pass `block_table` to FA2 or `page_table` to FA3 for paged layouts. The caller updates lengths and must provide private write pages. Inference only. |
| Diagnostics | With `return_attn_probs=True`, dense FA2 returns `(out, lse, None)` and FA3 returns `(out, lse)`. Cache `return_softmax_lse=True` yields `(out, lse)` and `(out, lse, partials, partial_lse)` respectively. Both partials are `None` for a single partition. No dense probability matrix is produced. |

To attend to the most recent 128 keys in the same 512-token chunk, use `fa3.flash_attn_func(q, k, v, causal=True, window_size=(127, 0), attention_chunk=512, softcap=30.0)`. The cap maps each scaled score `s` to `30*tanh(s/30)`. An empty row has zero output and negative infinity LSE.

- In FA3 variable-length calls, `seqused_q` and `seqused_k` give the active prefix of each segment. KUDA fills padded outputs and gradients with zeros and padded LSE with negative infinity. Metadata uses int32 on the input device.
- In cache calls, `cache_leftpad` specifies the start of each prefix. `cache_seqlens` is its absolute end before appending. FA3 accepts packed requests via `cu_seqlens_q` and `cu_seqlens_k_new`. Optional `rotary_seqlens` changes the rotary index independently of the write position.
- For cache calls `num_splits=0` chooses a schedule and `1` disables splits. FA2 accepts 2 to 32 for up to four queries per request. FA3 accepts explicit counts through 256 and exposes normalized partials when requested.
- Volta and Turing support BF16 storage with [FP32 arithmetic in registers](operators.md#bf16-compatibility) through the explicit adapters. The vLLM plugin requires FP16 on those GPUs. Ampere and Ada have native BF16 dense and paged attention.
- The [FA3 adapter](fa3.md) supports FP8 storage, QV, deterministic first derivatives, unequal key and value widths and its own scheduler metadata. Dropout and ALiBi are unsupported. See the [window, cache and gradient tests](../tests/test_local_attention.py) and [API tests](../tests/test_flash_apis.py) for the exact supported calls and error cases.
