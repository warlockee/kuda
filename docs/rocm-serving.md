# Serving on the Radeon RX 7600 XT

[简体中文](rocm-serving.zh-CN.md) · [Standalone GGUF](rocm.md) · [Offline validator](../benchmarks/verify_rocm_serving.py)

## Device and scope

The tested machine exposes one 16 GB RX 7600 XT to Ubuntu 24.04 under WSL2. PyTorch identifies it as `gfx1102`, wave32. Check [AMD's WSL compatibility matrix](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/compatibility/compatibilityrad/wsl/wsl_compatibility.html) before choosing a production system. The result here is for this board and software combination.

KUDA implements the [FA3 Python interface](../benchmarks/FA3.md) with HIP kernels. [Upstream FlashAttention-3](https://github.com/Dao-AILab/flash-attention#flashattention-3-beta-release) targets Hopper. The Radeon implementation uses [RDNA 3 WMMA instructions](https://gpuopen.com/learn/wmma_on_rdna3/) for FP16 and BF16, FP32 dot products and online normalization, and a transposed value tile in local memory. Two lanes share the even and odd keys of each query. The kernel reads both dense inputs and vLLM page tables. No Hopper binary or CUDA driver shim is loaded on this path.

* Widths 64 and 128 with matching value width use the tiled path for at least 16 queries and a single partition, without QV, left padding or an SM margin. General shapes, FP8 storage, partitions, backward and graph-safe short cache reads have separate HIP paths. FP8 is a storage option. Accumulation uses FP32.
* `kuda.bf16_linear` accepts BF16 operands and returns BF16 or FP32. Use `return_stats=True` to count native and fallback tiles. The optional `kuda.bf16_kernel()` mode preserves native PyTorch dense linear calls with matching BF16 bias. It also integrates KUDA RMSNorm and mixed-bias projections. The frozen scaled-weight API remains available for portability.
* The vLLM plugin owns attention and optionally packed GGUF projections. vLLM owns scheduling, tokenization, memory allocation and dense GEMM. KV pages use the query precision. Both measured GGUF models support FP16 or BF16 activations. FP16 is the recommended default. The command-line server binds only to loopback.

## Operator checks

From the repository root, start with ROCm PyTorch, `amdclang++` and `libamdhip64.so` in a private environment. Keep the real architecture visible and use a private cache. Select the optional images explicitly.

~~~bash
export PYTHONPATH="$PWD/src:$PWD"
export KUDA_ROCM_CACHE="${XDG_CACHE_HOME:-$HOME/.cache}/kuda-rocm"
python -m kuda.rocm build --serving
python -m kuda.rocm check --serving
# Also needed for the standalone decoder or GGUF projections
python -m kuda.rocm build
python -m kuda.rocm check --gguf
~~~

The serving check compares dense attention, log-sum-exp, Q/K/V gradients, shuffled physical cache pages and split decode against FP64 CPU references. It includes a projection with exponents outside FP16 range. A mismatch exits nonzero. The standalone, serving, packed BF16 and short-decode image sets each have their own source key. See the model setup below for the two optional builds.

## Reproduce the text-only vLLM build

Use a fresh private working directory outside the checkout. The tested runtime had Python 3.12, ROCm SDK 10.2.0, PyTorch 2.15.0+rocm10.2.0 and Triton 3.9.0+git0a6e13e6.rocm10.2.0. The following recipe assumes the current Python is already in an isolated ROCm environment with that stack. It creates a second environment that can import the original site packages. Keep this separate from the standalone tokenizers 0.22.x environment. A dedicated existing ROCm venv with the required packages can skip the environment creation.

~~~bash
umask 077
work=$(mktemp -d)
export ROCM_HOME=/opt/rocm
base=$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
python -m venv "$work/venv"
source "$work/venv/bin/activate"
site=$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
printf '%s\n' "$base" "$ROCM_HOME/share/amd_smi" > "$site/rocm-base.pth"
export XDG_CACHE_HOME="$work/cache" KUDA_ROCM_CACHE="$work/cache/hip"
export MAX_JOBS=2 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/src:$PWD"
bash deploy/rocm_engine.sh fetch "$work"
src="$work/packages/vllm-0.35.0"
python -m pip install --only-binary=:all: --no-deps \
  --index-url https://stable.repo.amd.com/rocm/whl-next/ \
  torchvision==0.29.2+rocm10.2.0 amd-torchvision-device-gfx1102==0.29.2+rocm10.2.0 \
  torchaudio==2.11.1+rocm10.2.0
printf '%s\n' 'torch==2.15.0+rocm10.2.0' 'triton==3.9.0+git0a6e13e6.rocm10.2.0' \
  'torchvision==0.29.2+rocm10.2.0' 'torchaudio==2.11.1+rocm10.2.0' 'rocm==10.2.0' \
  > "$work/constraints.txt"
export PIP_CONSTRAINT="$work/constraints.txt"
python -m pip install --only-binary=:all: 'setuptools==79.0.1' setuptools-scm setuptools-rust \
  ninja cmake==3.31.10 pyyaml packaging pillow regex pytest pybind11 psutil wheel
python -m pip install --only-binary=:all: -r "$src/requirements/common.txt" \
  transformers==5.25.1 tokenizers==0.23.3 gguf==0.19.0 numba==0.65.0 \
  grpcio==1.78.0 grpcio-reflection==1.78.0
python -m pip install --no-deps --no-build-isolation .
bash deploy/rocm_engine.sh configure "$work"
bash deploy/rocm_engine.sh build "$work"
bash deploy/rocm_engine.sh install "$work"
bash deploy/rocm_engine.sh check "$work"
export PYTHONPATH="$PWD/src:$PWD:$work/runtime"
export VLLM_TARGET_DEVICE=rocm VLLM_PLUGINS=kuda
export HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 VLLM_DO_NOT_TRACK=1
python -m kuda.rocm build --serving
python -m kuda.rocm check --serving
~~~

The [helper](../deploy/rocm_engine.sh) verifies the PyPI source archive by SHA-256, configures CMake for one HIP target and builds the native modules with Ninja. CMake fetches upstream Triton kernels. Rerun the build step in the same trusted work directory to resume. The source tree and its original metadata are exposed through two symlinks. Run the installed Python entry point via `python -m kuda.serve`. This is a text-inference build with selected dependencies. The sdist metadata also lists packages for other backends. See [vLLM installation options](https://docs.vllm.ai/en/latest/getting_started/installation/gpu/) for other environments.

## Run a model

The optional GGUF plugin supplies the loader and vLLM integration. KUDA repacks the blocks on the GPU. For this target set `VLLM_GGUF_USE_CUDA=0`. The measured package was the Linux x86-64 wheel of [vllm-gguf-plugin 0.0.5](https://pypi.org/project/vllm-gguf-plugin/0.0.5/), SHA-256 `e795779830ad8907cb0e51bf661dd7784ebaf244b0b324af07a8d3925b6a9739`. The text stack can log a missing optional `torchcodec` video decoder or a nanobind warning during shutdown. Check the process result and HTTP test. Video serving was not tested.

~~~bash
python -m pip install --only-binary=:all: --no-deps vllm-gguf-plugin==0.0.5
# Skip the following download when using an existing verified local snapshot.
HF_HUB_OFFLINE=0 python examples/fetch_inputs.py --root "$work" qwen05b qwen3tokenizer qwen3q4 qwen3q6
bf="$work/models/Qwen2.5-0.5B-Instruct"
tok="$work/models/Qwen3-8B"
q4="$work/models/Qwen3-8B-GGUF/Qwen3-8B-Q4_K_M.gguf"
q6="$work/models/Qwen3-8B-GGUF/Qwen3-8B-Q6_K.gguf"

python -m kuda.rocm build
python -m kuda.rocm check --gguf
python -m kuda.rocm build --packed-bf16
python -m kuda.rocm check --packed-bf16
python -m kuda.rocm build --short-decode
python -m kuda.rocm check --short-decode
~~~

The dense checkpoint is [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775). Both [GGUF files](https://huggingface.co/Qwen/Qwen3-8B-GGUF/tree/7c41481f57cb95916b40956ab2f0b139b296d974) use the matching [Qwen3-8B configuration and tokenizer](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218). The repository carries no model weights.

Start **one** command at a time. Use Ctrl+C to stop it. Connect to `http://127.0.0.1:8000/v1` on that node with the model name `kuda`. Setting an explicit KV budget helps on a shared GPU. The timing runs use a 1,024-token context. The separate Q4 FP16 retrieval run uses 8,192. The 512 MiB 8B cache has 3,632 slots across active requests. Four full 1,024-token sequences cannot all occupy it at once.

~~~bash
VLLM_PLUGINS=kuda python -m kuda.serve "$bf" --fa3 --dtype bfloat16 \
  --short-decode --kv-mib 128 --prefix-cache --chunk 256 --context 1024 --trace

export VLLM_PLUGINS=kuda,gguf VLLM_GGUF_USE_CUDA=0
python -m kuda.serve "$q4" --tokenizer "$tok" --gguf-projections --dtype half \
  --fa3 --kv-mib 512 --prefix-cache --chunk 256 --context 1024 --trace
~~~

Use `"$q6"` instead of `"$q4"` for Q6_K with FP16 activations. For BF16 replace `--dtype half` with `--dtype bfloat16 --short-decode` on either file. Keep Q6_K BF16 experimental until the [warmup failure](#q6-bf16-reliability) is understood. Compact Q4_K and Q6_K weights are decoded directly into BF16 register tiles with FP32 accumulation. The binary16 scale is part of the stored GGUF block. The projected activations and KV cache remain BF16. Only the two compact block types are accepted for this option. Use the default FP16 activations for other supported GGUF formats.

The normal HIP attention reader is used for wider batches, nonstandard masks and longer capacities. The optional `--short-decode` path requires `--fa3`, D64 or D128, at most four queries per request, eight requests, 32 scheduled rows, and a page table covering at most 2,048 tokens. One workgroup reads the visible keys, reduces 32 partial softmax states and writes the answer directly into the worker buffer. K/V writes precede the read on the same stream. The hardware check exercises changing lengths during HIP graph replay, inactive rows, invalid pages and interleaved, non-contiguous cache tensors.

On a single gfx1102 with vLLM 0.35.0, the 8K Q4 FP16 service uses `--kv-mib 2048 --prefix-cache --chunk 512 --context 8192 --sync-warmup` in the Q4 command. See the [startup and streaming check](#long-context) below. Reserve space for the generated tokens and any chat template. Run one long prompt at a time if both requests would exceed the KV budget.

### Verify the public API

~~~python
import torch
from kuda import flash_attn_3 as fa

q = torch.randn(1, 128, 14, 64, device="cuda", dtype=torch.bfloat16)
k, v = (torch.randn(1, 128, 2, 64, device=q.device, dtype=q.dtype) for _ in range(2))
out = fa.flash_attn_func(q, k, v, causal=True)
assert out.shape == q.shape and out.dtype == torch.bfloat16
~~~

ROCm PyTorch uses the `cuda` tensor device name. Import `kuda.flash_attn_3` explicitly. The six calls are `flash_attn_func`, `flash_attn_qkvpacked_func`, `flash_attn_varlen_func`, `flash_attn_combine`, `get_scheduler_metadata` and `flash_attn_with_kvcache`. The tested code uses KUDA scheduler metadata. A different package's metadata cannot be passed through this adapter.

~~~bash
python -B -m benchmarks.rocm_replay "$work/cpu-check.json"
# Optional binary of synthetic outputs from the pinned upstream capture
python -B -m benchmarks.rocm_replay "$work/paired.json" --reference "$REF/reference.bin"

VLLM_PLUGINS=kuda,gguf KUDA_TEST_CUDA=1 python -m pytest -q integration/test_vllm.py
VLLM_PLUGINS=kuda python integration/check_server.py "$bf" --rocm --fa3 \
  --dtype bfloat16 --kv-mib 128 --prefix-cache --short-decode --report --timeout 480
VLLM_PLUGINS=kuda,gguf python integration/check_server.py "$q4" --tokenizer "$tok" \
  --rocm --fa3 --dtype half --kv-mib 512 --prefix-cache --report --timeout 480
~~~

The [capture instructions](../benchmarks/FA3-REPRODUCE.md) use the pinned upstream extension on a separate GPU. A CPU-only replay reference here means the expected values are calculated independently in FP64. Computing the KUDA outputs still requires the Radeon. The HTTP checker opens a temporary loopback port, lists the model, checks two plain and two streamed completions concurrently, verifies the observed worker paths and shuts down. Stop other model servers before this check.

## Results from this board

Run `python -B -S -m benchmarks.verify_rocm_serving` with Python 3.12 at the repository root. To inspect individual lengths and switch baselines, run `python -B -S -m benchmarks.rocm_report rx7600.html` and open the new HTML file offline. Add `--lang zh` for Chinese. The verifier checks records and numerical tolerances. It does not need the models or the original machines.

### Accuracy and native execution

* All **40/40** [synthetic replay cases](../benchmarks/results/rocm-serving/fa3-replay.json) passed both independent CPU FP64 and [upstream FA3 outputs recorded on an RTX 4090](../benchmarks/results/fa3/reference.json). The inputs, tolerances and 5,052,096-byte reference stream match the CUDA suite. Worst tolerance consumption was 12.99% against FP64 and 19.16% against the upstream capture. Cases include D64/96/128, gradients, packed and variable-length inputs, local masks, split merging, append and paged reads. This establishes coverage of six Python calls on those cases. It does not imply binary compatibility.
* The [native BF16 check](../benchmarks/results/rocm-serving/check.json) recorded 765 WMMA tiles, zero fallback tiles and a relative L2 error of 1.96e-7 against FP64 for a BF16 projection with FP32 output. The offline code objects contain BF16 WMMA opcodes. The [operator trace](../benchmarks/results/rocm-serving/trace.json) counted 41 dispatches across 21 kernel names. The [compact check](../benchmarks/results/rocm-serving/packed-check.json) uses independent CPU gguf-py dequantization, rounds the reference weights to BF16 and multiplies in FP64. The maximum per-row relative L2 over its 24 cases was 0.2051%.
* The [Q4_K_M worker trace](../benchmarks/results/rocm-serving/q4-worker-trace.json) counted 3,744 Q4 and 937 Q6 WMMA projections, 4,032 D128 short reads and 540 D128 matrix-prefill launches. Q4_K_M contains both types of weight blocks. The filtered profile includes warmup. The [short BF16 trace](../benchmarks/results/rocm-serving/worker-trace-short.json) counted 6,360 selected dispatches versus [11,640 with partitioned reads](../benchmarks/results/rocm-serving/worker-trace.json) for the 0.5B diagnostic. This is a count comparison. Profiling was separate from timing.

### Stock vLLM and KUDA on the same GGUF files

The stock engine can run both files. In each row, the two engines returned the same 32 complete chat sequences and all 64 code tokens. The two configurations use the same source build, tokenizer, model digest, prefix policy, 512 MiB KV pool, graph sizes, input IDs and greedy sampler. Both use vLLM's GGUF plugin 0.0.5 and set `VLLM_GGUF_USE_CUDA=0` on ROCm. The stock configuration leaves the attention choice on auto, which selected `ROCM_ATTN`, and keeps the plugin's Triton projections. KUDA registers `CUSTOM` and replaces the quantized projections with its HIP implementation. Each pair compares the whole engine configuration.

| Qwen3-8B · FP16 activations | Stock vLLM + GGUF | KUDA | Stock / KUDA time | Latency reduction |
|---|---:|---:|---:|---:|
| Q4_K_M | [4,932.98 ms · 12.97 tok/s](../benchmarks/results/rocm-serving/q4-vllm-auto.json) | [1,500.85 ms · 42.64 tok/s](../benchmarks/results/rocm-serving/q4-vllm.json) | 3.29× | 69.6% |
| Q6_K | [7,698.21 ms · 8.31 tok/s](../benchmarks/results/rocm-serving/q6-vllm-auto.json) | [1,770.06 ms · 36.16 tok/s](../benchmarks/results/rocm-serving/q6-vllm.json) | 4.35× | 77.0% |

These times include 128 prompt tokens and 64 generated tokens. The five measured trials for each configuration came from the same launch. The loads were sequential, on a single card. The engine's model-loading counter was close for each pair. The Q4 [stock](../benchmarks/results/rocm-serving/q4-vllm-auto-route.json) and [KUDA](../benchmarks/results/rocm-serving/q4-vllm-route.json) logs report 7.50 and 7.52 GiB, respectively. The Q6 [stock](../benchmarks/results/rocm-serving/q6-vllm-auto-route.json) and [KUDA](../benchmarks/results/rocm-serving/q6-vllm-route.json) logs report 9.90 and 9.93 GiB. This counter excludes some runtime allocations. We did not measure total peak VRAM or energy for this pair.

#### Which change accounts for the Q4 result?

The two additional Q4_K_M controls held the same FP16 graph settings and switched one component at a time. All four routes agreed on every chat and code token.

| Attention | Projections | Median ms | Output tok/s |
|---|---|---:|---:|
| ROCM_ATTN | GGUF plugin | 4,932.98 | 12.97 |
| [KUDA](../benchmarks/results/rocm-serving/q4-attention-route.json) | [GGUF plugin](../benchmarks/results/rocm-serving/q4-attention.json) | 4,935.71 | 12.97 |
| [ROCM_ATTN](../benchmarks/results/rocm-serving/q4-projection-route.json) | [KUDA](../benchmarks/results/rocm-serving/q4-projection.json) | 1,492.34 | 42.89 |
| KUDA | KUDA | 1,500.85 | 42.64 |

The throughput gain in this short request is concentrated in the packed projection path. Changing just attention moved the median by less than 1% in either pair. We have no basis for attributing the 3.29× result to FA3 or extrapolating either factor to other models, sequence lengths or backends.

### End-to-end generation

One request, 128 input IDs and 64 new greedy tokens with EOS ignored, two warmups and five measured trials. Each trial clears the prefix cache before the timer starts. Times include the engine prefill, sampling and output handling. They exclude model initialization, prompt tokenization and HTTP. Output tokens per second below include the prompt time.

| Model · path | Activation and KV | Median ms | Output tok/s | Matched chats on first / repeated pass |
|---|---|---:|---:|---|
| Qwen2.5-0.5B · vLLM auto, two runs | BF16 | 439.28 / 428.48 | 145.69 / 149.36 | 4 / 4 of 5 |
| Qwen2.5-0.5B · KUDA split, two runs | BF16 | 448.03 / 446.85 | 142.85 / 143.22 | 4 / 3 then 4 / 4 of 5 |
| Qwen2.5-0.5B · KUDA short | BF16 | 434.68 | 147.23 | 4 / 4 of 5 |
| Qwen3-8B Q4_K_M · KUDA | FP16 | 1,500.85 | 42.64 | 16 / 16 of 16 |
| Qwen3-8B Q6_K · KUDA | FP16 | 1,770.06 | 36.16 | 16 / 16 of 16 |
| Qwen3-8B Q4_K_M · KUDA split | BF16 | 1,830.66 | 34.96 | 16 / 16 of 16 |
| Qwen3-8B Q4_K_M · KUDA short | BF16 | 1,776.60 | 36.02 | 16 / 16 of 16 |
| Qwen3-8B Q6_K · KUDA short, two launches | BF16 | 1,946.53 / 1,945.02 | 32.88 / 32.90 | both 15 / 15 of 16 |

The small-model chat reference is [Transformers 5.25.1 in eager mode](../benchmarks/results/rocm-serving/bf16-reference.json). A repeated-color prompt differs from that reference on both vLLM backends. Against vLLM auto itself, short decode matched both runs on **10/10** complete chats and **64/64** generated code tokens. With split decode the first run matched 9/10, the second 10/10. Both agreed through code token 62. [Top-five replays](../benchmarks/results/rocm-serving/diag-default.json) show a three-way tie at token 63 in auto and a tie on the repeated prime prompt for [one KUDA run](../benchmarks/results/rocm-serving/diag-kuda.json). These close scores do not guarantee identical responses on new prompts. Without graph replay the small model took 3,867.12 ms with KUDA and 3,016.46 ms with auto. The timings establish no consistent end-to-end advantage over native vLLM.

The 8B reference is the matching KUDA TITAN V sequence for each GGUF file. Exact reproduction includes task failures. The original rubric gave 10/16 for Q4 and 12/16 for Q6. Both use 656 cached tokens on the repeat batch. The small model reuses 512. These are counts across the batch.

Q4_K_M BF16 [short decode](../benchmarks/results/rocm-serving/q4-vllm-bf16-short.json) reduced latency by 3.0% relative to the [partitioned reader](../benchmarks/results/rocm-serving/q4-vllm-bf16.json) in this run. All 32 chat outputs and the 64 code tokens agreed between these paths. The six original [HTTP test records](../benchmarks/results/rocm-serving/) plus the [guarded Q6 BF16 test](../benchmarks/results/rocm-serving/http-q6-guarded.json) each contain two non-streaming and two streaming concurrent requests, for 28 responses. These checks use a 256-token context and a 32-token prefill chunk. Each returned Paris. The test verifies the worker path and protocol on a simple prompt. It does not measure sustained throughput.

### Q4 BF16 and the task rubric

With BF16 activations and cache, the [stock Q4 worker](../benchmarks/results/rocm-serving/q4-vllm-auto-bf16.json) took 6,952.93 ms (9.20 tok/s) and the [KUDA short worker](../benchmarks/results/rocm-serving/q4-vllm-bf16-short.json) took 1,776.60 ms (36.02 tok/s). This is a 3.91× ratio and a 74.4% latency reduction. All 64 code tokens matched, as did 30/32 complete chats. On both passes of the Chinese sorting question, the control returned the requested array and KUDA returned the same numbers under a `sorted_numbers` key. The rubric counts the object as incorrect.

[Rescoring](../benchmarks/rocm_answers.py) with the [original 16 bilingual tasks](../benchmarks/fa3_quality.py) gives 11/16 on the BF16 Q4 control and 10/16 with KUDA, on each pass. Both FP16 Q4 paths score 10/16. The two FP16 Q6 paths and both asynchronous KUDA Q6 BF16 short runs score 12/16. These prompts are a small regression set. The exact sequence matches in the tables are a separate metric.

A [separate six-prompt run](../benchmarks/results/rocm-serving/q4-structured.json) held the prompts, graph, cache and greedy decoding fixed. Using vLLM's structured outputs changed the Q4 BF16 score from **4/6 to 5/6**. The [schemas](../benchmarks/rocm_schema.py) specify an integer array or two typed object fields without any expected values. This corrected the sort format. Both runs began the list of positive multiples of four at eight, a content error. The free-generation results above remain unchanged.

~~~python
from vllm import SamplingParams
from vllm.sampling_params import StructuredOutputsParams

params = SamplingParams(
    temperature=0.0,
    max_tokens=64,
    structured_outputs=StructuredOutputsParams(json={"type": "array", "items": {"type": "integer"}}),
)
~~~

### Q6 BF16 reliability

An earlier Q6_K BF16 launch configured for split decode stopped during vLLM warmup. The [sanitized failure record](../benchmarks/results/rocm-serving/q6-bf16-warmup-error.json) shows `HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION` on an asynchronous queue. The runtime did not identify a kernel. A Python stack frame waiting on a stream cannot locate the original fault. There was no timing sample. We have not established a root cause.

An independent [automatic backend launch](../benchmarks/results/rocm-serving/q6-auto-bf16-warmup-error.json) also failed in that startup phase with the same HSA status. It used the plugin's projections and ROCM_ATTN without either KUDA computation path. The same status is insufficient to prove a common cause. The two failures have no performance samples.

A [serialized eager diagnostic](../benchmarks/results/rocm-serving/q6-bf16-diagnostic.json) then completed. We set [both HIP serialization flags](https://rocm.docs.amd.com/projects/HIP/en/latest/reference/env_variables.html) to 3 in that process alone and excluded it from timing. Two fresh launches with normal asynchronous execution and short decode ([first](../benchmarks/results/rocm-serving/q6-vllm-bf16.json), [repeat](../benchmarks/results/rocm-serving/q6-vllm-bf16-repeat.json)) matched that diagnostic on both batches. Their 64-token code continuations also matched each other. Relative to the FP16 reference, the first pass diverged at token 25 on `en-math`. The repeat diverged at token 1 on `en-code`. The batches match each other on 14/16 sequences. Use FP16 for the reference path.

#### Guarded startup on gfx1102

`--sync-warmup` selects an optional [worker subclass](../src/kuda/_rocm_worker.py) via [vLLM's worker class option](https://docs.vllm.ai/en/latest/configuration/engine_args/#worker-cls). It supports vLLM 0.35.0 on one gfx1102 device. During startup only, it waits for the GPU immediately before and after each synthetic sampling step, keeping asynchronous outputs alive until the copy finishes. The four observed steps were one prefill and three decode steps. It does not alter upstream source or introduce barriers in graph capture or normal serving. This is a mitigation to test, with no guarantee of eliminating the cold-start failures.

We repeated the same Q6 BF16 graph comparison with **the same startup guard on both sides**. These results are separate from the default-startup runs.

| Q6_K · BF16 · guarded startup | Median ms | Output tok/s | Correct tasks per pass |
|---|---:|---:|---:|
| [ROCM_ATTN and GGUF plugin](../benchmarks/results/rocm-serving/q6-stock-sync.json) | 9,551.29 | 6.70 | 12/16 |
| [KUDA split and packed projections](../benchmarks/results/rocm-serving/q6-split-sync.json) | 2,001.61 | 31.97 | 12/16 |
| [KUDA short and packed projections](../benchmarks/results/rocm-serving/q6-short-sync.json) | 1,946.19 | 32.88 | 12/16 |

Comparing the plugin to KUDA short gives 4.91× on this input, with **29/32** complete chats matching and **51/64** common code tokens before the first difference. The two workers gave different answers on both math passes and the repeated code question. The KUDA short run reproduced both earlier asynchronous runs on all chats and code tokens. The guarded control uses a KUDA startup class with the standard vLLM compute path. The split and short modes differed on the English math question in each batch and agreed on all 64 generated code tokens. Split mode reproduced 16/16 TITAN V replies on the first pass and 14/16 on the repeat. These three launches are individual measurements and do not establish a failure rate.

~~~bash
VLLM_PLUGINS=kuda,gguf python -m kuda.serve "$q6" --tokenizer "$tok" \
  --gguf-projections --dtype bfloat16 --fa3 --short-decode --sync-warmup \
  --kv-mib 512 --prefix-cache --chunk 256 --context 1024 --trace
~~~

### Long context

The [8K Q4 FP16 check](../benchmarks/results/rocm-serving/q4-8k-context.json) uses two 8,161-token inputs from the earlier [TITAN V fixture](../benchmarks/results/fa3/context-q4-8192-fp16.json). Each has an 8,128-token document. Only the city token at zero-based position 2,739 changes. Independent cold starts returned Rome and Oslo with zero hits. Changing Oslo to Rome reused 2,736 tokens, ending just before the modified 16-token page. Resubmitting both requests in reverse order reused 8,160 tokens each. All five answers matched the corresponding reference IDs, including the stop token. This exercises cache invalidation and request ordering on this fixture.

The [first unguarded launch of this 8K service](../benchmarks/results/rocm-serving/q4-8k-start-error.json) reported an illegal memory access during engine initialization. No request had been served. The log identified neither a kernel nor a queue status. There is insufficient evidence to connect this failure to the Q6 BF16 events. It is excluded from timings.

With `--sync-warmup`, the [streaming API test](../benchmarks/results/rocm-serving/http-q4-8k.json) confirmed four synchronized warmup steps. It then sent three sequential chat requests using a separate pair of one-line documents. Each body contained 7,882 tokens. The only edit was at position 2,460, counting from zero. The server reported 7,894 tokens including the template on every request. It returned Oslo, Rome and Oslo in that order. The check requires the end of each stream, one usage record per response, and worker traces for prefill, decode and projections. The cache hit counts above were measured in the engine test. This restart shows a way to run the service on this configuration. It does not establish long-term reliability.

~~~bash
VLLM_PLUGINS=kuda,gguf VLLM_GGUF_USE_CUDA=0 python -m integration.check_server \
  "$q4" --tokenizer "$tok" --rocm --fa3 --sync-warmup --archive-8k \
  --prefix-cache --kv-mib 2048 --memory 0.72 --dtype half --timeout 760 --report
~~~

### Prefill and standalone decode

| Qwen3 shape · BF16, 32 Q heads, 8 KV heads, D128, length 1,024 | PyTorch SDPA ms | KUDA WMMA ms | SDPA / KUDA |
|---|---:|---:|---:|
| [Default PyTorch](../benchmarks/results/rocm-serving/attention.json) | 13.9881 | 0.7919 | 17.66× |
| [Experimental AOTriton enabled](../benchmarks/results/rocm-serving/attention-experimental.json) | 0.9236 | 0.8471 | 1.09× |

Across both shapes, two precisions and six lengths, WMMA won 24/24 against the default (geometric mean 8.45×) and 14/24 against the experimental configuration (1.19×). Each timing uses nine graph replays with three operations per sample and rotating order. The experimental backend wins some D64 cases. A fixed 32-row sample per case was compared with FP64. Isolated speedups do not transfer directly to token latency.

In [fixed-token standalone replay](rocm.md), Q4 and Q6 with the FA3 reader and FP16 KV delivered 47.38 and 38.99 decode tok/s. Earlier same-board measurements were 47.50 and 39.25 for the original KUDA graph, 45.02 and 36.40 for llama.cpp. The new reader matched all 65 top tokens on each. FP8 storage reduced the matches to 63 and 62 and the rates to 44.56 and 36.92. Keep FP16 KV for this workload. This separate forced-token protocol is unsuitable for a direct comparison with the vLLM table.

## Repeat the measurements

Start in the prepared environment with the paths above. Use an otherwise idle GPU and a new result directory for each trial. Each program opens a new result file and refuses to overwrite it. The [offline verifier](../benchmarks/verify_rocm_serving.py) checks the complete published directory. Individual experiments can be rerun independently.

~~~bash
run=$(mktemp -d)
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL
python -m benchmarks.rocm_attention "$run/attention.json"
TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 \
  python -m benchmarks.rocm_attention "$run/attention-experimental.json"
python -m benchmarks.rocm_fa3 "$q4" "$run/q4-fp16.json" --kv fp16
python -m benchmarks.rocm_fa3 "$q6" "$run/q6-fp8.json" --kv fp8

python -m benchmarks.rocm_vllm "$bf" "$run/ref.json" --backend transformers
python -m benchmarks.rocm_vllm "$bf" "$run/default.json" --backend AUTO \
  --reference "$run/ref.json" --graph
python -m benchmarks.rocm_vllm "$bf" "$run/split.json" --reference "$run/ref.json" --graph
python -m benchmarks.rocm_vllm "$bf" "$run/short.json" --reference "$run/ref.json" \
  --graph --short-decode
python -m benchmarks.rocm_vllm "$q4" "$run/q4.json" --tokenizer "$tok" --graph
python -m benchmarks.rocm_vllm "$q6" "$run/q6.json" --tokenizer "$tok" --graph
python -m benchmarks.rocm_vllm "$q4" "$run/q4-bf16.json" --tokenizer "$tok" --graph --packed-bf16
python -m benchmarks.rocm_vllm "$q4" "$run/q4-bf16-short.json" --tokenizer "$tok" \
  --graph --packed-bf16 --short-decode
python -m benchmarks.rocm_vllm "$q6" "$run/q6-bf16.json" --tokenizer "$tok" \
  --graph --packed-bf16 --short-decode
~~~

For the Q4 BF16 control use `--graph --backend AUTO --packed-bf16`. The engine retains its GGUF plugin and attention. For the separate long-context and constrained decoding tests, run the following in the same environment.

~~~bash
python -m benchmarks.rocm_context "$q4" "$run/q4-8k-context.json" --tokenizer "$tok"
python -m benchmarks.rocm_schema "$q4" "$run/q4-structured.json" --tokenizer "$tok"
# Rebuild the missing response texts from the published token IDs.
python -m benchmarks.rocm_answers "$tok/tokenizer.json" "$run/reply-text.json"
cmp "$run/reply-text.json" benchmarks/results/rocm-serving/reply-text.json
~~~

To reproduce the paired FP16 controls, run the same command with and without `--backend AUTO`. Capture one INFO log per process. The log summary keeps only model class, worker routes, loading counters and a digest of its result JSON. Leave the full logs in a private directory.

~~~bash
for tag in q4 q6; do
  for backend in AUTO CUSTOM; do
    stem="$run/$tag-$backend"
    VLLM_LOGGING_LEVEL=INFO python -u -m benchmarks.rocm_vllm "${!tag}" "$stem.json" \
      --tokenizer "$tok" --graph --backend "$backend" >"$stem.log" 2>&1
    python -B -S -m benchmarks.rocm_vllm_log "$stem.json" "$stem.log" "$stem-route.json"
  done
done
~~~

To compare guarded Q6 BF16 paths, run these in a fresh result directory. The [log checker](../benchmarks/rocm_vllm_log.py) also extracts only the known warmup failure fields from historical logs using `--failed-warmup LOG OUTPUT`. Stop and inspect device health after a GPU error. Never include a failed startup in a latency median.

~~~bash
for backend in AUTO CUSTOM; do
  extra=()
  if [[ $backend == CUSTOM ]]; then extra+=(--short-decode); fi
  stem="$run/q6-bf16-guarded-$backend"
  VLLM_LOGGING_LEVEL=INFO python -u -m benchmarks.rocm_vllm "$q6" "$stem.json" \
    --tokenizer "$tok" --graph --packed-bf16 --sync-warmup --backend "$backend" \
    "${extra[@]}" >"$stem.log" 2>&1 || break
  python -B -S -m benchmarks.rocm_vllm_log "$stem.json" "$stem.log" "$stem-route.json"
done
~~~

Check the guarded HTTP service with four concurrent requests. This test requires the process log to confirm all four synthetic startup steps.

~~~bash
VLLM_PLUGINS=kuda,gguf python integration/check_server.py "$q6" --tokenizer "$tok" \
  --rocm --fa3 --prefix-cache --kv-mib 512 --dtype bfloat16 \
  --short-decode --sync-warmup --timeout 760 --report
~~~

For the guarded split run use the CUSTOM command above without `--short-decode`, changing the output filename. To isolate the two components on Q4, run these additional controls with the same device and input files.

~~~bash
VLLM_LOGGING_LEVEL=INFO python -u -m benchmarks.rocm_vllm "$q4" "$run/q4-attention.json" \
  --tokenizer "$tok" --graph --backend CUSTOM --projections engine >"$run/q4-attention.log" 2>&1
VLLM_LOGGING_LEVEL=INFO python -u -m benchmarks.rocm_vllm "$q4" "$run/q4-projection.json" \
  --tokenizer "$tok" --graph --backend AUTO --projections kuda >"$run/q4-projection.log" 2>&1
~~~

Omit `--graph` for eager mode. Use `--diagnose` on the small vLLM model to replay top-five candidates outside timing. For a worker trace, use ROCm's profiler on the same node. The reducer retains dispatch symbols and counts, workgroup sizes and resource usage. The original profiler directories can contain machine identifiers and paths. Keep those private.

~~~bash
rocprofv3 --kernel-trace -f csv -d "$run/profile" -- \
  python -B -m benchmarks.rocm_vllm "$bf" "$run/diagnostic.json" \
  --reference "$run/ref.json" --graph --short-decode --diagnose
python -B -S -m benchmarks.rocm_serving_trace "$run/profile" \
  "$run/diagnostic.json" "$run/worker-trace.json"

rocprofv3 --kernel-trace -f csv -d "$run/packed-profile" -- \
  python -B -m benchmarks.rocm_vllm "$q4" "$run/q4-worker.json" --tokenizer "$tok" \
  --graph --short-decode --packed-bf16 --trace-only
python -B -S -m benchmarks.rocm_serving_trace "$run/packed-profile" \
  "$run/q4-worker.json" "$run/packed-trace.json"
~~~
