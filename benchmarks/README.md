# Reproducing the TITAN V measurements

**[RX 7600 XT](../docs/rocm-serving.md)** · [中文](../docs/rocm-serving.zh-CN.md) · [Raw runs](results/rocm-serving/). Run `python -S -m benchmarks.verify_rocm_serving` at the repository root to verify the native BF16, attention, real vLLM workers, and HTTP results offline. The [standalone decoder](../docs/rocm.md) has its own cross-vendor and llama.cpp comparisons.

**[vLLM prefix reuse on Volta](VOLTA-GQA7.md)** · [中文](VOLTA-GQA7.zh-CN.md) · [Raw runs](results/volta-gqa7/). Compare three KUDA readers on the same AWQ weights. Six processes cover single requests and batches of four, with latency and aggregate throughput. Verify offline using `python -S benchmarks/verify_volta_gqa7.py`.

**[FlashAttention 3 calls](FA3.md)** · [中文](FA3.zh-CN.md) · [Reproduction](FA3-REPRODUCE.md). Compare Qwen3-8B Q4 and Q6 with llama.cpp, inspect Whisper and vLLM, and replay RTX 4090 tensors on older GPUs. Run `python -S benchmarks/fa3_report.py kuda-fa3.html` for a standalone bilingual report.

**Newer experiments.** [Qwen3.5 generation and routing](QWEN35.md) uses a separate PyTorch 2.16 environment and an independent llama.cpp build. The [version-specific AWQ replay](../docs/serving.md#replay-the-titan-v-awq-check) uses PyTorch 2.10. Both have [raw records](results/targets/qwen35/inference) and a [CPU verifier](verify_hybrid.py). The older tables below retain their original version and scope.

[Project overview](../README.md) · [Operator details](../docs/operators.md) · [Model sources](../docs/sources.md)

This suite separates resident-model latency, sequential decoding, operator costs and correctness. Most of the baseline observations are relevant to a particular workload. The unfused projection path shows what fusion saves inside a PyTorch implementation. llama.cpp answers the different question of how a mature GGUF engine performs on the same card. Default PyTorch SDPA is the attention baseline a user may already have. CTranslate2 provides an optimized Whisper comparison.

<!-- results:begin -->
## What the measurements show

This is one WSL2 workstation with **NVIDIA TITAN V 12 GB, driver 560.94, Ryzen 9 5900X and a source build of PyTorch 2.15.0**. KUDA used native `sm_70` cubins. The [manifest](results/titan-v/manifest.json) identifies the inputs, toolchain, software versions and commits. A GeForce RTX 2080 was used only for portability tests and the explicitly labeled two-device experiment.

For a local interactive workload, **Qwen2.5-7B Q4_K_M** is a good starting point here. A short prompt benefited from faster prefill, the output head stayed on the GPU, and the model answered both small routing sets accurately. Gains varied with prompt length, sampling setup and temperature. The next tables separate those effects.

### Same weights and input, greedy backend selection

Resident models, one request, 128 input tokens and 64 teacher-forced decode steps. KUDA selects on the GPU. The pinned llama.cpp runner uses its experimental backend greedy sampler, with all model layers including the output offloaded. Every step returns one decision to the host. Values are medians of 18 warm requests from two processes per engine in opposite order. The two first-decision columns include prefill. [All quartiles and session medians](results/titan-v/sampler/summary.json).

| Model | KUDA first ms | llama.cpp first ms | KUDA tok/s | llama.cpp tok/s | Decode change | Top-1 agreement |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-0.5B FP16 | 5.52 | 14.53 | 303.25 | 282.45 | +7.4% | 64/65 |
| Qwen2.5-7B Q4_K_M | 54.61 | 141.69 | 115.92 | 104.97 | +10.4% | 63/65 |
| Qwen2.5-7B Q6_K | 82.07 | 133.04 | 85.20 | 83.39 | +2.2% | 65/65 |
| Qwen2.5-7B Q8_0 | 59.65 | 120.87 | 75.25 | 69.84 | +7.7% | 65/65 |
| Qwen3-8B Q4_K_M | 78.53 | 144.72 | 99.45 | 93.44 | +6.4% | 63/65 |
| Qwen3-8B Q6_K | 87.88 | 122.04 | 79.33 | 76.47 | +3.7% | 65/65 |
| TinyLlama-1.1B Q4_K_M | 14.05 | 28.31 | 426.03 | 366.36 | +16.3% | 64/65 |

The [separate score check](results/titan-v/quality) found two disagreements per large Q4 model. The same two candidates exchanged first and second place. On just the 64 known tokens, perplexity was 2.811 vs 2.783 on Qwen2.5-7B Q4 and 3.724 vs 3.716 on Qwen3-8B Q4, KUDA first. Neither fixture estimates quality on a general corpus.

### Actual generated responses

[Free generation](free_run.py) uses the Qwen chat template, a dynamic prompt, device-side greedy decisions, decode graphs, the same stop symbols and a cap of 128 generated tokens. Each engine feeds its own output back into the next step. The table includes stop symbols in the length and excludes the first decision from the decode rate. Wall time includes prefill. The four tests used the same two process orders, three warmups and nine timed requests per process. [Token IDs and timings](results/titan-v/generation).

| Q4_K_M | Task | Prompt / output tokens | KUDA total ms | llama.cpp total ms | KUDA tok/s | llama.cpp tok/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-7B | Code | 64 / 91 | 855.02 | 997.49 | 112.31 | 101.98 |
| Qwen2.5-7B | List | 52 / 111 | 995.71 | 1095.38 | 116.24 | 105.22 |
| Qwen3-8B | Code | 68 / 79 | 821.96 | 951.32 | 103.42 | 94.98 |
| Qwen3-8B | List | 56 / 111 | 1165.67 | 1246.19 | 99.60 | 92.88 |

Both engines emitted identical token IDs on these four requests, and each engine was stable across measured repetitions. The list task printed each number from 1 to 40 on a separate line. The code task asked for a Python function to retain the newest complete record per ID. The generated code was neither executed nor graded. This small check does not imply identical generation for other inputs. Software thermal throttling was active at the end of the 8B list run. The thermal controls below measure a separate workload.

### What fusion saves

The original [control suite](results/titan-v/summary.json) uses KUDA GPU argmax and llama.cpp CPU argmax. The **unfused** baseline unpacks each projection to FP16 and calls PyTorch operators. It uses graph replay and the same GGUF loader. Stock PyTorch does not provide this GGUF decoder. The last column gives the upstream `llama-bench` synthetic generation rate as context only. It uses a different timing protocol.

| Model | Unfused tok/s | KUDA tok/s | KUDA dynamic prompt, first ms | llama.cpp CPU choice tok/s | Upstream tg64 mean tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-0.5B FP16 | 170.05 | 301.77 | 15.77 | 279.16 | 279.43 |
| Qwen2.5-7B Q4_K_M | 14.83 | 111.97 | 61.68 | 101.84 | 105.75 |
| Qwen2.5-7B Q6_K | 14.39 | 87.05 | 84.44 | 84.35 | 86.03 |
| Qwen2.5-7B Q8_0 | 13.92 | 75.32 | 62.86 | 70.43 | 71.95 |
| Qwen3-8B Q4_K_M | 14.41 | 102.78 | 76.41 | 95.94 | 96.91 |
| Qwen3-8B Q6_K | 13.99 | 79.25 | 90.54 | 76.68 | 78.45 |
| TinyLlama-1.1B Q4_K_M | 76.86 | 436.23 | 23.62 | 384.00 | 392.96 |

The 0.5B safetensors Transformers reference reached 38.1 tok/s. Its eager API, cache representation and launch overhead differ from the specialized decoder. For 7B Q4, rounding the expanded Q4_K weights to FP16 before narrow dot products yielded 96.8 tok/s in the isolated control. Expanding directly to FP32 yielded 112.0 tok/s in the main suite. The control isolates a numerical and implementation choice, with no change to the GGUF on disk.

### Longer prompts and temperature

At 1,024 prompt tokens, the first-decision advantage largely disappeared. The first two rows use the same two process orders. The last two use one process per engine, each started at 65°C or below, followed by three warmups and nine timed requests. [Continuous sessions](results/titan-v/long/summary.json) · [Cooldown controls with telemetry](results/titan-v/thermal).

| Model | Protocol | KUDA first ms | llama.cpp first ms | KUDA tok/s | llama.cpp tok/s |
| --- | --- | ---: | ---: | ---: | ---: |
| 7B Q4 | Continuous | 394.44 | 394.77 | 106.27 | 98.22 |
| 8B Q4 | Continuous | 429.66 | 420.38 | 90.57 | 90.70 |
| 7B Q4 | After cooling | 388.82 | 370.42 | 110.89 | 101.33 |
| 8B Q4 | After cooling | 393.02 | 388.10 | 94.00 | 93.62 |

During sustained testing the TITAN V reached 86°C with the software thermal slowdown flag active. The controlled runs used `nvidia-smi` at 500 ms intervals from process start, including load time. Peak observed temperatures were 70–78°C with no software or hardware thermal flags in those samples. There is no aligned telemetry for the full original experiment. Differences cannot be attributed to temperature alone. No clocks, power limits or fan settings were changed.

### Bilingual routing

Each [set](routes.py) contains 12 English and 12 Chinese tickets written for this test. Billing, technical support and sales have eight examples each. The original prompt scores A, B and C. The semantic variant scores three word labels with bilingual definitions and three examples. Both variants and the second set were committed before measuring it. These are small regression sets. Evaluate routing against representative requests before deploying.

Each timed pass uses actual prompt lengths, without a prefill graph. A request includes transferring the token IDs and reading a constrained decision. Tokenization is excluded. KUDA selects three candidate logits on-device and llama.cpp reads logits on the CPU. Each set has one warmup pass and five timed passes. KUDA and llama.cpp chose the same label on every ticket within each configuration. [Per-request results](results/titan-v/routes).

| Model | Set and prompt | Correct for both | KUDA p50 / p95 ms | llama.cpp p50 / p95 ms |
| --- | --- | ---: | ---: | ---: |
| 0.5B FP16 | Development, letters | 10/24 | 15.7 / 28.0 | 13.3 / 27.7 |
| 7B Q4 | Development, letters | 24/24 | 53.7 / 57.0 | 126.3 / 132.9 |
| 8B Q4 | Development, letters | 23/24 | 72.8 / 74.3 | 142.1 / 142.6 |
| 0.5B FP16 | Held out, letters | 10/24 | 16.3 / 32.7 | 11.3 / 21.3 |
| 7B Q4 | Held out, letters | 24/24 | 52.2 / 53.9 | 119.0 / 122.0 |
| 8B Q4 | Held out, letters | 23/24 | 68.9 / 71.2 | 141.6 / 142.3 |
| 0.5B FP16 | Held out, words | 15/24 | 16.2 / 30.2 | 14.6 / 29.0 |
| 7B Q4 | Held out, words | 24/24 | 103.1 / 113.4 | 153.9 / 154.7 |
| 8B Q4 | Held out, words | 24/24 | 121.1 / 121.7 | 154.3 / 154.6 |

The longer word prompt improved the smallest model's held-out score from 10 to 15, still too few for a reliable router here. The 7B letter prompt was both accurate and faster on these samples. Adding examples almost doubled its latency.

### Audio and vision

Medians of 33 warm requests per path, pooling three processes with 11 measurements each. Brackets show the inclusive 25th and 75th percentiles. All times are in milliseconds. Every path includes the preprocessing and output transfer described below. [Session 1](results/titan-v/media.json) · [Session 2](results/titan-v/media-2.json) · [Session 3](results/titan-v/media-3.json).

| Workload | Transformers eager | KUDA | Additional control |
| --- | ---: | ---: | --- |
| Whisper small, 4.204 s Mandarin | 191.1 [188.4, 256.9] | 57.1 [57.0, 57.2] | faster-whisper 195.3 [113.9, 230.9] |
| Whisper small, 11 s English | 298.8 [290.1, 363.1] | 84.4 [84.2, 85.0] | faster-whisper 182.7 [156.9, 209.7] |
| MMS-TTS, 3.456 s English output | 48.2 [47.6, 49.8] | Graph 26.2 [26.2, 26.7] | KUDA eager 39.4 [38.8, 65.5] |
| ViT base, 224 px | 15.3 [7.7, 15.7] | Graph 5.71 [5.63, 5.78] | PyTorch SDPA graph 5.69 [5.55, 6.80] |

Whisper matched Transformers token IDs on these two clips. All three systems had zero errors against 13 Mandarin characters and 22 English words. The VITS waveform matched the fixed-seed reference, with the same output shape. These tests cannot determine robustness or speech naturalness. For ViT, graph replay accounts for most of the improvement and the two graph paths were close.

### BF16, attention and bandwidth

**BF16.** The [projection test](results/titan-v/bfloat.json) scales opposing input and weight exponents by 2⁶⁵ and 2⁻⁶⁵. Casting them directly to FP16 produced 131,072 nonfinite outputs. Both checked paths produced finite results within the stated FP32 tolerance. For a real Qwen2.5-0.5B gate matrix and 128 random rows, the per-projection median was 165.3 µs with FP32 input and weight casts, 1,044.3 µs with checked WMMA tiles and 66.6 µs with frozen row encoding. The last measurement excludes weight preparation.

The [full model test](bf16_model.py) compares the same Hugging Face forward at 128 input tokens, returning only the last logits. Each cell gives eager / CUDA graph time in ms. The PyTorch BF16 column uses the behavior of the installed source build. Volta has no native BF16 instructions. The converted model explicitly uses FP32 SDPA. Three warmups precede 11 measurements. Graph capture is excluded and replay is checked on changed input IDs.

| Model | PyTorch FP32 | PyTorch BF16 | BF16 with FP32 SDPA | KUDA frozen BF16 | Frozen top-1 vs FP32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Qwen2.5-0.5B](results/titan-v/bf16/Qwen2.5-0.5B-Instruct.json) | 59.7 / 17.9 | 69.7 / 50.1 | 60.9 / 49.4 | 158.8 / 19.8 | 124/128 |
| [Qwen3-0.6B](results/titan-v/bf16/Qwen3-0.6B.json) | 90.3 / 23.6 | 73.6 / 59.2 | 71.4 / 57.9 | 132.7 / 23.8 | 126/128 |

Each checkpoint had one exception row among 456,064 and 496,000 weight rows, respectively. Both produced the expected answers to two short greedy questions. Graph replay made frozen BF16 competitive with FP32 on these shapes. Eager conversion and dispatch were substantially slower. Do not infer a BF16 decode speedup from a fixed-length prefill measurement.

**FP16 attention.** At 16 heads, width 64 and causal length 4,096, KUDA used 8.0 MiB of extra PyTorch memory and 1.496 ms. Default PyTorch SDPA took 8.0 MiB and 1.491 ms. Forcing the math backend took 2,432 MiB and 26.0 ms. On 28 query heads, four KV heads and width 128 at length 1,024, default SDPA was faster at 312 µs vs 389 µs. [Operator measurements](results/titan-v/kernels.json).

**Single-row GEMV.** Effective GB/s divides packed bytes, including scales, by elapsed time. It measures one operator with a warm graph. It omits activation and output traffic and is not a measured DRAM utilization percentage.

| Weight shape N × K | W4 | W6 | W8 | Q4_K | Q6_K |
| --- | ---: | ---: | ---: | ---: | ---: |
| 37,888 × 3,584 | 604.0 | 632.2 | 632.7 | 599.1 | 612.0 |
| 3,584 × 18,944 | 557.9 | 566.3 | 615.8 | 527.5 | 582.0 |

### Capacity, drafting and correctness

- **Two GPUs.** [Qwen2.5-7B FP16](results/titan-v/dual.json) ran sequentially across 17 layers on the TITAN V and 11 on the RTX 2080. Peer access was unavailable. Peak PyTorch allocations were 9,769 and 5,012 MiB, respectively. The median was 32.2 tok/s over six 32-step runs. On 0.5B the same placement was bit-exact between eager and graph runs. Comparing single and dual GPU execution preserved the top token, with minimum cosine 0.9999896. Three verification logits exceeded the original `0.05 + 0.015 × |reference|` tolerance. The largest absolute difference was 0.06934.
- **Draft verification.** [0.5B FP16 drafting for 7B Q4](results/titan-v/draft.json) reproduced all 48 greedy tokens at lookaheads one through three. Six paired runs alternated order. Lookahead two was the fastest speculative case, with 28 of 42 proposals accepted, at 490 ms versus 442 ms for direct greedy generation including prefill. No speculative speedup was observed.
- **GGUF.** [Across six checkpoints](results/titan-v/gguf.json), 19 evenly spaced rows per matrix yielded 123,273,216 values from 1,258 matrices. After preserving signed zero in Q6_K, each FP16 representation matched the independent gguf-py decode bit for bit. The sample checks weight representation, separate from FP32 accumulation and the decoder's choice of rounding.
- **Metadata.** In [four alternating metadata reads](results/titan-v/index.json), skipping redundant tokenizer arrays reduced the 7B Q4 median from 5,039 to 81 ms and the 8B Q4 median from 5,029 to 76 ms. This excludes copying and repacking tensors, importing Python packages, model execution and graph capture.
- **Numerical checks.** [Model probes](results/titan-v/models.json) compare fused and unfused KUDA sessions and FP16 Transformers logits. Timing suites were recorded at the revisions in the manifest. The metadata and signed-zero changes followed those runs. The [regression replay](regression.py) matched 977 decisions in 13 cases across seven checkpoints with [NVCC](results/titan-v/regression/kernels.json) and [kvcc](results/titan-v/regression/kvcc-cache.json).

## Resident serving

See the [Qwen2.5-7B comparison](SERVING.md) for 36 scheduled vLLM and 1Cat trials, including unsupported routes, separate measurements of attention and projections, an identical 32-token llama.cpp comparison and a two-GPU paged attention microbenchmark. These protocols use different prompts or timing boundaries from the matched 128+64 suite.

## Inspect the records

No GPU, network or third-party Python package is needed to recompute summaries and check the recorded values. The report works offline after generation. Choose `--lang zh-CN` for Chinese.

```bash
python benchmarks/verify.py
python benchmarks/dashboard.py --lang en local/titan-v.html
```

The checks validate internal consistency. Reproducing inference and hardware timings requires the inputs, GPU, software and commands below.
<!-- results:end -->

## Test protocol

### Language

[`fixture.py`](fixture.py) tokenizes the same hand-written code example with the matching tokenizer. Tokens 1–128 are the prompt. The remaining 64 are fed one at a time as the known continuation. All backends therefore score identical prefixes even when their predictions diverge. Each attempt returns 65 decisions, including the one after prefill. Rates refer to these sequential, teacher-forced steps. They do not measure free-running generation of 64 unique model-chosen tokens.

All engines use batch one, one visible GPU, an FP16 KV cache with capacity 256 for the short prompt or 1,280 for the long prompt and resident weights. `llama-runner` requests full layer offload, flash attention, 12 CPU threads and logits only at the final input position. Before each attempt it clears the active sequence. KUDA resets the cache position and overwrites the new prefix. Model load, conversion, tokenization and disk access are outside the timer.

- **First decision** is wall time from prefill entry through the first top-1 read on the host. It is a warm in-process metric. Graph construction can make the first call substantially slower. The raw warmup rows have negative iteration IDs.
- **Decode** divides 64 by the seconds from that read to the final host top-1. All 64 sequential steps include a host read. The compiled llama.cpp program builds a batch before each call. KUDA uses Python and PyTorch tensors.
- **Two process orders** are llama.cpp then KUDA, followed by KUDA then llama.cpp. Each process performs three warmups and nine measured requests. The pooled median and inclusive quartiles use 18 measured requests per engine. The summaries also contain the medians of each nine-request session. Single-session controls use three warmups and nine measured requests. Small differences on this one machine can reflect clock, thermal, driver or scheduling effects.
- **Decision extraction** has two separate protocols. The standard matched runner reads logits and performs CPU argmax on llama.cpp, while KUDA uses PyTorch GPU argmax and transfers one ID. The second runner configures llama.cpp's experimental backend greedy sampler and requires it to return a sampled token. See [the pinned runner](llama_runner.cpp). Neither protocol hides a score dump inside the timed loop.
- **Memory** is the peak reported by `torch.cuda.max_memory_allocated` since process start, including load-time allocations. It excludes allocations outside PyTorch and is not comparable to the device-wide memory reading. These tables do not assign a PyTorch peak to llama.cpp.
- **Quality** uses a separate untimed pass. [`quality.py`](quality.py) records the top two tokens and logit margins at disagreements and reports average next-token negative log likelihood and its exponential for 64 known tokens. These are checks on one fixture. They cannot establish corpus-level perplexity, instruction following or application accuracy. Model versions, numerical formats and tie handling all matter.

| Output name | Configuration |
| --- | --- |
| `kuda` | Cached decode and fixed-shape prefill graphs, compact K-block storage, direct FP32 expansion for narrow Q4_K projections |
| `dynamic` | Same weights and decoder, eager variable-length prefill |
| `half` | KUDA with extra FP16 rounding of Q4_K before narrow dot products |
| `kvcc` | KUDA compiled by the staged compiler, in an isolated cache |
| `unfused` | [Ablation](torch_reference.py) using KUDA's packed representation and one-matrix-at-a-time FP16 dequantization, PyTorch `F.linear`, SDPA and separate operations, with graphs. This is an experimental control and does not imply stock PyTorch reads GGUF. |
| `transformers` | Eager Hugging Face Transformers on a matching local safetensors checkpoint where it fits |
| `llama` | The C++ harness with the identical GGUF file and token IDs |
| `standard.json` | Separate official `llama-bench` pp128 and tg64 tests, seven repetitions. Its generation benchmark uses its own synthetic inputs and timing. |

### Speech, synthesis and vision

[`media.py`](media.py) runs one local model at a time. Each method is warmed up three times and measured 11 times per process using wall time and explicit CUDA synchronization. The published summary pools the individual warm samples from three processes. Audio decoding from disk, input image file I/O, model loading and format conversion are excluded.

- Whisper small uses explicit English or Mandarin, FP16, one beam, no timestamps, no VAD and at most 96 new tokens. We check output IDs against Transformers. English word error uses lowercased alphabetic words. Mandarin character error counts Han characters, ignoring punctuation. Each language has a single sample. The model-only numbers take prepared features. Waveform-to-text includes feature extraction, model, transfer and text decoding. This measures processing of a complete short clip. Streaming latency and accuracy on noisy recordings require separate evaluation.
- The English VITS run fixes the random seed to 99 before each request. It checks the waveform against Transformers, includes a no-graph KUDA control and transcribes two generated clips. Text-to-PCM includes preprocessing and the transfer to CPU memory. The graph numbers apply to repeated shapes. Changing the phrase can change intermediate lengths and force a new capture.
- ViT classifies a COCO image. Transformers eager, Transformers graphed SDPA and KUDA graphed attention share the same model. Model-only timing starts with GPU pixels. Image-to-label includes preprocessing and the final class decision. The graph is also evaluated on a flipped image to detect stale replay.
- Audio real-time factor is elapsed time divided by clip duration. Lower is faster. The returned token and waveform checks are regression tests, not general evaluations of recognition accuracy or naturalness.

### Operators

[`kernels.py`](kernels.py) records CUDA events around graph replay. It reports the median of 11 samples. Effective bandwidth divides packed matrix bytes, including metadata, by operator time. It excludes activation, cache and output traffic. It is a derived throughput metric, not a hardware counter. Attention memory is incremental PyTorch allocation with inputs resident. The forced math and default backends are measured separately.

## Reproduction

Start from the [installation guide](../docs/build.md). Run from the KUDA repository root, using a Linux filesystem with room for model files and the reference build. Reserve extra space if converting the 7B model. Keep the GPU free of competing workloads. The commands assume the TITAN V is device 0 and a complete CUDA 12.9 development toolkit is available under `CUDA_HOME`.

```bash
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false
python -m pip install ".[gguf,models,media,bench,test]"
python -m kuda.build --arch 70
python examples/fetch_inputs.py qwen3tokenizer qwen3q4 qwen3q6
git clone https://github.com/ggml-org/llama.cpp.git llama.cpp
git -C llama.cpp checkout --detach f48d38cc2985ac28cab5e6414623ddaedcee496d
cmake -S llama.cpp -B llbuild -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=70 -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" \
  -DCUDAToolkit_ROOT="$CUDA_HOME" -DGGML_CUDA_GRAPHS=ON -DGGML_CUDA_FA=ON \
  -DGGML_NATIVE=ON -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_OPENSSL=OFF -DGGML_OPENMP=ON \
  -DCMAKE_CUDA_FLAGS=-Wno-deprecated-gpu-targets
cmake --build llbuild --target llama-quantize llama-bench --parallel 14
bash benchmarks/build_runner.sh llama.cpp llbuild ./llama-runner
```

The example below uses published Qwen3 weights directly. Use a new output directory for each configuration. The two paired runs execute in separate processes. Extra runs, including the official benchmark and score dump, are launched separately.

```bash
model=models/Qwen3-8B-GGUF/Qwen3-8B-Q4_K_M.gguf
tok=models/Qwen3-8B/tokenizer.json
bash benchmarks/run_language.sh "$model" "$tok" ./llama-runner llbuild/bin/llama-bench local/matched
bash benchmarks/run_sampler.sh "$model" "$tok" ./llama-runner local/backend
python benchmarks/report.py local/matched/runs --reverse local/matched/reverse --json
python benchmarks/report.py local/backend/runs --reverse local/backend/reverse --json
python benchmarks/routes.py "$model" "$tok" ./llama-runner >local/routes.json
python benchmarks/check_gguf.py "$model"
python benchmarks/routes.py "$model" "$tok" ./llama-runner --held-out >local/held.json
python benchmarks/routes.py "$model" "$tok" ./llama-runner --held-out --semantic >local/words.json
bash benchmarks/run_sampler.sh "$model" "$tok" ./llama-runner local/long 1024
```

For the optional Qwen2.5 and TinyLlama conversions use the GGUF Python package from the same llama.cpp revision. The [upstream converter requirements](https://github.com/ggml-org/llama.cpp/tree/f48d38cc2985ac28cab5e6414623ddaedcee496d/requirements) include a PyTorch pin that can replace the local CUDA build. The following additions worked with the installed KUDA extras and the existing CUDA PyTorch build.

```bash
python -m pip install sentencepiece==0.2.3 protobuf==7.37.0
export PYTHONPATH="$PWD/llama.cpp/gguf-py${PYTHONPATH:+:$PYTHONPATH}"
python examples/fetch_inputs.py qwen7b qwen05b tinyllama
mkdir -p gguf
for name in Qwen2.5-7B-Instruct Qwen2.5-0.5B-Instruct TinyLlama-1.1B-Chat-v1.0; do
  python llama.cpp/convert_hf_to_gguf.py "models/$name" --outfile "gguf/$name-F16.gguf" --outtype f16
done
name=Qwen2.5-7B-Instruct
for q in Q4_K_M Q6_K Q8_0; do
  llbuild/bin/llama-quantize "gguf/$name-F16.gguf" "gguf/$name-$q.gguf" "$q" 12
done
name=TinyLlama-1.1B-Chat-v1.0
llbuild/bin/llama-quantize "gguf/$name-F16.gguf" "gguf/$name-Q4_K_M.gguf" Q4_K_M 12
```

Run the same harness with each GGUF and its matching tokenizer. Additional controls use the token file created by `run_language.sh`.

```bash
ids=local/matched/Qwen3-8B-Q4_K_M.ids
python benchmarks/language.py "$model" "$ids" --round-q4 >local/matched/runs/Qwen3-8B-Q4_K_M-half.jsonl
(
  export KUDA_CACHE="$HOME/.cache/kuda-volta/kvcc-kernels"
  python -m kuda.build --arch 70 --compiler kvcc
  python benchmarks/language.py "$model" "$ids" >local/matched/runs/Qwen3-8B-Q4_K_M-kvcc.jsonl
)
python benchmarks/kernels.py >local/kernels.json
python benchmarks/bfloat.py --checkpoint models/Qwen2.5-0.5B-Instruct >local/bfloat.json
```

Use `--backend transformers` with `models/Qwen2.5-0.5B-Instruct` and the matching 0.5B fixture for the eager baseline. The router script accepts `--transformers models/Qwen2.5-0.5B-Instruct` for the corresponding comparison. For audio follow the [model terms](../docs/sources.md) before downloading MMS-TTS. The CTranslate2 converter uses the same local Whisper checkpoint.

```bash
python examples/fetch_inputs.py asr tts vision samples
ct2-transformers-converter --model models/whisper-small --output_dir models/whisper-small-ct2 \
  --copy_files tokenizer.json preprocessor_config.json --quantization float16
for i in 1 2 3; do
  python benchmarks/media.py --tasks asr asr_zh tts vision --ct2 >"local/media-$i.json"
done
```

For the free-generation tests use the Q4 model and its matching tokenizer. Repeat with the 7B Q4 model. For the thermal controls run each engine separately once `nvidia-smi` shows the card is at or below 65°C. The script stops if the initial temperature exceeds this threshold. It does not change device settings.

```bash
python benchmarks/free_run.py "$model" "$tok" ./llama-runner --task list >local/list.json
python benchmarks/free_run.py "$model" "$tok" ./llama-runner --task code >local/code.json
long_ids="local/long/$(basename "$model" .gguf).ids"
python benchmarks/thermal.py kuda "$model" "$long_ids" >local/thermal-kuda.json
python benchmarks/thermal.py llama "$model" "$long_ids" --runner ./llama-runner >local/thermal-llama.json
```

The metadata checker only needs the GGUF files. Replay uses exact file digests and token IDs from this release. Use `verify.py --weights` first for the SHA-256 comparison. Other builds, devices, model conversions and rounding choices may change decisions, particularly near ties. Use the separate score check to investigate.

```bash
python benchmarks/index_bench.py "$model"
python benchmarks/verify.py --weights "$model"
python benchmarks/regression.py "$model"
python examples/fetch_inputs.py qwen05b qwen3small
python benchmarks/bf16_model.py models/Qwen2.5-0.5B-Instruct
python benchmarks/bf16_model.py models/Qwen3-0.6B
for n in 1 2 3; do
  python examples/draft.py gguf/Qwen2.5-7B-Instruct-Q4_K_M.gguf models/Qwen2.5-0.5B-Instruct \
    --tokenizer models/Qwen2.5-7B-Instruct/tokenizer.json --lookahead "$n" --reps 6 --json
done
```

For the dual-GPU experiment, make both devices visible, ensure enough spare memory and use a cache built for both targets.

```bash
export CUDA_VISIBLE_DEVICES=0,1
python -m kuda.build --arch 70,75 --jobs 4
python examples/dual_gpu.py gguf/Qwen2.5-7B-Instruct-F16.gguf \
  --tokenizer models/Qwen2.5-7B-Instruct/tokenizer.json --cut 17
python examples/dual_gpu.py models/Qwen2.5-0.5B-Instruct \
  --tokenizer models/Qwen2.5-0.5B-Instruct/tokenizer.json --cut 12 --compare-single
```

The benchmark targets engines that can actually run these models on a compute capability 7.0 device. [vLLM's standard CUDA installation](https://docs.vllm.ai/en/latest/getting_started/installation/gpu/index.html) requires a newer GPU. No speed or failure time is assigned to untested systems.
